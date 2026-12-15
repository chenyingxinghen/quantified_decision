"""信息流探索：有序时序读出、压缩前条件交互与三个显式输出。

旧 JointRank 不修改；baseline 复制其 block 编码语义并新增辅助头。
所有路径均为十日累计开盘收益，市场按日输出，个股按候选输出。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from config.research import HISTORY
from core.models.multibranch import JointRank, historical_readout

HORIZON = 10


class BaselineThreeHead(JointRank):
    def __init__(self):
        super().__init__()
        self.stock_path = nn.Linear(16, HORIZON)
        self.market_path = nn.Linear(16, HORIZON)

    def block_outputs(self, rank, stage, industry, market, stock_id, member, day):
        n_days = market.shape[0] - HISTORY + 1
        n_groups = industry.shape[0]
        mask = stage[..., -1:]
        conv = self.stage['conv'](stage.transpose(1, 2)).transpose(1, 2)
        sums = F.pad((conv.float() * mask).cumsum(1), (0, 0, 1, 0))
        counts = F.pad(mask.cumsum(1), (0, 0, 1, 0))
        end = HISTORY + day
        readouts = [(sums[stock_id, end] - sums[stock_id, end-w]) /
                    (counts[stock_id, end] - counts[stock_id, end-w]).clamp_min(1)
                    for w in (10, 20, 40)]
        observed = counts[stock_id, end] > counts[stock_id, day]
        s = self.stage['out'](torch.cat(readouts, dim=1)) * observed
        stock = torch.cat((self.rank(rank), s), dim=1)
        if n_groups:
            cell = day * (n_groups + 1) + member
            peer_sum = stock.new_zeros((n_days * (n_groups+1), 48), dtype=torch.float32)
            count = stock.new_zeros((len(peer_sum), 1), dtype=torch.float32)
            peer_sum.index_add_(0, cell, stock.float())
            count.index_add_(0, cell, torch.ones_like(stock[:, :1], dtype=torch.float32))
            peer = (peer_sum / count.clamp_min(1)).view(n_days, n_groups+1, -1)[:, :n_groups]
            iw = industry.unfold(1, HISTORY, 1).permute(1, 0, 3, 2).flatten(0, 1)
            ind = self.industry['out'](torch.cat((historical_readout(self.industry['conv'], iw),
                                                peer.reshape(-1, 48)), dim=1))
            ind = F.pad(ind.view(n_days, n_groups, -1), (0, 0, 0, 1))[day, member]
        else:
            ind = stock.new_zeros((len(stock), 16))
        m = self.market['conv'](market.unfold(0, HISTORY, 1))
        m = .5 * (m[..., -20:].mean(-1) + m.mean(-1))
        gate = 1 + .1 * torch.tanh(self.market['gate'](m))
        hidden = self.fusion(torch.cat((stock, ind), dim=1) * gate[day])
        residual = self.stock_path(hidden)
        common = self.market_path(m)
        return {'score': self.heads.score(hidden).squeeze(-1), 'residual': residual,
                'market': common, 'path': residual + common[day]}


class MaskedTemporal(nn.Module):
    """保留逐日坐标；残差膨胀卷积的最终感受野为 63 日。"""
    def __init__(self, width, hidden=16):
        super().__init__()
        self.input = nn.Linear(width, hidden)
        self.convs = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, dilation=d)
                                   for d in (1, 2, 4, 8, 16)])

    def forward(self, x, mask):
        h = F.gelu(self.input(x)) * mask
        h = h.transpose(1, 2)
        for conv in self.convs:
            z = conv(F.pad(h, (2 * conv.dilation[0], 0)))
            h = (h + F.gelu(z)) * mask.transpose(1, 2)
        return h.transpose(1, 2)


class OrderedReadout(nn.Module):
    """六个不重叠十日段＋T日状态＋各段覆盖；顺序不平均合并。"""
    def __init__(self, hidden=16, out=32):
        super().__init__()
        self.out = nn.Sequential(nn.Linear(7 * hidden + 6, out), nn.GELU())

    def forward(self, h, mask):
        if h.shape[1] != HISTORY:
            raise ValueError('ordered readout requires exactly 60 market days')
        blocks = h.reshape(len(h), 6, 10, -1)
        observed = mask.reshape(len(h), 6, 10, 1)
        count = observed.sum(2)
        means = (blocks * observed).sum(2) / count.clamp_min(1)
        x = torch.cat((means.flatten(1), h[:, -1] * mask[:, -1], count.squeeze(-1)/10), dim=1)
        return self.out(x) * mask.any(1)


class TemporalJoint(nn.Module):
    """同信息集探索臂，不声称等容量或无损。

    历史行业序列按 T 日行业查询，序列内部聚合仍用各历史日 as-of 行业。
    当前个股查询只使用 T 日快照，不把它伪装成历史快照。
    """
    def __init__(self):
        super().__init__()
        self.rank = nn.Sequential(nn.Linear(49, 32), nn.GELU())
        self.stage = MaskedTemporal(8)
        self.industry = MaskedTemporal(8)
        self.market = MaskedTemporal(17)
        self.stage_read = OrderedReadout()
        self.industry_read = OrderedReadout()
        self.market_read = OrderedReadout()
        self.context_stock = nn.Linear(16, 16)
        self.context_industry = nn.Linear(16, 16, bias=False)
        self.context_market = nn.Linear(16, 16, bias=False)
        self.context_query = nn.Linear(32, 16, bias=False)
        self.context_read = OrderedReadout()
        # 同行均值与标准差均保留；均值含自身，与旧基线一致。
        self.fusion = nn.Sequential(nn.Linear(32*8, 64), nn.GELU(),
                                    nn.Linear(64, 32), nn.GELU())
        self.score = nn.Linear(32, 1)
        self.stock_path = nn.Linear(32, HORIZON)
        self.market_path = nn.Linear(32, HORIZON)

    def block_outputs(self, rank, stage, industry, market, stock_id, member, day):
        scores, residuals, paths, commons = [], [], [], []
        n_groups = industry.shape[0]
        for d in range(market.shape[0] - HISTORY + 1):
            take = day.eq(d)
            r = self.rank(rank[take])
            sx = stage[stock_id[take], d:d+HISTORY]
            smask = sx[..., -1:]
            sh = self.stage(sx, smask)
            sr = self.stage_read(sh, smask)
            mx = market[d:d+HISTORY].unsqueeze(0)
            mmask = torch.ones_like(mx[..., :1])
            mh = self.market(mx, mmask)
            mr = self.market_read(mh, mmask)
            common = self.market_path(mr)
            mem = member[take]
            if n_groups:
                ix = industry[:, d:d+HISTORY]
                imask = ix[..., -1:]
                ih = self.industry(ix, imask)
                ir = self.industry_read(ih, imask)
                ih = F.pad(ih, (0, 0, 0, 0, 0, 1))[mem]
                ir = F.pad(ir, (0, 0, 0, 1))[mem]
            else:
                ih, ir = torch.zeros_like(sh), torch.zeros_like(sr)
            # 同一历史日的个股/行业/市场表示在压缩前相遇，T日查询可条件化读出。
            coupled = F.gelu(self.context_stock(sh) + self.context_industry(ih) +
                             self.context_market(mh) + self.context_query(r).unsqueeze(1)) * smask
            cr = self.context_read(coupled, smask)
            peers = torch.cat((r, sr), dim=1).float()
            count = peers.new_zeros((n_groups+1, 1))
            total = peers.new_zeros((n_groups+1, 64))
            squares = torch.zeros_like(total)
            count.index_add_(0, mem, torch.ones_like(peers[:, :1]))
            total.index_add_(0, mem, peers)
            squares.index_add_(0, mem, peers.square())
            mean = total / count.clamp_min(1)
            var = (squares/count.clamp_min(1) - mean.square()).clamp_min(0)
            # sqrt 在零方差处的梯度有界；未知行业不借用其他未知股票。
            std = (var + 1e-6).sqrt() - .001
            known = mem.lt(n_groups).unsqueeze(1)
            mean = mean[mem] * known
            std = std[mem] * known
            hidden = self.fusion(torch.cat((r, sr, ir, cr, mean, std), dim=1))
            residual = self.stock_path(hidden)
            scores.append(self.score(hidden).squeeze(-1))
            residuals.append(residual)
            paths.append(residual + common)
            commons.append(common)
        # HistoryBank 候选严格按日排列；不接受会静默改变键顺序的乱序行。
        if len(day) and not bool((day[1:] >= day[:-1]).all()):
            raise ValueError('candidate rows must be ordered by day')
        return {'score': torch.cat(scores), 'residual': torch.cat(residuals),
                'path': torch.cat(paths), 'market': torch.cat(commons)}


def make_temporal_model(arm, seed):
    torch.manual_seed(seed)
    if arm == 'baseline_multi':
        return BaselineThreeHead()
    if arm in ('temporal_score', 'temporal_multi'):
        return TemporalJoint()
    raise ValueError(f'unregistered model arm: {arm}')


def finite_mse(pred, target):
    valid = torch.isfinite(target)
    clean = target.masked_fill(~valid, 0)
    return (pred.float() - clean).masked_fill(~valid, 0).square().sum()/valid.sum().clamp_min(1)


def three_head_loss(outputs, energy, path, market, day, auxiliary):
    rank_loss = finite_mse(outputs['score'], energy)
    if not auxiliary:
        return rank_loss, {'score': rank_loss.detach()}
    # 路径分解：市场仅按日训练一次；个股残差不将公共误差重复反传至市场头。
    residual_target = path - market[day]
    stock_loss = finite_mse(outputs['residual'], residual_target)
    market_loss = finite_mse(outputs['market'], market)
    loss = rank_loss + .2 * stock_loss + .2 * market_loss
    return loss, {'score': rank_loss.detach(), 'stock': stock_loss.detach(),
                  'market': market_loss.detach()}
