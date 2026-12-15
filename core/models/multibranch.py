"""无底分的四路双头网络与等容量快照对照。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from config.research import HISTORY, HORIZON, PARAMETERS, PATH_WEIGHT


class CausalConv(nn.Conv1d):
    def __init__(self, in_width: int, *, dilation: int = 1):
        super().__init__(in_width, 16, kernel_size=3, dilation=dilation)
        self.left = 2 * dilation

    def forward(self, x):
        return F.gelu(super().forward(F.pad(x, (self.left, 0))))


def masked_mean(x, mask, width):
    # x: [batch, channels, time], mask: [batch, 1, time]
    z, m = x[..., -width:], mask[..., -width:]
    return (z * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1)


def historical_readout(conv, history):
    x = conv(history.transpose(1, 2))
    mask = history[..., -1].unsqueeze(1)
    return 0.5 * (masked_mean(x, mask, 20) + masked_mean(x, mask, history.shape[1]))


class ScoreHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Linear(16, 1)
        self.path = nn.Linear(16, HORIZON)

    def forward(self, x):
        return self.score(x).squeeze(-1), self.path(x)


class RankOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(49, 80), nn.GELU(), nn.Linear(80, 65),
                                      nn.GELU(), nn.Linear(65, 16), nn.GELU())
        self.heads = ScoreHeads()

    def forward(self, rank):
        return self.heads(self.backbone(rank))


class JointRank(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank = nn.Sequential(nn.Linear(49, 32), nn.GELU())
        self.stage = nn.ModuleDict({
            "conv": nn.Sequential(CausalConv(8), CausalConv(16, dilation=2), CausalConv(16, dilation=4)),
            "out": nn.Sequential(nn.Linear(48, 16), nn.GELU()),
        })
        self.industry = nn.ModuleDict({
            "conv": CausalConv(8), "out": nn.Sequential(nn.Linear(64, 16), nn.GELU()),
        })
        self.market = nn.ModuleDict({"conv": CausalConv(17), "gate": nn.Linear(16, 64)})
        self.fusion = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
        self.heads = ScoreHeads()

    def forward(self, rank, stage, industry, member, market):
        r = self.rank(rank)
        h = self.stage["conv"](stage.transpose(1, 2))
        mask = stage[..., -1].unsqueeze(1)
        s = self.stage["out"](torch.cat([masked_mean(h, mask, n) for n in (10, 20, 40)], dim=1))
        s = s * mask.any(dim=-1)
        stock = torch.cat((r, s), dim=1)
        g = industry.shape[0]  # day-local observed industry groups, unknown member = g
        if g:
            indicator = F.one_hot(member, num_classes=g + 1).to(dtype=stock.dtype)[:, :g]
            peer = (indicator.T @ stock) / indicator.sum(dim=0).clamp_min(1).unsqueeze(1)
            i = historical_readout(self.industry["conv"], industry)
            i = self.industry["out"](torch.cat((i, peer), dim=1))
            i = F.pad(i, (0, 0, 0, 1))[member]  # exact zero for unknown, no peers borrowed
        else:
            i = stock.new_zeros((len(stock), 16))
        m = self.market["conv"](market.T.unsqueeze(0))
        m = 0.5 * (m[..., -20:].mean(dim=-1) + m.mean(dim=-1))
        gate = 1 + 0.1 * torch.tanh(self.market["gate"](m))
        return self.heads(self.fusion(torch.cat((stock, i), dim=1) * gate))

    def snapshot_score(self, rank):
        r = self.rank(rank)
        market = rank.new_zeros((1, self.market["conv"].in_channels, 1))
        m = self.market["conv"](market).squeeze(-1)
        gate = 1 + 0.1 * torch.tanh(self.market["gate"](m))
        joined = torch.cat((r, torch.zeros_like(r)), dim=1)
        return self.heads.score(self.fusion(joined * gate)).squeeze(-1)

    def block_score(self, rank, stage, industry, market, stock_id, member, day):
        n_days = market.shape[0] - HISTORY + 1
        n_groups = industry.shape[0]
        mask = stage[..., -1:]
        conv = self.stage["conv"](stage.transpose(1, 2)).transpose(1, 2)
        # Earliest pooled index is 20, beyond the stock convolution's 14-day left padding.
        sums = F.pad((conv.float() * mask).cumsum(1), (0, 0, 1, 0))
        counts = F.pad(mask.cumsum(1), (0, 0, 1, 0))
        end = HISTORY + day
        readouts = [(sums[stock_id, end] - sums[stock_id, end - w]) /
                    (counts[stock_id, end] - counts[stock_id, end - w]).clamp_min(1)
                    for w in (10, 20, 40)]
        observed = counts[stock_id, end] > counts[stock_id, day]
        s = self.stage["out"](torch.cat(readouts, dim=1)) * observed
        stock = torch.cat((self.rank(rank), s), dim=1)

        if n_groups:
            cell = day * (n_groups + 1) + member
            peer_sum = stock.new_zeros((n_days * (n_groups + 1), stock.shape[1]), dtype=torch.float32)
            count = stock.new_zeros((len(peer_sum), 1), dtype=torch.float32)
            peer_sum.index_add_(0, cell, stock.float())
            count.index_add_(0, cell, torch.ones_like(stock[:, :1], dtype=torch.float32))
            peer = (peer_sum / count.clamp_min(1)).view(n_days, n_groups + 1, -1)[:, :n_groups]
            peer = peer.reshape(n_days * n_groups, -1)
            iw = industry.unfold(1, HISTORY, 1).permute(1, 0, 3, 2).flatten(0, 1)
            ind = historical_readout(self.industry["conv"], iw)
            ind = self.industry["out"](torch.cat((ind, peer), dim=1)).view(n_days, n_groups, -1)
            ind = F.pad(ind, (0, 0, 0, 1))[day, member]
        else:
            ind = stock.new_zeros((len(stock), 16))
        m = self.market["conv"](market.unfold(0, HISTORY, 1))
        m = 0.5 * (m[..., -20:].mean(dim=-1) + m.mean(dim=-1))
        gate = 1 + 0.1 * torch.tanh(self.market["gate"](m))
        return self.heads.score(self.fusion(torch.cat((stock, ind), dim=1) * gate[day])).squeeze(-1)


def new_model(arm: str, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    model = {"rank": RankOnly, "joint": JointRank}[arm]()
    if sum(p.numel() for p in model.parameters()) != PARAMETERS[arm]:
        raise AssertionError("实际模型的参数量与跑前登记不符")
    return model


def listnet_loss(score, q):
    # All-masked dates are path-only. Finite sentinel avoids 0 * -inf.
    logits = score.masked_fill(q == 0, -1e9)
    return -(q * F.log_softmax(logits, dim=0)).sum()


def losses(score, path, q, target, mask):
    rank = listnet_loss(score, q)
    counts = mask.sum(dim=0)
    per_head = (F.smooth_l1_loss(path, target, reduction="none", beta=1.0) * mask).sum(dim=0)
    curve = (per_head / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)
    return rank + PATH_WEIGHT * curve, rank, curve


def gradient_audit(model: nn.Module, x, q, arm: str) -> dict[str, float]:
    score, _ = model(*x)
    listnet_loss(score, q).backward()
    names = ("rank", "stage", "industry", "market") if arm == "joint" else ("backbone",)
    norms = {}
    for name in names:
        grads = [p.grad for p in getattr(model, name).parameters()]
        if any(g is None or not torch.isfinite(g).all().item() for g in grads):
            raise AssertionError(f"排序损失未给支路 {name} 提供有限梯度")
        norms[name] = sum(float(g.square().sum().item()) for g in grads) ** 0.5
        if norms[name] <= 0:
            raise AssertionError(f"排序损失到支路 {name} 的梯度为零")
    model.zero_grad(set_to_none=True)
    return norms
