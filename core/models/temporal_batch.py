"""Independent day windows, day-local peer cells, optional restricted market branch."""
import torch
from torch.nn import functional as F
from config.research import HISTORY
from core.models.temporal_joint import TemporalJoint


class BatchedTemporal(TemporalJoint):
    def __init__(self, restricted=False):
        super().__init__()
        self.restricted = restricted

    def block_outputs(self, rank, stage, industry, market, stock_id, member, day):
        if len(day) and not bool(((day[1:] >= day[:-1]).all() & (day[0] >= 0)
                                  & (day[-1] <= len(market)-HISTORY))):
            raise ValueError('candidate rows must be ordered by day and in range')
        mx = market.unfold(0, HISTORY, 1).transpose(1, 2)
        days, groups = len(mx), len(industry)
        mm = torch.ones_like(mx[..., :1])
        mh = self.market(mx, mm)
        mr = self.market_read(mh, mm)
        common = self.market_path(mr.detach() if self.restricted else mr)
        context = self.context_market(mh)
        if self.restricted:
            context = .1 * context.tanh()

        r = self.rank(rank)
        sx = stage.unfold(1, HISTORY, 1)[stock_id, day].transpose(1, 2)
        sm = sx[..., -1:]
        sh = self.stage(sx, sm)
        sr = self.stage_read(sh, sm)
        cell = day * (groups+1) + member
        if groups:
            ix = industry.unfold(1, HISTORY, 1).permute(1, 0, 3, 2).flatten(0, 1)
            im = ix[..., -1:]
            ih = self.industry(ix, im)
            ir = self.industry_read(ih, im)
            # One zero row shared by all unknown memberships.
            idx = torch.where(member < groups, day*groups+member, days*groups)
            ih = F.pad(ih, (0, 0, 0, 0, 0, 1))[idx]
            ir = F.pad(ir, (0, 0, 0, 1))[idx]
        else:
            ih, ir = torch.zeros_like(sh), torch.zeros_like(sr)
        coupled = F.gelu(self.context_stock(sh) + self.context_industry(ih) +
                         context[day] + self.context_query(r).unsqueeze(1)) * sm
        cr = self.context_read(coupled, sm)
        peers = torch.cat((r, sr), 1).float()
        cells = days*(groups+1)
        count = peers.new_zeros(cells, 1).index_add_(0, cell, torch.ones_like(peers[:, :1])).clamp_min(1)
        mean = peers.new_zeros(cells, 64).index_add_(0, cell, peers)/count
        second = peers.new_zeros(cells, 64).index_add_(0, cell, peers.square())/count
        std = ((second-mean.square()).clamp_min(0)+1e-6).sqrt()-.001
        known = (member < groups).unsqueeze(1)
        hidden = self.fusion(torch.cat((r, sr, ir, cr, mean[cell]*known, std[cell]*known), 1))
        residual = self.stock_path(hidden)
        return dict(score=self.score(hidden).squeeze(-1), residual=residual,
                    market=common, path=residual+common[day])
