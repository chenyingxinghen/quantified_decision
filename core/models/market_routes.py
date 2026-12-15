"""Controlled gradients for the shared market encoder, without changing stock inputs."""
import torch
from torch import nn
from core.models.temporal_batch import BatchedTemporal
from core.models.temporal_joint import MaskedTemporal, OrderedReadout


ROUTES = ('joint', 'stock_only', 'market_only', 'fixed')


def _stop(module, args):
    return (args[0].detach(),)


class MarketRoute(BatchedTemporal):
    def __init__(self, arm):
        super().__init__()
        if arm not in (*ROUTES, 'small'):
            raise ValueError(arm)
        if arm == 'small':
            self.market = MaskedTemporal(17, 8)
            self.market_read = OrderedReadout(8, 8)
            self.market_path = nn.Linear(8, 10)
            self.context_market = nn.Linear(8, 16, bias=False)
        if arm in ('stock_only', 'fixed'):
            self.market_path.register_forward_pre_hook(_stop)
        if arm in ('market_only', 'fixed', 'small'):
            self.context_market.register_forward_pre_hook(_stop)

    def groups(self):
        market, stock = [], []
        for name, p in self.named_parameters():
            (market if name.startswith(('market.', 'market_read.', 'market_path.')) else stock).append(p)
        return market, stock

    def clip(self):
        return torch.stack([torch.nn.utils.clip_grad_norm_(g, 5., foreach=True) for g in self.groups()])
