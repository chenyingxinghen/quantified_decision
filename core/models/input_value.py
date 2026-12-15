"""Single-channel interventions relative to the frozen market representation."""
from functools import partial

import torch
import torch.nn.functional as F
from config.research import HISTORY
from core.models.market_routes import MarketRoute

TRAIN_ARMS = ('no_market', 'stats', 'no_path', 'short10')
MASKS = {f'short{n}': (0, HISTORY-n) for n in (10, 20, 40)}
MASKS.update({f'drop{i+1}': (10*i, 10*i+10) for i in range(6)})


def _mask(module, args, *, start, end, coverage):
    # Apply after unfold so adjacent windows have independent relative coordinates.
    x, observed = args
    x = x.clone()
    x[:, start:end, :(-1 if coverage else None)] = 0
    return x, observed


def trailing_stats(x):
    prefix = F.pad(x.float().cumsum(1), (0, 0, 1, 0))
    stop = torch.arange(1, x.size(1)+1, device=x.device)
    means = []
    for window in (5, 20, 60):
        start = (stop-window).clamp_min(0)
        means.append((prefix[:, 1:]-prefix[:, start])/(stop-start)[None, :, None])
    return sum(means)/len(means)


class InputValue(MarketRoute):
    def __init__(self, arm):
        super().__init__('fixed')
        self.arm = arm
        if arm in MASKS:
            start, end = MASKS[arm]
            for module in (self.stage, self.industry, self.market):
                module.register_forward_pre_hook(partial(_mask, start=start, end=end,
                                                        coverage=module is not self.market))
        elif arm == 'no_market':
            self.context_market.register_forward_pre_hook(lambda _, args: (torch.zeros_like(args[0]),))
        elif arm == 'stats':
            self.market.register_forward_hook(self._capture_stats)
            self.context_market.register_forward_pre_hook(self._use_stats)
        elif arm not in ('fixed', 'no_path'):
            raise ValueError(arm)

    def _capture_stats(self, module, args, result):
        self._stats = trailing_stats(module.input(args[0]).detach())

    def _use_stats(self, module, args):
        stats = self._stats
        del self._stats
        return (stats,)

    def block_outputs(self, *args):
        outputs = super().block_outputs(*args)
        if self.arm == 'no_path' and self.training:
            outputs['residual'] = outputs['residual'].detach()
        return outputs
