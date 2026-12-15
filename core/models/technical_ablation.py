"""D：共享分支的价格路径与技术派生对照。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from core.data.technical_expression import CHANNELS, GAP, LOOKBACK, STATES, TECHNICAL

ARMS = ('D0', 'D1', 'D2')
PATCH = 10
PATCH_WIDTH = 8
EMBED_WIDTH = 16


class PathEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv1d(len(CHANNELS), PATCH_WIDTH, kernel_size=PATCH)
        self.readout = nn.Sequential(nn.Linear(LOOKBACK // PATCH * PATCH_WIDTH, EMBED_WIDTH), nn.GELU())
        self.register_buffer('starts', torch.arange(0, LOOKBACK, PATCH), persistent=False)

    def forward(self, bars, stock, offset):
        # Contiguous same-stock patches are shared by neighboring signal dates.
        projected = self.patch(bars.transpose(1, 2)).transpose(1, 2)
        h = projected[stock[:, None], offset[:, None] + self.starts]
        # The first patch must not see the gap to a quote before T-309.
        correction = bars[stock, offset, GAP, None] * self.patch.weight[:, GAP, 0]
        h = torch.cat(((h[:, 0] - correction.to(h.dtype))[:, None], h[:, 1:]), dim=1)
        return self.readout(F.gelu(h.flatten(1)))


class TechnicalAblation(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        self.arm = arm
        self.path = PathEncoder()
        self.technical = nn.Sequential(nn.Linear(len(TECHNICAL), 96), nn.GELU(),
                                       nn.Linear(96, EMBED_WIDTH), nn.GELU())
        self.state = nn.Sequential(nn.Linear(len(STATES), 8), nn.GELU())
        self.fusion = nn.Sequential(nn.Linear(2 * EMBED_WIDTH + 8, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, technical, state, bars=None, stock=None, offset=None):
        s = self.state(state)
        p = self.path(bars, stock, offset) if self.arm != 'D2' else s.new_zeros((len(s), EMBED_WIDTH))
        t = self.technical(technical) if self.arm != 'D0' else s.new_zeros((len(s), EMBED_WIDTH))
        return self.fusion(torch.cat((p, t, s), dim=1)).squeeze(-1)


def new_ablation_model(arm: str, seed: int) -> TechnicalAblation:
    if arm not in ARMS:
        raise ValueError(f'unknown technical ablation arm: {arm}')
    torch.manual_seed(seed)
    return TechnicalAblation(arm)


def parameter_counts(model: TechnicalAblation) -> dict[str, int]:
    sizes = {name: sum(p.numel() for p in branch.parameters()) for name, branch in model.named_children()}
    inactive = {'D0': sizes['technical'], 'D1': 0, 'D2': sizes['path']}[model.arm]
    total = sum(sizes.values())
    return {'total': total, 'active_modules': total - inactive, **sizes}
