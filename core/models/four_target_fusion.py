"""四个独立监督预测的加性读出与两两交互。"""
from __future__ import annotations

from itertools import combinations
from math import sqrt

import numpy as np
import pandas as pd
import torch
from torch import nn

STAGE = [f'stage_{scale}{cls}' for scale in 'SML' for cls in 'UD']
DIMS = (1, 6, 1, 1)
STRENGTHS = (0., .5, 1.)
RECIPE = dict(width=8, epochs=6, block_days=4, lr=.003, weight_decay=.001)


def fit_scale(frame):
    def stats(x):
        x = np.asarray(x, dtype='float64')
        if np.isinf(x).any() or not np.isfinite(x).any(axis=0).all():
            raise ValueError('unobserved or infinite branch in fit period')
        return np.nanmean(x, axis=0).tolist(), np.maximum(np.nanstd(x, axis=0), 1e-6).tolist()

    market = frame[['date', 'market']].drop_duplicates()
    if market.date.duplicated().any():
        raise ValueError('market is one prediction per day')
    return {'stage': stats(frame[STAGE]), 'market': stats(market[['market']])}


def fusion_inputs(frame, scale):
    raw = frame[STAGE].to_numpy(np.float32)
    sector = frame.industry.to_numpy(np.float32)
    market = frame.market.to_numpy(np.float32)
    if np.isinf(raw).any() or np.isinf(sector).any() or not np.isfinite(market).all() or not np.isfinite(frame['rank']).all():
        raise ValueError('invalid branch prediction')
    ranks = frame.groupby('date', sort=False)['rank']
    rank = (2 * (ranks.rank(method='average') - .5) / ranks.transform('size') - 1).to_numpy()
    stage_ok, sector_ok = np.isfinite(raw).all(axis=1), np.isfinite(sector)
    def standardize(x, name):
        mu, sigma = [np.asarray(v, dtype=np.float32) for v in scale[name]]
        return np.clip((x-mu)/sigma, -5., 5.)
    return np.column_stack((rank, np.where(stage_ok[:, None], standardize(raw, 'stage'), 0.),
                            np.where(sector_ok, sector, 0.), standardize(market, 'market'),
                            stage_ok, sector_ok)).astype(np.float32)


class FourTargetFusion(nn.Module):
    def __init__(self, width=RECIPE['width']):
        super().__init__()
        self.main = nn.ModuleList(nn.Sequential(nn.Linear(n, width), nn.Tanh(), nn.Linear(width, 1))
                                  for n in DIMS[:3])
        self.cross = nn.ModuleList(nn.Linear(n, width, bias=False) for n in DIMS)
        self.divisor = sqrt(6 * width)

    def additive(self, x):
        r, s, i = x[:, :1], x[:, 1:7], x[:, 7:8]
        return (self.main[0](r) + x[:, 9:10] * self.main[1](s) + x[:, 10:11] * self.main[2](i)).squeeze(1)

    def interaction(self, x):
        r, s, i, m = x[:, :1], x[:, 1:7], x[:, 7:8], x[:, 8:9]
        emb = [layer(v).tanh() for layer, v in zip(self.cross, (r, s, i, m), strict=True)]
        return sum((a*b).sum(1) for a, b in combinations(emb, 2)) / self.divisor

    def forward(self, x, strength=1.):
        return self.additive(x) + strength*self.interaction(x)


def fit_fusion(x, target, dates, seed, device):
    dates = pd.Index(dates)
    if not dates.is_monotonic_increasing or len(x) != len(dates) or len(target) != len(x):
        raise ValueError('fusion fit keys and targets must be date-aligned')
    keep = np.isfinite(target)
    if not keep.any():
        raise ValueError('no mature returns in fusion fit period')
    x = torch.as_tensor(x[keep], device=device)
    y = torch.as_tensor(np.asarray(target[keep], dtype=np.float32), device=device)
    sizes = dates[keep].value_counts(sort=False).sort_index().to_numpy()
    edges = np.r_[0, sizes.cumsum()]
    step = RECIPE['block_days']
    blocks = [slice(edges[i], edges[min(i+step, len(sizes))]) for i in range(0, len(sizes), step)]
    torch.manual_seed(seed)
    model = FourTargetFusion().to(device)
    history = {}
    for phase, module in [('additive', model.main), ('interaction', model.cross)]:
        rng = np.random.default_rng(seed)
        opt = torch.optim.AdamW(module.parameters(), lr=RECIPE['lr'], weight_decay=RECIPE['weight_decay'])
        with torch.no_grad():
            truth = y if phase == 'additive' else y - torch.cat([model.additive(v) for v in x.split(65536)])
        predict = getattr(model, phase)
        losses = []
        for _ in range(RECIPE['epochs']):
            sse = torch.zeros((), device=device)
            for idx in rng.permutation(len(blocks)):
                sl = blocks[idx]
                opt.zero_grad(set_to_none=True)
                err = predict(x[sl]) - truth[sl]
                loss = err.square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(module.parameters(), 3.)
                opt.step()
                sse += loss.detach() * len(err)
            losses.append(float((sse / len(y)).item()))
        if not np.isfinite(losses).all():
            raise ValueError('nonfinite fusion loss')
        history[phase] = losses
    return model.eval(), history


@torch.inference_mode()
def score_parts(model, x, device):
    main, cross = [], []
    for start in range(0, len(x), 65536):
        v = torch.as_tensor(x[start:start+65536], device=device)
        main.append(model.additive(v).cpu().numpy())
        cross.append(model.interaction(v).cpu().numpy())
    return np.concatenate(main), np.concatenate(cross)
