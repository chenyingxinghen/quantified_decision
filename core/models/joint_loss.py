"""固定 energy_raw 监督的损失对照；采样只在同日成熟事件内进行。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from config import pipeline as cfg
from config.research import KEY
from core.data.research import dev_file
from core.eval.joint_energy_fit import EV

RECIPE = {
    'arms': ['mse', 'huber', 'mixed'], 'huber_delta': 1.0,
    'pair_weight': 0.1, 'pairs_per_day': 1024, 'pair_temperature': 1.0,
    'target_scale': 0.05, 'epochs': 8, 'signal_purge_days': 7,
    'label_boundary': 'exit_date <= last trading day before evaluation year',
    'huber_multiplier': 2.0,
}


def mature_energy(keys, lab, label_cut):
    """未成熟事件不参与损失，但保留其 T 日输入及行业同伴上下文。"""
    ok = ((lab.event_observed == 1) & (lab.is_censored == 0)
          & (lab.hold_days.fillna(0) > 0)
          & np.isfinite(lab.event_return_resid) & np.isfinite(lab.path_eff))
    mature = lab.exit_date.notna() & lab.exit_date.le(label_cut)
    raw = (lab.event_return_resid / lab.hold_days) * lab.path_eff
    aligned = keys.merge(lab.assign(energy=raw.where(ok & mature),
                                   immature=(ok & ~mature).astype(int))[
                                       [*KEY, 'energy', 'immature']],
                        on=KEY, how='left', validate='one_to_one', sort=False)
    if len(aligned) != len(keys):
        raise ValueError('energy alignment changed candidate count')
    energy = aligned.energy.to_numpy(float)
    return energy, {'candidates': len(keys), 'mature': int(np.isfinite(energy).sum()),
                    'excluded_immature': int(aligned.immature.fillna(0).sum())}


def load_mature_energy(panel, label_cut):
    keys = panel.panel.raw.keys.iloc[:len(panel.rank)]
    year = int(keys.date.iat[0][:4])
    lab = pd.read_parquet(dev_file(cfg.LABELS_CAUSAL_DIR / f'labels_causal_{year}.parquet'),
                          columns=[*EV, 'exit_date'])
    return mature_energy(keys, lab, label_cut)


def point_loss(score, target, valid, arm):
    # Mask targets before arithmetic as well as after it: NaN labels must not leak gradients.
    err = (score.float() - target.masked_fill(~valid, 0)).masked_fill(~valid, 0)
    if arm in ('mse', 'mixed'):
        per_row = err.square()
    elif arm == 'huber':
        # 2x Huber equals MSE inside delta, isolating tail influence from a global LR change.
        per_row = 2 * F.huber_loss(err, torch.zeros_like(err), reduction='none',
                                  delta=RECIPE['huber_delta'])
    else:
        raise ValueError(f'unknown loss arm {arm}')
    return per_row.sum() / valid.sum().clamp_min(1)


def sample_pairs(valid_ids, offset, rng):
    left, right, weights = [], [], []
    for ids in valid_ids:
        if len(ids) < 2:
            continue
        a = rng.integers(len(ids), size=RECIPE['pairs_per_day'])
        b = rng.integers(len(ids) - 1, size=len(a))
        b += b >= a  # uniform ordered pairs excluding self-pairs
        left.append(ids[a] - offset)
        right.append(ids[b] - offset)
        weights.append(np.full(len(a), 1.0 / len(a), dtype=np.float32))
    if not left:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    return np.concatenate(left), np.concatenate(right), np.concatenate(weights) / len(left)


def pair_loss(score, target, left, right, weights):
    if len(left) == 0:
        return score.sum() * 0
    sign = torch.sign(target[left] - target[right])
    # Ties give no pairwise signal and are excluded from normalization.
    w = weights * (sign != 0)
    margin = sign * (score.float()[left] - score.float()[right]) / RECIPE['pair_temperature']
    return (F.softplus(-margin) * w).sum() / w.sum().clamp_min(1e-12)


class EnergyObjective:
    def __init__(self, arm, panels, energies, seed):
        if arm not in RECIPE['arms']:
            raise ValueError(arm)
        self.arm = arm
        # Independent RNG leaves initialization and epoch block order identical across arms.
        self.rng = np.random.default_rng(seed + 100_003)
        self.ids = {id(p): [np.flatnonzero(np.isfinite(e[s])) + s.start
                           for s in p.panel.raw.parts[:p.days]]
                    for p, e in zip(panels, energies, strict=True)} if arm == 'mixed' else {}

    def __call__(self, score, target, valid, panel, dates):
        loss = point_loss(score, target, valid, self.arm)
        if self.arm != 'mixed':
            return loss
        offset = panel.rows(dates).start
        a, b, w = sample_pairs(self.ids[id(panel)][dates], offset, self.rng)
        left = torch.as_tensor(a, device=score.device)
        right = torch.as_tensor(b, device=score.device)
        weights = torch.as_tensor(w, device=score.device)
        return loss + RECIPE['pair_weight'] * pair_loss(score, target, left, right, weights)
