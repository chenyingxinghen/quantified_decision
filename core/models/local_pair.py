"""在原排名邻域内比较同日股票，修正幅度以名次比而非收益单位计。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from config.research import KEY
from core.models.four_target_fusion import STAGE, fit_scale, fusion_inputs

L2 = .01
MAX_ITER = 200
TERMS = [*STAGE, 'industry', *[f'rank:{s}' for s in STAGE], 'rank:industry',
         *[f'market:{s}' for s in STAGE], 'market:industry',
         *[f'industry:{s}' for s in STAGE], 'rank:market']


def positions(keys, scores):
    """全候选的原行序；与账户相同，分数降序、同分按代码字典序。"""
    scores = np.asarray(scores)
    table = keys[KEY].reset_index(drop=True)
    if (table.empty or table.isna().any().any() or table.duplicated().any()
            or scores.shape != (len(table),) or not np.isfinite(scores).all()):
        raise ValueError('positions require unique candidate keys and finite aligned scores')
    table = table.assign(code=table.code.astype(object), score=scores).sort_values(
        ['date', 'score', 'code'], ascending=[True, False, True])
    pos = np.empty(len(table), dtype=np.int32)
    pos[table.index] = table.groupby('date', sort=False, observed=True).cumcount() + 1
    return pos


def bounded_score(dates, pos, signal):
    pos, signal = np.asarray(pos), np.asarray(signal)
    if (pos.shape != (len(dates),) or signal.shape != pos.shape or (pos < 1).any()
            or not np.isfinite(pos).all() or not np.isfinite(signal).all() or pd.isna(dates).any()):
        raise ValueError('invalid local score inputs')
    group = pd.Series(signal).groupby(np.asarray(dates), sort=False)
    correction = (group.rank(method='average') - .5) / group.transform('size') - .5
    return -np.log2(pos.astype(np.float64)) + correction.to_numpy()


def context(frame, scale):
    x = fusion_inputs(frame, scale)
    r, s, i, m = x[:, :1], x[:, 1:7], x[:, 7:8], x[:, 8:9]
    return np.column_stack((s, i, r*s, r*i, m*s, m*i, i*s, r*m))


def local_pairs(dates, pos, target):
    pos, y = np.asarray(pos), np.asarray(target)
    if (pos.shape != (len(dates),) or y.shape != pos.shape or pd.isna(dates).any()
            or np.isinf(y).any()):
        raise ValueError('misaligned pair inputs')
    left, right, weights = [], [], []
    for ids in pd.Series(np.asarray(dates)).groupby(np.asarray(dates), sort=False).indices.values():
        ids = ids[np.argsort(pos[ids])]
        at = np.arange(len(ids))
        if not np.array_equal(pos[ids], at+1):
            raise ValueError('pairs require full consecutive daily positions')
        step = (at+1)//2
        second = (step > 1) & (at+step < len(ids))
        a = ids[np.r_[at[:-1], at[second]]]
        b = ids[np.r_[at[1:], (at+step)[second]]]
        valid = np.isfinite(y[a]) & np.isfinite(y[b]) & (y[a] != y[b])
        if valid.any():
            a, b = a[valid], b[valid]
            w = 1. / pos[a]
            left.append(a)
            right.append(b)
            weights.append(w / w.sum())
    if not weights:
        raise ValueError('no mature non-tied same-day pairs')
    return np.concatenate(left), np.concatenate(right), np.concatenate(weights) / len(weights)


def fit_pair_model(frame, target):
    y = np.asarray(target)
    pos = positions(frame, frame['rank'])
    a, b, w = local_pairs(frame.date, pos, y)
    scale = fit_scale(frame.loc[np.isfinite(y)])
    x = context(frame, scale)
    gap = np.log2(pos[b] / pos[a])
    design = np.column_stack((gap, x[a] - x[b]))
    label = (y[a] > y[b]).astype(float)

    def objective(beta):
        logit = design @ beta
        loss = w @ (np.logaddexp(0., logit) - label*logit)
        grad = design.T @ (w*(expit(logit) - label))
        return loss + L2/2 * (beta @ beta), grad + L2*beta

    opt = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter': MAX_ITER, 'ftol': 1e-12, 'gtol': 1e-7})
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError(f'pair fit failed: {opt.message}')
    return {'scale': scale, 'terms': TERMS, 'gap_coef': float(opt.x[0]), 'coef': opt.x[1:].tolist(),
            'mature_rows': int(np.isfinite(y).sum()), 'pairs': len(w),
            'pair_days': int(frame.date.iloc[a].nunique()), 'last_pair_day': str(frame.date.iloc[a].max()),
            'iterations': int(opt.nit), 'penalized_loss': float(opt.fun), 'weighted_left_wins': float(w @ label)}


def pair_signal(frame, model):
    if model['terms'] != TERMS:
        raise ValueError('pair model feature order changed')
    return context(frame, model['scale']) @ np.asarray(model['coef'], dtype=float)
