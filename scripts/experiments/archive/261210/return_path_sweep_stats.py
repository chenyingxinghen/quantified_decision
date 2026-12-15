"""§39：在同一原日期轴上对所有训练期限配对，六个主对照共用一套块抽样。"""
from __future__ import annotations

import numpy as np

from scripts.experiments.return_path_metrics import BLOCK_DAYS, BOOT_REPS, BOOT_SEED
from scripts.experiments.return_path_sweep_data import HORIZONS, SEEDS, YEARS

OUTCOMES = tuple(m for k in HORIZONS for m in (f'wic{k}', f'excess{k}')) + ('net_active',)
DIAGNOSTICS = ('gross', 'active', 'cost', 'turnover_buy', 'turnover_sell', 'missing_weight',
               'top5_overlap', 'score_rho', 'score_sd', 'candidate_rows', *(f'valid{k}' for k in HORIZONS))
PRIMARY = ('wic5', 'excess5')


def block_draws(n, rng):
    starts = rng.integers(n - BLOCK_DAYS + 1, size=(BOOT_REPS, (n + BLOCK_DAYS - 1) // BLOCK_DAYS))
    return (starts[..., None] + np.arange(BLOCK_DAYS)).reshape(BOOT_REPS, -1)[:, :n]


def simultaneous(points, distribution):
    """Centered, standardized moving-block max statistic; no new seed observations."""
    if not np.isfinite(distribution).all():
        raise ValueError('块抽样分布非有限')
    se = distribution.std(axis=0, ddof=1)
    ok = se > np.finfo(float).eps
    if not ok.all():
        raise ValueError('主指标块抽样尺度退化，不能作同时区间判定')
    maximum = np.max(np.abs((distribution - distribution.mean(axis=0)) / se), axis=1)
    critical = float(np.quantile(maximum, .95))
    return critical, np.column_stack((points - critical * se, points + critical * se))


def summarize(daily):
    rng = np.random.default_rng(BOOT_SEED)
    draws = {}
    for y in YEARS:
        group = daily[y]
        if set(group) != {(s, h) for s in SEEDS for h in HORIZONS}:
            raise ValueError('同折模型集合不完整')
        axis = group[SEEDS[0], 7].index
        if (len(axis) < 20 or not axis.is_unique or not axis.is_monotonic_increasing or
                any(not f.index.equals(axis) for f in group.values())):
            raise ValueError('配对日轴不一致或过短')
        draws[y] = block_draws(len(axis), rng)
    table, primary_boot, primary_points = {}, [], []
    for metric in OUTCOMES + DIAGNOSTICS:
        folds, cells, sums, count = {}, {}, np.zeros(len(HORIZONS)), 0
        boot_sum = np.zeros((BOOT_REPS, len(HORIZONS) - 1))
        boot_n = np.zeros(BOOT_REPS, dtype=int)
        for y in YEARS:
            values = np.stack([np.stack([daily[y][s, h][metric].to_numpy(float) for h in HORIZONS], axis=-1)
                               for s in SEEDS], axis=1)  # day, seed, horizon (R7 last)
            valid = np.isfinite(values).all(axis=(1, 2))
            if valid.sum() < 20:
                raise ValueError(f'{y}/{metric}共同有效日不足20')
            by_seed = values[valid].mean(axis=0)
            for i, seed in enumerate(SEEDS):
                cells[f'{y}/s{seed}'] = by_seed[i].tolist()
            folds[str(y)] = {'days': int(valid.sum()), 'axis_days': int(len(valid)),
                             'means': by_seed.mean(axis=0).tolist()}
            levels = np.where(valid[:, None], values.mean(axis=1), 0.)
            sums += levels.sum(axis=0)
            count += int(valid.sum())
            if metric in OUTCOMES:
                idx = draws[y]
                boot_sum += (levels[:, :-1] - levels[:, -1:])[idx].sum(axis=1)
                boot_n += valid[idx].sum(axis=1)
        means = sums / count
        entry = {'means': means.tolist(), 'folds': folds, 'cells': cells}
        if metric in OUTCOMES:
            if (boot_n == 0).any():
                raise ValueError('有块抽样未含任何有效日期')
            boot = boot_sum / boot_n[:, None]
            diff = means[:-1] - means[-1]
            entry.update(delta=diff.tolist(), ci95=np.quantile(boot, [.025, .975], axis=0).T.tolist())
            if metric in PRIMARY:
                primary_points.extend(diff)
                primary_boot.append(boot)
        table[metric] = entry
    critical, ci = simultaneous(np.array(primary_points), np.column_stack(primary_boot))
    for m, intervals in zip(PRIMARY, np.split(ci, len(PRIMARY)), strict=True):
        table[m]['simultaneous_ci95'] = intervals.tolist()
    return {'horizons': list(HORIZONS), 'contrasts_vs_r7': list(HORIZONS[:-1]),
            'family_critical': critical, 'metrics': table}


def decision(summary):
    t = summary['metrics']
    checks = {}
    for i, h in enumerate(HORIZONS[:-1]):
        checks[str(h)] = {
            'both_simultaneous_lower_positive': all(t[m]['simultaneous_ci95'][i][0] > 0 for m in PRIMARY),
            'wic5_improves_four_cells': all(row[i] > row[-1] for row in t['wic5']['cells'].values()),
            'both_primary_levels_positive_four_cells': all(row[i] > 0 for m in PRIMARY for row in t[m]['cells'].values()),
            'wic1_and_net_active_positive_each_fold': all(f['means'][i] > 0 for m in ('wic1', 'net_active')
                                                           for f in t[m]['folds'].values()),
            'net_active_improves_each_fold': all(f['means'][i] > f['means'][-1] for f in t['net_active']['folds'].values()),
        }
    chosen = next((h for h in (5, 3, 1) if all(checks[str(h)].values())), None)
    return {'checks': checks, 'retest_horizon': chosen, 'status': 'retest_only' if chosen else 'do_not_advance'}
