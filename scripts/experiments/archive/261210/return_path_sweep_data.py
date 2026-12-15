"""§39：共同排序行、逐期限评价与开发期输入指纹。"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from config import pipeline as cfg
from core.eval import tilt
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from scripts.experiments.return_path_controls_loss import BINS, make_day_targets
from scripts.experiments.return_path_joint_data import MARKET, dev_file, fit_norms, make_targets
from scripts.experiments.return_path_joint_full import train_axis
from scripts.experiments.return_path_joint_protocol import KEY, ROOT, SEEDS, sha256

YEARS, HORIZONS = (2021, 2022), (1, 3, 5, 7)
COMMON_ROWS = {2021: 542585, 2022: 602099}
PROTOCOL = 's39_all7_matched_r1357_fixed8'
DEST = ROOT / 'data/experiments/nn_diagnostics/sweep39/attempt01'


def common_targets(raw, truth, device):
    truth = np.asarray(truth, dtype=np.float64)
    common = np.isfinite(truth).all(axis=1)
    days = make_day_targets(raw, truth, device)
    arms = {h: [] for h in HORIZONS}
    counts = []
    for sl, day in zip(raw.parts, days, strict=True):
        rows = np.flatnonzero(common[sl])
        counts.append(len(rows))
        ix = torch.as_tensor(rows, device=device)
        for h in HORIZONS:
            rank2 = (2 * pd.Series(truth[sl, h - 1][rows]).rank().to_numpy()).astype(np.int64)
            bins = (rank2 * BINS - 1) // (2 * len(rows)) if len(rows) else rank2
            r, b = torch.as_tensor(np.stack([rank2, bins]), device=device)
            arms[h].append(replace(day, rows=ix, rank2=r, bins=b))
    return common, arms, counts


def normalization(raw, truth, common):
    base = make_targets(raw, truth)
    mask = base.mask.copy()
    mask[:, -1] = common  # Only the rank normalization pool; path targets were packed separately.
    return fit_norms(raw, replace(base, mask=mask)), base.steps


def series(raw, truth, score, baseline):
    score, baseline = np.asarray(score, dtype=np.float64), np.asarray(baseline, dtype=np.float64)
    if (score.shape != (len(raw.keys),) or score.shape != baseline.shape or truth.shape != (len(score), 7)
            or not np.isfinite(score).all() or not np.isfinite(baseline).all()):
        raise ValueError('分数或标签未与完整候选对齐')
    alpha = alpha_for_width(5, int(np.median([s.stop - s.start for s in raw.parts])))
    daily = pd.DataFrame(index=raw.dates)
    for k in HORIZONS:
        ic = daily_weighted_ic(raw.keys['date'], score, truth[:, k - 1], alpha)
        daily[f'wic{k}'] = ic.set_index('date')['ic'] if len(ic) else np.nan
    records = []
    for s in raw.parts:
        a, b = score[s], baseline[s]
        # build_inputs sorts the full day by code before any labels are queried.
        top, ref = (np.argsort(-v, kind='stable')[:5] for v in (a, b))
        record = {'top5_overlap': len(set(top) & set(ref)) / 5, 'score_sd': float(a.std()),
                  'score_rho': pd.Series(a).rank().corr(pd.Series(b).rank()), 'candidate_rows': len(a)}
        for k in HORIZONS:
            y = truth[s, k - 1]
            record[f'valid{k}'] = int(np.isfinite(y).sum())
            record[f'excess{k}'] = (float(y[top].mean() - np.nanmean(y))
                                     if np.isfinite(y[top]).all() else np.nan)
        records.append(record)
    daily = daily.join(pd.DataFrame(records, index=raw.dates))
    t = tilt.tilt_series(raw.keys.assign(score=score), raw.keys.assign(r1=truth[:, 0]),
                         kind='breadth', top_n=5, ladder=5, buy_cost=.0008, sell_cost=.0013)
    for key in ('gross', 'active', 'cost', 'turnover_buy', 'turnover_sell', 'missing_weight'):
        daily[key] = pd.Series(t[key], index=t['dates'])
    daily['net_active'] = daily['active'] - daily['cost']
    return daily


def input_snapshot(ranges):
    paths = [cfg.META_DIR / 'feature_whitelist.csv']
    for year in (2020, 2021, 2022):
        paths.extend((cfg.CLEAN_DIR / f'daily_{year}.parquet', cfg.FEATURES_DIR / f'features_{year}.parquet'))
    files = {p.relative_to(ROOT).as_posix(): sha256(dev_file(p)) for p in paths}
    calendar = train_axis()
    logical = {'calendar_to_train_end': hashlib.sha256('\n'.join(calendar).encode()).hexdigest()}
    for year in YEARS:
        lo, hi = ranges[year]['fit'].warm, ranges[year]['test'].end
        if not '2020-01-01' <= lo < hi <= '2022-12-30':
            raise ValueError('市场指纹日期越出 Train')
        frame = pd.read_parquet(dev_file(cfg.MARKET_FEATURE_PANEL), columns=['date', *MARKET],
                                filters=[('date', '>=', lo), ('date', '<=', hi)]).sort_values('date')
        dates = pd.Index(frame['date'])
        if not dates.equals(calendar[calendar.slice_indexer(lo, hi)]):
            raise ValueError('市场指纹日轴不符')
        digest = hashlib.sha256(json.dumps(list(MARKET)).encode())
        digest.update('\n'.join(dates).encode())
        for col in MARKET:
            values = frame[col].to_numpy(dtype='<f8', copy=True, na_value=np.nan)
            values[np.isnan(values)] = np.nan
            digest.update(values.tobytes())
        logical[f'market_{lo}_{hi}'] = digest.hexdigest()
    return {'files': files, 'bounded_values': logical}
