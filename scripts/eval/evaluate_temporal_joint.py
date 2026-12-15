"""只读信息流三折档案：排序配对与路径形状分开评价，不作晋级判定。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS
from core.data.calendar import trading_calendar
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.temporal_joint_fit import path_targets
from core.labels.return_path import BAR_COLUMNS
from scripts.eval.evaluate_joint_loss import daily_metrics, annual_ci, block_ci, bh, METRICS
from scripts.experiments.train_joint_loss import OUT as BASE, checked
from scripts.experiments.train_temporal_joint import OUT, YEARS, ARMS, SOURCES

COMPARISONS = [('baseline_multi', 'baseline_score'), ('temporal_score', 'baseline_score'),
               ('temporal_multi', 'baseline_multi'), ('temporal_multi', 'temporal_score')]


def correlation(x, y, rank=False):
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    if rank: x, y = rankdata(x), rankdata(y)
    return float(np.corrcoef(x, y)[0, 1])


def path_metrics(universe, pred, truth, common_pred, common_true):
    rows = []
    for d, (date, ids) in enumerate(universe.groupby('date', sort=True).indices.items()):
        for h in range(10):
            p, y = pred[ids, h], truth[ids, h]
            valid = np.isfinite(y)
            rows.append({'date': date, 'kind': 'stock', 'horizon': h+1,
                         'ic': correlation(p, y, True),
                         'mae': np.abs(p[valid]-y[valid]).mean() if valid.any() else np.nan,
                         'zero_mae': np.abs(y[valid]).mean() if valid.any() else np.nan,
                         'n': int(valid.sum())})
        fractions = np.arange(1, 10)/10
        true_shape = truth[ids, :9] - truth[ids, 9:10]*fractions
        pred_shape = pred[ids, :9] - pred[ids, 9:10]*fractions
        valid = np.isfinite(true_shape)
        rows.append({'date': date, 'kind': 'shape', 'horizon': 0,
                     'ic': correlation(pred_shape.flatten(), true_shape.flatten(), True),
                     'mae': np.abs(pred_shape[valid]-true_shape[valid]).mean() if valid.any() else np.nan,
                     'zero_mae': np.abs(true_shape[valid]).mean() if valid.any() else np.nan,
                     'n': int(valid.sum())})
    # 市场只有日级样本，相关须沿日期计算，不能在截面里重复N次。
    for h in range(10):
        p, y = common_pred[:, h], common_true[:, h]
        valid = np.isfinite(y)
        rows.append({'date': 'annual', 'kind': 'market', 'horizon': h+1,
                     'ic': correlation(p, y),
                     'mae': np.abs(p[valid]-y[valid]).mean() if valid.any() else np.nan,
                     'zero_mae': np.abs(y[valid]).mean() if valid.any() else np.nan,
                     'n': int(valid.sum())})
    return pd.DataFrame(rows)


def summarize(daily):
    pairs = []
    for left, right in COMPARISONS:
        a, b = daily[daily.arm.eq(left)], daily[daily.arm.eq(right)]
        m = a.merge(b, on=['year', 'date', 'seed', 'regime'], suffixes=('_a', '_b'), validate='one_to_one')
        if len(m) != len(a) or len(m) != len(b): raise ValueError('unpaired candidate dates')
        for metric in METRICS: m[metric] = m[f'{metric}_a']-m[f'{metric}_b']
        m['comparison'] = f'{left}-{right}'
        pairs.append(m[['year', 'date', 'seed', 'regime', 'comparison', *METRICS]])
    paired = pd.concat(pairs, ignore_index=True)
    if not paired.groupby(['comparison', 'year', 'date']).seed.nunique().eq(2).all():
        raise ValueError('missing paired seed')
    day = paired.groupby(['comparison', 'year', 'date', 'regime'])[METRICS].mean().reset_index()
    result, tests = {}, []
    for name, g in day.groupby('comparison'):
        result[name] = {}
        for metric in METRICS:
            rec = annual_ci(g.groupby('year')[metric].mean())
            finite = [s[metric].dropna().to_numpy() for _, s in g.groupby('year')]
            rec['blocks'] = {str(b): block_ci(finite, b) for b in (20, 30, 40)}
            rec['regimes'] = {r: annual_ci(sub.groupby('year')[metric].mean())
                              for r, sub in g.groupby('regime')}
            result[name][metric] = rec
            if metric in ('ic', 'top5'): tests.append((name, metric, rec['p']))
    for (name, metric, _), q in zip(tests, bh([v[2] for v in tests]), strict=True):
        result[name][metric]['exploratory_q'] = float(q)
    return paired, result


def main():
    cal = pd.Index(trading_calendar()); cal = cal[cal <= cfg.SPLIT['val_end']]
    sources = {p: file_sha(cfg.ROOT/p) for p in SOURCES}
    baseline_daily = pd.read_parquet(BASE/'evaluation/daily.parquet')
    baseline_daily = baseline_daily[baseline_daily.year.isin(YEARS) & baseline_daily.arm.eq('mse')].copy()
    baseline_daily['arm'] = 'baseline_score'
    daily = [baseline_daily]; curves = []; bindings = {}
    for year in YEARS:
        folder = OUT/str(year); binding = read_json(folder/'binding.json')
        if binding['sources'] != sources: raise ValueError('source changed')
        old = read_json(BASE/str(year)/'binding.json')
        if binding['baseline'] != file_sha(BASE/str(year)/'binding.json'):
            raise ValueError('baseline changed')
        universe = pd.read_parquet(folder/'universe.parquet')
        years = range(year, min(year+1, 2024)+1)
        bars = pd.concat([pd.read_parquet(cfg.CLEAN_DIR/f'daily_{y}.parquet',
                         columns=[*BAR_COLUMNS, 'pctChg']) for y in years], ignore_index=True)
        truth, market, _ = path_targets(universe, bars, cal, str(cal[cal <= f'{min(year+1, 2024)}-12-31'][-1]))
        truth *= .05; market *= .05
        now = universe.merge(bars[['date', 'code', 'pctChg']], on=['date', 'code'], how='left', validate='one_to_one')
        direction = now.groupby('date').pctChg.mean().map(lambda v: 'up' if v > 0 else 'down').to_dict()
        # 缓存基线必须同当前候选、当前标签、当前分层逐日重现。
        for seed in DIAGNOSTIC_SEEDS:
            checked(BASE/str(year), BASE/str(year)/f'mse_s{seed}.json', old)
            score = np.load(BASE/str(year)/f'mse_s{seed}.npy', allow_pickle=False)
            probe = daily_metrics(universe, score, truth[:, -1], direction)
            cached = baseline_daily[baseline_daily.year.eq(year) & baseline_daily.seed.eq(seed)].sort_values('date')
            np.testing.assert_allclose(probe[METRICS].to_numpy(), cached[METRICS].to_numpy(), atol=1e-7, rtol=1e-6)
        for arm in ARMS:
            for seed in DIAGNOSTIC_SEEDS:
                checked(folder, folder/f'{arm}_s{seed}.json', binding)
                with np.load(folder/f'{arm}_s{seed}.npz', allow_pickle=False) as output:
                    score, pred, common = output['score'], output['path'], output['market']
                if score.shape != (len(universe),) or pred.shape != truth.shape or common.shape != market.shape:
                    raise ValueError('output coverage mismatch')
                d = daily_metrics(universe, score, truth[:, -1], direction)
                d['year'], d['arm'], d['seed'] = year, arm, seed; daily.append(d)
                if arm.endswith('_multi'):
                    p = path_metrics(universe, pred, truth, common, market)
                    p['year'], p['arm'], p['seed'] = year, arm, seed; curves.append(p)
        bindings[str(year)] = binding
        print(f'{year}: evaluated', flush=True)
    daily = pd.concat(daily, ignore_index=True); path = pd.concat(curves, ignore_index=True)
    paired, summary = summarize(daily)
    annual_seed = daily.groupby(['year', 'arm', 'seed'])[METRICS].mean().reset_index()
    annual = annual_seed.groupby(['year', 'arm'])[METRICS].mean().reset_index()
    target = OUT/'evaluation'; target.mkdir(exist_ok=True)
    daily.to_parquet(target/'daily.parquet', index=False)
    paired.to_parquet(target/'paired_daily.parquet', index=False)
    path.to_parquet(target/'path_daily.parquet', index=False)
    annual_seed.to_csv(target/'annual_seed.csv', index=False); annual.to_csv(target/'annual.csv', index=False)
    path.groupby(['year', 'arm', 'seed', 'kind', 'horizon'])[['ic', 'mae', 'zero_mae']].mean().to_csv(target/'path_annual_seed.csv')
    write_json(target/'summary.json', summary)
    write_json(target/'binding.json', {'folds': bindings, 'evaluation_source': file_sha(Path(__file__)),
               'quote_cap': '2024-12-31', 'status': 'three-year exploratory pilot; no promotion decision'})
    print(annual.groupby('arm')[METRICS].mean().to_string(), flush=True)
    for name, rec in summary.items():
        print(name, {m: {k: rec[m][k] for k in ('mean', 'positive_years', 'exploratory_q')}
                    for m in ('ic', 'top5')}, flush=True)


if __name__ == '__main__':
    main()
