"""窗口轴只读评价：同窗配对与季度外推诊断。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS
from core.eval.fold_archive import read_json, write_json, file_sha
from scripts.experiments.train_joint_window import OUT, BASE, YEARS, WINDOWS, SOURCES
from scripts.experiments.train_joint_loss import checked
from scripts.eval.evaluate_joint_loss import daily_metrics, annual_ci, block_ci, bh, METRICS


def main():
    baseline = pd.read_parquet(BASE/'evaluation/daily.parquet')
    baseline = baseline[baseline.year.isin(YEARS) & baseline.arm.eq('mse')].copy()
    baseline['arm'] = 'full'
    rows = [baseline]
    sources = {p: file_sha(cfg.ROOT/p) for p in SOURCES}
    for year in YEARS:
        folder = OUT/str(year)
        binding = read_json(folder/'binding.json')
        if binding['sources'] != sources:
            raise ValueError('source mismatch')
        base_binding = read_json(BASE/str(year)/'binding.json')
        for seed in DIAGNOSTIC_SEEDS:
            checked(BASE/str(year), BASE/str(year)/f'mse_s{seed}.json', base_binding)
            if file_sha(BASE/str(year)/f'mse_s{seed}.json') != binding['baseline_manifest_sha'][str(seed)]:
                raise ValueError('baseline manifest changed')
        universe = pd.read_parquet(folder/'universe.parquet')
        # Read only development quotes; same label code and hard cap as loss-axis evaluation.
        from core.data.calendar import trading_calendar
        from core.labels.return_path import BAR_COLUMNS, build_return_paths
        cal = pd.Index(trading_calendar()); cal = cal[cal <= cfg.SPLIT['val_end']]
        bars = pd.concat([pd.read_parquet(cfg.CLEAN_DIR/f'daily_{y}.parquet',
                          columns=[*BAR_COLUMNS, 'pctChg'])
                          for y in range(year, min(year+1, 2024)+1)], ignore_index=True)
        axis = cal[cal <= f'{min(year+1, 2024)}-12-31']
        lab = build_return_paths(bars, axis, start=f'{year}-01-01', end=str(universe.date.max()),
                                 label_end=str(axis[-1]), horizon=10, terminal_only=True)
        label = universe.merge(lab[['date', 'code', 'r_10']], on=['date', 'code'],
                               how='left', validate='one_to_one').r_10.to_numpy(float)
        now = universe.merge(bars[['date', 'code', 'pctChg']], on=['date', 'code'],
                             how='left', validate='one_to_one')
        direction = now.groupby('date').pctChg.mean().map(lambda v: 'up' if v > 0 else 'down').to_dict()
        for window in WINDOWS:
            for seed in DIAGNOSTIC_SEEDS:
                prefix = f'w{window}_s{seed}'
                checked(folder, folder/f'{prefix}.json', binding)
                score = np.load(folder/f'{prefix}.npy', allow_pickle=False)
                if score.shape != label.shape or not np.isfinite(score).all():
                    raise ValueError('score coverage mismatch')
                d = daily_metrics(universe, score, label, direction)
                d['year'], d['seed'], d['arm'] = year, seed, f'w{window}'
                rows.append(d)
        print(year, 'evaluated', flush=True)
    daily = pd.concat(rows, ignore_index=True)
    # Check cached full-history metrics still match the exact evaluator and label support.
    probe = daily_metrics(universe, np.load(BASE/str(year)/'mse_s7.npy'), label, direction)
    old = baseline[baseline.year.eq(year) & baseline.seed.eq(7)]
    if not np.allclose(probe[METRICS], old[METRICS], equal_nan=True, atol=1e-12):
        raise ValueError('cached baseline metric mismatch')
    annual_seed = daily.groupby(['arm', 'year', 'seed'])[METRICS].mean().reset_index()
    annual = annual_seed.groupby(['arm', 'year'])[METRICS].mean().reset_index()
    pairs = []
    for arm in ('w1', 'w3', 'w5'):
        left = daily[daily.arm.eq(arm)]
        right = daily[daily.arm.eq('full')]
        p = left.merge(right, on=['year', 'seed', 'date', 'regime'], suffixes=('_new', '_base'), validate='one_to_one')
        if len(p) != len(left) or len(p) != len(right):
            raise ValueError('paired date coverage mismatch')
        for metric in METRICS:
            p[metric] = p[f'{metric}_new'] - p[f'{metric}_base']
        p = p[['year', 'seed', 'date', 'regime', *METRICS]].copy(); p['arm'] = arm
        pairs.append(p)
    pairs = pd.concat(pairs, ignore_index=True)
    if not pairs.groupby(['arm', 'year', 'date']).seed.nunique().eq(2).all():
        raise ValueError('missing paired seed')
    day = pairs.groupby(['arm', 'year', 'date', 'regime'])[METRICS].mean().reset_index()
    summary, tests = {}, []
    for arm, sub in day.groupby('arm'):
        summary[arm] = {}
        for metric in METRICS:
            years = sub.groupby('year')[metric].mean()
            rec = annual_ci(years)
            rec['without_2015'] = annual_ci(years.drop(index=2015))
            rec['without_2021_2022'] = annual_ci(years.drop(index=[2021, 2022]))
            rec['regimes'] = {r: annual_ci(g.groupby('year')[metric].mean()) for r, g in sub.groupby('regime')}
            rec['blocks'] = {str(b): block_ci([g[metric].to_numpy() for _, g in sub.groupby('year')], b)
                             for b in (20, 30, 40)}
            summary[arm][metric] = rec
            if metric in ('ic', 'top5'):
                tests.append((arm, metric, rec['p']))
    for (arm, metric, _), q in zip(tests, bh([t[2] for t in tests]), strict=True):
        summary[arm][metric]['q'] = float(q)
    for arm in summary:
        summary[arm]['broad_improvement'] = all(
            summary[arm][m]['mean'] > 0 and summary[arm][m]['q'] < .05
            and all(r['mean'] > 0 for r in summary[arm][m]['regimes'].values()) for m in ('ic', 'top5'))
    daily['quarter'] = pd.to_datetime(daily.date).dt.quarter
    day['quarter'] = pd.to_datetime(day.date).dt.quarter
    quarter = daily.groupby(['arm', 'year', 'seed', 'quarter'])[METRICS].mean().groupby(
        ['arm', 'year', 'quarter']).mean().reset_index()
    paired_quarter = day.groupby(['arm', 'year', 'quarter'])[METRICS].mean().reset_index()
    target = OUT/'evaluation'; target.mkdir(exist_ok=True)
    daily.to_parquet(target/'daily.parquet', index=False)
    pairs.to_parquet(target/'paired_daily.parquet', index=False)
    annual_seed.to_csv(target/'annual_seed.csv', index=False)
    annual.to_csv(target/'annual.csv', index=False)
    quarter.to_csv(target/'quarter.csv', index=False)
    paired_quarter.to_csv(target/'paired_quarter.csv', index=False)
    write_json(target/'summary.json', summary)
    write_json(target/'binding.json', {'source_sha': file_sha(Path(__file__)),
        'metric_source_sha': file_sha(cfg.ROOT/'scripts/eval/evaluate_joint_loss.py'),
        'baseline_daily_sha': file_sha(BASE/'evaluation/daily.parquet'), 'years': list(YEARS),
        'quote_cap': cfg.SPLIT['val_end']})
    print(annual.groupby('arm')[METRICS].mean().to_string())
    for arm in summary:
        for m in ('ic', 'top5'):
            r = summary[arm][m]
            print(arm, m, 'delta', r['mean'], 'positive', r['positive_years'],
                  'CI', (r['ci_low'], r['ci_high']), 'q', r['q'])
    print('quarter diagnostics (not causal model aging):')
    print(quarter.groupby(['arm', 'quarter'])[METRICS].mean().to_string())


if __name__ == '__main__':
    main()
