"""阶段 A/B：复用年度冻结分数，不训练、不读 OOS。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa

from config import pipeline as cfg
from config.research import DIAGNOSTIC_YEARS, DIAGNOSTIC_SEEDS, DIAGNOSTIC_ARMS
from core.data.calendar import trading_calendar
from core.labels.return_path import BAR_COLUMNS, build_return_paths
from core.eval.fold_archive import ARCHIVE, checked_files, file_sha, read_arm, read_json, write_json
from core.eval.model_diagnostics import _annual_interval, benjamini_hochberg
from core.eval.tilt import _block_boot
from core.eval.trend_alignment import selection_daily, trend_and_adverse, replay_proxy

OUT = cfg.ACTIVE_DATA_DIR / 'experiments' / 'trend_execution_alignment' / 'stage_ab_v1'
QUOTE_COLUMNS = list(dict.fromkeys((*BAR_COLUMNS, 'preclose', 'limit_pct')))


def protocol():
    return {'id': 'stage_ab_v1', 'years': list(DIAGNOSTIC_YEARS), 'seeds': list(DIAGNOSTIC_SEEDS),
            'arms': list(DIAGNOSTIC_ARMS), 'oos_access': False, 'training': False,
            'primary': 'R10 Top5 complete-case gross excess versus same-day observable candidate pool',
            'horizons': [5, 10, 15], 'primary_reference': 'mlp',
            'comparison_family': ['mlp_minus_gbdt', 'joint_minus_joint_static'],
            'blocks': [30, 20, 40], 'bootstrap_reps': 2000,
            'quote_cap': 'per annual fold year-end; no next-year quotes, including within development',
            'missing': 'NaN, no reranking; report selected/observed counts and complete-path cohort',
            'trend': 'T-close adjusted close / adjusted close 20 market days before T - 1 > 0; diagnostic only',
            'adverse': 'minimum adjusted close relative to entry open, days 1..15; not intraday MAE',
            'execution': {'kind': 'proxy, not verified real strategy', 'slots': 5, 'hold_market_days': 10,
                          'entry': 'T+1 adjusted open', 'exit': 'entry market index+10 open; retry daily on failure',
                          'rank': 'descending score, ascending code', 'repeat': 'ignore; never refresh age',
                          'buy_failure': 'cancel, no replacement until next signal',
                          'sizing': 'T-close marked equity/5, capped by available cash including fees',
                          'cash': 'no interest', 'buy_cost': .005, 'sell_cost': .005, 'slippage': 0.,
                          'cost_status': 'unchanged historical stress assumption, NOT confirmed live fee',
                          'quote_missing': 'skip buys, defer exits, stale-mark existing positions; report unresolved positions',
                          'limit': 'open/preclose versus point-time limit_pct, tolerance .0035; missing limit blocks trade',
                          'feasibility': 'open only; NEVER use full-day close-derived is_buyable/is_sellable',
                          'year_end': 'no forced liquidation; report marked residual holdings, reset each fold'},
            'production_change': False}


def paired_stats(daily):
    d = daily.loc[daily.horizon.eq(10)].copy()
    d[['family', 'seed']] = d['model'].str.rsplit('_s', n=1, expand=True)
    wide = d.pivot(index=['year', 'date'], columns=['family', 'seed'], values='top5_excess')
    result = {}
    for left, right in (('mlp', 'gbdt'), ('joint', 'joint_static')):
        pair = wide[left]-wide[right]
        delta = pair.mean(axis=1, skipna=False)
        years = delta.groupby(level='year').mean()
        r = {'by_year': years.to_dict(), 'annual': _annual_interval(years),
             'without_reused': _annual_interval(years.loc[~years.index.isin([2021, 2022])]),
             'seed_by_year': pair.groupby(level='year').mean().to_dict(), 'blocks': {}}
        for block in (30, 20, 40):
            boots, means = [], []
            for y, x in delta.groupby(level='year'):
                x = x.dropna().to_numpy(float)
                b = _block_boot(x, block, 2000, 42+int(y))
                boots.append(b-b.mean())
                means.append(float(x.mean()))
            # Each year receives equal weight, matching the annual primary estimand.
            boot = np.mean(boots, axis=0)
            mean = np.mean(means)
            r['blocks'][str(block)] = {'ci95': (mean+np.quantile(boot, [.025, .975])).tolist(),
                                     'mde80': float(2.801585*boot.std(ddof=1))}
        result[f'{left}_minus_{right}'] = r
    qs = benjamini_hochberg({k: r['annual']['p'] for k, r in result.items()})
    for k, r in result.items():
        r['q'] = qs[k]
        a, ex = r['annual'], r['without_reused']
        r['passes_positive_gate'] = bool(a['positive_years'] >= 10 and ex['positive_years'] >= 9
                                         and a['ci95'][0] > 0 and r['q'] < .05)
    return result


def run_year(year, cal):
    folder = ARCHIVE / str(year)
    manifest = read_json(folder/'complete.json')
    panel = read_json(folder/'panel.json')
    if manifest['panel_sha256'] != file_sha(folder/'panel.json'):
        raise ValueError('panel manifest hash mismatch')
    for name in ('protocol', 'sources'):
        if manifest[f'{name}_sha256'] != file_sha(ARCHIVE/f'{name}.json'):
            raise ValueError('source archive binding mismatch')
    checked_files(folder, panel['files'])
    universe = pd.read_parquet(folder/'universe.parquet')
    predictions = {f'{a}_s{s}': read_arm(folder, f'{a}_s{s}', manifest, with_scores=True)[1]
                   for a in DIAGNOSTIC_ARMS for s in DIAGNOSTIC_SEEDS}
    axis = cal[cal <= f'{year}-12-31']
    bars = pd.concat([pd.read_parquet(cfg.CLEAN_DIR/f'daily_{y}.parquet', columns=QUOTE_COLUMNS)
                      for y in (year-1, year)], ignore_index=True)
    labels = build_return_paths(bars, axis, start=universe.date.min(), end=universe.date.max(),
                               label_end=axis[-1], horizon=15)
    trend, adverse = trend_and_adverse(bars, axis, universe)
    labels = labels.merge(adverse, on=['date', 'code'], how='left', validate='one_to_one')
    daily, selected = selection_daily(universe, predictions, labels, year, trend)
    replay, trades, stats = [], [], {}
    annual_axis = axis[axis >= f'{year}-01-01']
    annual_bars = bars.loc[bars.date.ge(annual_axis[0])]
    for name, selection in selected.groupby('model', sort=True):
        eq, tr, st = replay_proxy(annual_bars, annual_axis, selection)
        eq['year'], eq['model'] = year, name
        tr['year'], tr['model'] = year, name
        replay.append(eq)
        trades.append(tr)
        stats[name] = st
    return daily, selected, pd.concat(replay), pd.concat(trades), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', choices=DIAGNOSTIC_YEARS, default=DIAGNOSTIC_YEARS)
    args = ap.parse_args()
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    OUT.mkdir(parents=True, exist_ok=True)
    spec = protocol()
    p = OUT/'protocol.json'
    if p.exists() and read_json(p) != spec:
        raise ValueError('protocol changed; create a new version')
    if not p.exists():
        write_json(p, spec)
    files = [Path(__file__), cfg.ROOT/'core/eval/trend_alignment.py', cfg.ROOT/'core/labels/return_path.py',
             cfg.CLEAN_DIR/'market_daily.parquet']
    files += [cfg.CLEAN_DIR/f'daily_{y}.parquet' for y in range(2011, 2025)]
    sources = {str(f.relative_to(cfg.ROOT)): file_sha(f) for f in files}
    stamp = OUT/'sources.json'
    if stamp.exists() and read_json(stamp) != sources:
        raise ValueError('input/code changed; no mixing results')
    if not stamp.exists():
        write_json(stamp, sources)
    cal = pd.Index(trading_calendar())
    for year in sorted(set(args.years)):
        dest = OUT/str(year)
        if (dest/'complete.json').exists():
            m = read_json(dest/'complete.json')
            if m['sources_sha256'] != file_sha(stamp):
                raise ValueError('fold sources changed')
            for n, sha in m['files'].items():
                if file_sha(dest/n) != sha:
                    raise ValueError('fold artifact corrupted')
            print(f'{year}: verified cached fold', flush=True)
            continue
        print(f'{year}: evaluate frozen scores, no training', flush=True)
        d, s, e, t, st = run_year(year, cal)
        dest.mkdir(exist_ok=True)
        for name, frame in (('daily', d), ('selected', s), ('execution_daily', e), ('trades', t)):
            frame.to_parquet(dest/f'{name}.parquet', index=False)
        write_json(dest/'execution.json', st)
        write_json(dest/'complete.json', {'sources_sha256': file_sha(stamp),
                   'files': {f.name: file_sha(f) for f in dest.iterdir() if f.name != 'complete.json'}})
        print(f'{year}: sealed {len(d)} daily metric rows', flush=True)
    years = [y for y in DIAGNOSTIC_YEARS if (OUT/str(y)/'complete.json').exists()]
    if years != list(DIAGNOSTIC_YEARS):
        print('pilot only; no formal inference', flush=True)
        return
    if (OUT/'summary.json').exists():
        print('full summary already sealed', flush=True)
        return
    daily = pd.concat([pd.read_parquet(OUT/str(y)/'daily.parquet') for y in years])
    results = paired_stats(daily)
    means = daily.groupby(['model', 'horizon', 'segment'], dropna=False).mean(numeric_only=True).reset_index()
    means.to_parquet(OUT/'metric_means.parquet', index=False)
    annual = daily.groupby(['year', 'model', 'horizon', 'segment'], dropna=False).mean(numeric_only=True).reset_index()
    annual.to_parquet(OUT/'annual_means.parquet', index=False)
    write_json(OUT/'summary.json', {'id': spec['id'], 'years': years, 'primary': results,
                                   'unit': 'fraction, not percent; segments log return',
                                   'warning': 'complete-case descriptive outcomes, not missing-at-random assumption'})
    print(OUT/'summary.json', flush=True)


if __name__ == '__main__':
    main()
