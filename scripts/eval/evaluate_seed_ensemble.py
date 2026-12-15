"""H：复用 C 折外分数的固定双种子排名集成。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa

from config import pipeline as cfg
from core.data.calendar import trading_calendar
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.model_diagnostics import _annual_interval
from core.eval.tilt import _block_boot
from core.eval.trend_alignment import selection_daily, replay_proxy
from core.labels.return_path import BAR_COLUMNS, build_return_paths

ROOT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment'
SOURCE = ROOT/'stage_c_v1'
OUT = ROOT/'stage_h_seed_ensemble_v1'
YEARS = tuple(range(2012, 2025))


def rank_ensemble(universe, first, second):
    if any(len(x) != len(universe) or not np.isfinite(x).all() for x in (first, second)):
        raise ValueError('scores must cover identical candidates')
    return sum(pd.Series(x).groupby(universe.date.reset_index(drop=True)).rank(
        method='average', pct=True).to_numpy() for x in (first, second)) / 2


def paired_stats(delta):
    annual = delta.groupby(level='year').mean()
    stats = {'by_year': annual.to_dict(), 'annual': _annual_interval(annual),
             'without_reused': _annual_interval(annual.drop([2021, 2022])), 'blocks': {},
             'valid_days_by_year': delta.groupby(level='year').count().to_dict()}
    for block in (30, 20, 40):
        boots, means = [], []
        for year, values in delta.groupby(level='year'):
            x = values.dropna().to_numpy(float)
            if not len(x):
                raise ValueError('no valid paired outcomes in year')
            boot = _block_boot(x, block, 2000, 42+int(year))
            boots.append(boot-boot.mean())
            means.append(x.mean())
        boot = np.mean(boots, axis=0)
        stats['blocks'][str(block)] = {'ci95': (np.mean(means)+np.quantile(boot, [.025, .975])).tolist(),
                                      'mde80': float(2.801585*boot.std(ddof=1))}
    a, ex = stats['annual'], stats['without_reused']
    stats['q'] = a['p']
    stats['passes_positive_gate'] = bool(a['positive_years'] >= 10 and ex['positive_years'] >= 9
                                         and a['ci95'][0] > 0 and a['p'] < .05)
    return stats


def main():
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    if OUT.exists():
        raise FileExistsError(OUT)
    sources = read_json(SOURCE/'sources.json')
    paths = [Path(__file__), cfg.ROOT/'core/eval/trend_alignment.py',
             cfg.ROOT/'core/labels/return_path.py', SOURCE/'protocol.json', SOURCE/'sources.json']
    for year in YEARS:
        folder = SOURCE/str(year)
        record = read_json(folder/'complete.json')
        if record['binding']['protocol_sha256'] != file_sha(SOURCE/'protocol.json') or \
                record['binding']['sources_sha256'] != file_sha(SOURCE/'sources.json'):
            raise ValueError('C source binding changed')
        for name, digest in record['files'].items():
            if file_sha(folder/name) != digest:
                raise ValueError('C model archive changed')
        evaluation = read_json(folder/'evaluation.json')
        for name, digest in evaluation['files'].items():
            if file_sha(folder/name) != digest:
                raise ValueError('C evaluation archive changed')
        quote = cfg.CLEAN_DIR/f'daily_{year}.parquet'
        if file_sha(quote) != sources[str(quote.relative_to(cfg.ROOT))]:
            raise ValueError('quote differs from C')
        paths += [folder/'complete.json', folder/'evaluation.json', quote]
    OUT.mkdir()
    write_json(OUT/'protocol.json', {'id': OUT.name, 'training': False, 'oos_access': False,
               'production_change': False, 'ensemble': '0.5 percentile rank seed7 + 0.5 percentile rank seed27 per date',
               'primary': 'ensemble R10 Top5 excess minus same-day mean of C r10 seed7 and seed27',
               'reference': 'original archived single-seed daily and execution results',
               'inference': '13 development years, same gate as C; adaptive research, not independent confirmation',
               'sources': {str(p.relative_to(cfg.ROOT)): file_sha(p) for p in paths}})
    calendar = pd.Index(trading_calendar())
    all_daily, all_execution, overlaps = [], [], []
    for year in YEARS:
        print(f'{year}: evaluate fixed rank ensemble, no training', flush=True)
        folder = SOURCE/str(year)
        universe = pd.read_parquet(folder/'universe.parquet')
        scores = rank_ensemble(universe, *(np.load(folder/f'r10_s{s}.npy', allow_pickle=False) for s in (7, 27)))
        bars = pd.read_parquet(cfg.CLEAN_DIR/f'daily_{year}.parquet',
                               columns=list(dict.fromkeys((*BAR_COLUMNS, 'preclose', 'limit_pct'))))
        axis = calendar[calendar <= f'{year}-12-31']
        labels = build_return_paths(bars, axis, start=universe.date.min(), end=universe.date.max(),
                                   label_end=axis[-1], horizon=15).assign(mae_close=np.nan)
        trend = universe[['date', 'code']].assign(trend20=np.nan)
        daily, selected = selection_daily(universe, {'ensemble': scores}, labels, year, trend)
        account, trades, execution = replay_proxy(bars, axis[axis >= f'{year}-01-01'], selected)
        account = account.assign(year=year, model='ensemble')
        original = pd.read_parquet(folder/'daily.parquet')
        original = original.loc[original.model.isin(['r10_s7', 'r10_s27'])]
        original_account = pd.read_parquet(folder/'execution_daily.parquet')
        original_account = original_account.loc[original_account.model.isin(['r10_s7', 'r10_s27'])]
        all_daily.extend([daily, original])
        all_execution.extend([account, original_account])
        old_selected = pd.read_parquet(folder/'selected.parquet')
        sets = {name: frame.groupby('date').code.agg(set) for name, frame in
                old_selected.loc[old_selected.model.isin(['r10_s7', 'r10_s27'])].groupby('model')}
        for date in sets['r10_s7'].index:
            overlaps.append({'year': year, 'date': date,
                             'top5_overlap': len(sets['r10_s7'][date] & sets['r10_s27'][date])/5})
        dest = OUT/str(year)
        dest.mkdir()
        daily.to_parquet(dest/'daily.parquet', index=False)
        selected.to_parquet(dest/'selected.parquet', index=False)
        account.to_parquet(dest/'execution_daily.parquet', index=False)
        trades.to_parquet(dest/'trades.parquet', index=False)
        write_json(dest/'execution.json', execution)
    daily = pd.concat(all_daily, ignore_index=True)
    execution = pd.concat(all_execution, ignore_index=True)
    outcomes = daily.loc[daily.horizon.eq(10)].pivot(index=['year', 'date'], columns='model', values='top5_excess')
    delta = outcomes.ensemble - outcomes[['r10_s7', 'r10_s27']].mean(axis=1, skipna=False)
    wide = execution.pivot(index=['year', 'date'], columns='model', values='net_return')
    execution_delta = wide.ensemble - wide[['r10_s7', 'r10_s27']].mean(axis=1, skipna=False)
    primary = paired_stats(delta)
    execution_stats = paired_stats(execution_delta)
    pd.DataFrame(overlaps).to_parquet(OUT/'overlap.parquet', index=False)
    daily.to_parquet(OUT/'all_daily.parquet', index=False)
    execution.to_parquet(OUT/'all_execution.parquet', index=False)
    write_json(OUT/'summary.json', {'primary': primary, 'execution': execution_stats,
               'further_validation_eligible': primary['passes_positive_gate'] and execution_stats['annual']['mean'] > 0,
               'overlap_by_year': pd.DataFrame(overlaps).groupby('year').top5_overlap.mean().to_dict(),
               'protocol_sha256': file_sha(OUT/'protocol.json'),
               'files': {str(p.relative_to(OUT)): file_sha(p) for p in OUT.rglob('*') if p.is_file()}})
    print(OUT/'summary.json', flush=True)


if __name__ == '__main__':
    main()
