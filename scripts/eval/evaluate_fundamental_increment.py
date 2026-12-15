"""只读评价 I 臂：复用 C 的封存日表/账户，检验 57 列对 49 列的配对增量。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa

from config import pipeline as cfg
from config.research import DIAGNOSTIC_YEARS, DIAGNOSTIC_SEEDS
from core.data.calendar import trading_calendar
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.model_diagnostics import _annual_interval
from core.eval.tilt import _block_boot
from core.eval.trend_alignment import replay_proxy, selection_daily, trend_and_adverse
from core.labels.return_path import BAR_COLUMNS, build_return_paths

ROOT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_i_fundamental_v1'
CONTROL = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_c_v1'
KEY = ['date', 'code']


def verify(folder, names):
    for name, sha in names.items():
        if file_sha(folder/name) != sha:
            raise ValueError(f'archive hash mismatch: {folder/name}')


def main():
    pa.set_cpu_count(4)
    cal = pd.Index(trading_calendar())
    frames = []
    for year in DIAGNOSTIC_YEARS:
        folder = ROOT/str(year)
        control = CONTROL/str(year)
        record = read_json(folder/'complete.json')
        verify(folder, record['files'])
        control_eval = read_json(control/'evaluation.json')
        verify(control, control_eval['files'])
        if (folder/'evaluation.json').exists():
            check = read_json(folder/'evaluation.json')
            if check['script_sha256'] != file_sha(Path(__file__)):
                raise ValueError('evaluation script changed')
            verify(folder, check['files'])
            frames.append(pd.read_parquet(folder/'daily.parquet'))
            continue
        print(f'{year}: evaluate fundamental increment', flush=True)
        universe = pd.read_parquet(folder/'universe.parquet', columns=KEY)
        predictions = {f'fund_s{s}': np.load(folder/f'fund_s{s}.npy', allow_pickle=False)
                       for s in DIAGNOSTIC_SEEDS}
        columns = list(dict.fromkeys((*BAR_COLUMNS, 'preclose', 'limit_pct')))
        bars = pd.concat([pd.read_parquet(cfg.CLEAN_DIR/f'daily_{y}.parquet', columns=columns)
                          for y in (year-1, year)], ignore_index=True)
        axis = cal[cal <= f'{year}-12-31']
        labels = build_return_paths(bars, axis, start=universe.date.min(), end=universe.date.max(),
                                    label_end=axis[-1], horizon=15)
        trend, adverse = trend_and_adverse(bars, axis, universe)
        labels = labels.merge(adverse, on=KEY, how='left', validate='one_to_one')
        daily, selected = selection_daily(universe, predictions, labels, year, trend)
        daily.to_parquet(folder/'daily.parquet', index=False)
        selected.to_parquet(folder/'selected.parquet', index=False)
        replay, trades, stats = [], [], {}
        for name, s in selected.groupby('model', sort=True):
            e, t, st = replay_proxy(bars.loc[bars.date.ge(f'{year}-01-01')],
                                    axis[axis >= f'{year}-01-01'], s)
            e['year'], e['model'] = year, name
            t['year'], t['model'] = year, name
            replay.append(e)
            trades.append(t)
            stats[name] = st
        pd.concat(replay).to_parquet(folder/'execution_daily.parquet', index=False)
        pd.concat(trades).to_parquet(folder/'trades.parquet', index=False)
        write_json(folder/'execution.json', stats)
        write_json(folder/'evaluation.json', {'script_sha256': file_sha(Path(__file__)),
                   'files': {n: file_sha(folder/n) for n in ('daily.parquet', 'selected.parquet',
                             'execution_daily.parquet', 'trades.parquet', 'execution.json')}})
        frames.append(daily)
    d = pd.concat(frames, ignore_index=True)
    d[['family', 'seed']] = d.model.str.rsplit('_s', n=1, expand=True)
    primary = d.loc[d.horizon.eq(10)].pivot(index=['year', 'date'], columns=['family', 'seed'],
                                           values='top5_excess')
    control_frames = [pd.read_parquet(CONTROL/str(y)/'daily.parquet') for y in DIAGNOSTIC_YEARS]
    c = pd.concat(control_frames, ignore_index=True)
    c[['family', 'seed']] = c.model.str.rsplit('_s', n=1, expand=True)
    c_primary = c.loc[c.horizon.eq(10)].pivot(index=['year', 'date'], columns=['family', 'seed'],
                                              values='top5_excess')
    pairs = primary['fund']-c_primary['r10']
    delta = pairs.mean(axis=1, skipna=False)
    annual = delta.groupby(level='year').mean()
    stats = {'by_year': annual.to_dict(), 'annual': _annual_interval(annual),
             'without_reused': _annual_interval(annual.loc[~annual.index.isin([2021, 2022])]),
             'seed_by_year': pairs.groupby(level='year').mean().to_dict(), 'blocks': {}}
    for b in (30, 20, 40):
        centered, means = [], []
        for y, x in delta.groupby(level='year'):
            x = x.dropna().to_numpy(float)
            boot = _block_boot(x, b, 2000, 42+int(y))
            centered.append(boot-boot.mean())
            means.append(x.mean())
        boot = np.mean(centered, axis=0)
        stats['blocks'][str(b)] = {'ci95': (np.mean(means)+np.quantile(boot, [.025, .975])).tolist(),
                                   'mde80': float(2.801585*boot.std(ddof=1))}
    stats['q'] = stats['annual']['p']
    a, ex = stats['annual'], stats['without_reused']
    stats['passes_positive_gate'] = bool(a['positive_years'] >= 10 and ex['positive_years'] >= 9
                                         and a['ci95'][0] > 0 and stats['q'] < .05)
    ex_frames = [pd.read_parquet(folder/'execution_daily.parquet') for folder in
                 (ROOT/str(y) for y in DIAGNOSTIC_YEARS)]
    execution = pd.concat(ex_frames, ignore_index=True)
    execution[['family', 'seed']] = execution.model.str.rsplit('_s', n=1, expand=True)
    e_primary = execution.pivot(index=['year', 'date'], columns=['family', 'seed'], values='net_return')
    c_exec_frames = [pd.read_parquet(CONTROL/str(y)/'execution_daily.parquet') for y in DIAGNOSTIC_YEARS]
    c_execution = pd.concat(c_exec_frames, ignore_index=True)
    c_execution[['family', 'seed']] = c_execution.model.str.rsplit('_s', n=1, expand=True)
    c_eprimary = c_execution.pivot(index=['year', 'date'], columns=['family', 'seed'], values='net_return')
    ex_delta = (e_primary['fund']-c_eprimary['r10']).mean(axis=1, skipna=False)
    execution_stats = _annual_interval(ex_delta.groupby(level='year').mean())
    execution_stats['by_year'] = ex_delta.groupby(level='year').mean().to_dict()
    if (ROOT/'summary.json').exists():
        raise FileExistsError(ROOT/'summary.json')
    write_json(ROOT/'summary.json', {'primary': stats, 'execution_daily_paired': execution_stats,
                                     'years': list(DIAGNOSTIC_YEARS), 'production_change': False,
                                     'control': 'stage_c_v1:r10'})
    d.groupby(['year', 'family', 'seed', 'horizon', 'segment'], dropna=False).mean(numeric_only=True).reset_index().to_parquet(ROOT/'annual_means.parquet', index=False)
    print(ROOT/'summary.json', flush=True)


if __name__ == '__main__':
    main()
