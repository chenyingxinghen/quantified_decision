"""D：只读封存分数，以固定 R10 Top5 终点评估技术表达。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa

from config import pipeline as cfg
from config.research import DIAGNOSTIC_REUSED_YEARS, DIAGNOSTIC_SEEDS, DIAGNOSTIC_YEARS, KEY
from core.data.calendar import trading_calendar
from core.data.research import dev_file
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.model_diagnostics import _annual_interval, benjamini_hochberg
from core.eval.trend_alignment import replay_proxy, selection_daily, trend_and_adverse
from core.labels.return_path import BAR_COLUMNS, build_return_paths
from scripts.experiments.train_technical_ablation import COMPARISONS, NAMES, OUT, ROOT, verify_files

EVAL_FILES = ('daily.parquet', 'selected.parquet', 'execution_daily.parquet', 'trades.parquet', 'execution.json')
QUOTE_COLUMNS = (*BAR_COLUMNS, 'preclose', 'limit_pct')


def evaluate_year(year, cal, contract, source_hashes, sealed):
    folder = OUT/str(year)
    scores_path = folder/'complete.json'
    weights = read_json(dev_file(scores_path))
    attest = {'fold_sha256': file_sha(scores_path), 'evaluator_sha256': file_sha(Path(__file__))}
    evaluation = folder/'evaluation.json'
    if evaluation.exists():
        m = read_json(dev_file(evaluation))
        if m['binding'] != attest:
            raise ValueError('frozen evaluation differs from this score archive')
        verify_files(folder, m, EVAL_FILES)
        return
    if any(weights['binding'][f'{name}_sha256'] != digest for name, digest in sealed.items()):
        raise ValueError('fold protocol/sources mismatch')
    model_files = ('panel.json', 'norms.json', 'universe.parquet',
                   *(f'{name}.{ext}' for name in NAMES for ext in ('pt', 'npy', 'json')))
    verify_files(folder, weights, model_files)
    first, last = f'{year}-01-01', f'{year}-12-31'
    axis = cal[cal <= last]
    universe = pd.read_parquet(folder/'universe.parquet', columns=KEY)
    predictions = {name: np.load(folder/f'{name}.npy', allow_pickle=False) for name in NAMES}
    quotes = []
    for y in (year-1, year):
        p = dev_file(cfg.CLEAN_DIR/f'daily_{y}.parquet')
        if file_sha(p) != source_hashes[p.relative_to(cfg.ROOT).as_posix()]:
            raise ValueError('registered market quotes changed')
        quotes.append(pd.read_parquet(p, columns=list(QUOTE_COLUMNS), filters=[('date', '<=', last)]))
    bars = pd.concat(quotes, ignore_index=True)
    labels = build_return_paths(bars, axis, start=universe.date.min(), end=universe.date.max(),
                               label_end=axis[-1], horizon=15)
    trend, adverse = trend_and_adverse(bars, axis, universe)
    labels = labels.merge(adverse, on=KEY, how='left', validate='one_to_one')
    daily, selected = selection_daily(universe, predictions, labels, year, trend)
    replay, trades, stats = [], [], {}
    settings = {'slots': contract['slots'], 'hold': contract['hold_market_days'],
                'buy_cost': contract['buy_cost'], 'sell_cost': contract['sell_cost']}
    annual_axis = axis[axis >= first]
    annual_bars = bars.loc[bars.date.ge(first)]
    for name, s in selected.groupby('model', sort=True):
        eq, tr, stats[name] = replay_proxy(annual_bars, annual_axis, s, **settings)
        replay.append(eq.assign(year=year, model=name))
        trades.append(tr.assign(year=year, model=name))
    for name, frame in zip(EVAL_FILES, (daily, selected, pd.concat(replay), pd.concat(trades))):
        frame.to_parquet(folder/name, index=False)
    write_json(folder/'execution.json', stats)
    write_json(evaluation, {'binding': attest, 'files': {n: file_sha(folder/n) for n in EVAL_FILES}})
    print(f'{year}: sealed evaluation', flush=True)


def paired_table(frame, col):
    data = frame.assign(arm=frame.model.str.split('_s').str[0], seed=frame.model.str.split('_s').str[1].astype(int))
    table = data.pivot(index=['year', 'date'], columns=['arm', 'seed'], values=col).sort_index()
    expected = pd.MultiIndex.from_product([('D0', 'D1', 'D2'), DIAGNOSTIC_SEEDS], names=['arm', 'seed'])
    return table.reindex(columns=expected)


def block_intervals(delta, lengths, reps):
    result = {}
    center = float(delta.groupby(level='year').mean().mean())
    for length in lengths:
        boots = []
        for year, by_year in delta.groupby(level='year'):
            x = by_year.to_numpy(float)
            endpoint = np.flatnonzero(np.isfinite(x))[-1] + 1
            x = x[:endpoint]  # Remaining NaNs keep their market-day positions inside sampled blocks.
            rng = np.random.default_rng(42+int(year))
            starts = rng.integers(0, len(x)-length+1, (reps, (len(x)+length-1)//length))
            draw = (starts[..., None] + np.arange(length)).reshape(reps, -1)[:, :len(x)]
            boot = np.nanmean(x[draw], axis=1)
            if not np.isfinite(boot).all():
                raise ValueError('empty paired bootstrap sample')
            boots.append(boot - boot.mean())
        combined = np.mean(boots, axis=0)
        result[str(length)] = {'ci95': (center+np.quantile(combined, [.025, .975])).tolist(),
                               'mde80': float(2.801585*combined.std(ddof=1))}
    return result


def paired_results(daily, execution, *, lengths, reps):
    gross = paired_table(daily.loc[daily.horizon.eq(10)], 'top5_excess')
    net = paired_table(execution, 'net_return')
    results = {}
    for left, right in COMPARISONS:
        seeds = gross[left] - gross[right]
        paired = seeds.mean(axis=1, skipna=False)
        year = paired.groupby(level='year').mean()
        reused = year.index.isin(DIAGNOSTIC_REUSED_YEARS)
        ex = (net[left] - net[right]).mean(axis=1, skipna=False).groupby(level='year').mean()
        a, b = _annual_interval(year), _annual_interval(year.loc[~reused])
        if a['years'] != len(DIAGNOSTIC_YEARS) or b['years'] != len(DIAGNOSTIC_YEARS)-len(DIAGNOSTIC_REUSED_YEARS):
            raise ValueError('formal inference requires all complete paired years')
        results[f'{left}_minus_{right}'] = {
            'annual': a, 'excluding_reused_years': b, 'by_year': year.to_dict(),
            'seed_by_year': seeds.groupby(level='year').mean().to_dict(),
            'paired_days_by_year': paired.groupby(level='year').count().to_dict(),
            'blocks': block_intervals(paired, lengths, reps),
            'execution': _annual_interval(ex), 'execution_by_year': ex.to_dict(),
        }
    q = benjamini_hochberg({k: r['annual']['p'] for k, r in results.items()})
    for name, r in results.items():
        a, b = r['annual'], r['excluding_reused_years']
        r['q'] = q[name]
        r['passes_positive_gate'] = bool(q[name] < .05 and a['ci95'][0] > 0 and a['positive_years'] >= 10
                                         and b['positive_years'] >= 9)
        r['passes_negative_gate'] = bool(q[name] < .05 and a['ci95'][1] < 0 and a['negative_years'] >= 10
                                         and b['negative_years'] >= 9)
    return results


def main():
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    if (OUT/'summary.json').exists():
        raise FileExistsError(OUT/'summary.json')
    years = tuple(y for y in DIAGNOSTIC_YEARS if (OUT/str(y)/'complete.json').is_file())
    if years != DIAGNOSTIC_YEARS:
        raise SystemExit(f'Incomplete D archive ({len(years)}/{len(DIAGNOSTIC_YEARS)}); no formal evaluation.')
    sealed = {n: file_sha(OUT/f'{n}.json') for n in ('protocol', 'sources')}
    spec, sources = (read_json(OUT/f'{n}.json') for n in ('protocol', 'sources'))
    inputs = [Path(__file__).resolve(), cfg.ROOT/'core/eval/trend_alignment.py',
              cfg.ROOT/'core/eval/model_diagnostics.py', cfg.ROOT/'core/labels/return_path.py',
              dev_file(ROOT/'stage_ab_v1/protocol.json'), dev_file(cfg.CLEAN_DIR/'market_daily.parquet')]
    if any(sources[p.relative_to(cfg.ROOT).as_posix()] != file_sha(p) for p in inputs):
        raise ValueError('evaluation inputs diverged from frozen protocol')
    replay_contract = read_json(ROOT/'stage_ab_v1/protocol.json')['execution']
    cal = pd.Index(trading_calendar())
    for y in years:
        evaluate_year(y, cal, replay_contract, sources, sealed)
    daily, execution = (pd.concat([pd.read_parquet(OUT/str(y)/name) for y in years], ignore_index=True)
                        for name in ('daily.parquet', 'execution_daily.parquet'))
    result = paired_results(daily, execution, lengths=spec['blocks'], reps=spec['bootstrap_reps'])
    daily.groupby(['year', 'model', 'horizon', 'segment'], dropna=False).mean(numeric_only=True).reset_index().to_parquet(
        OUT/'annual_means.parquet', index=False)
    write_json(OUT/'summary.json', {'id': OUT.name, 'years': list(years), 'comparisons': result,
                                    'unit': 'fraction', 'production_change': False,
                                    **{f'{n}_sha256': h for n, h in sealed.items()}})
    print(OUT/'summary.json', flush=True)


if __name__ == '__main__':
    main()
