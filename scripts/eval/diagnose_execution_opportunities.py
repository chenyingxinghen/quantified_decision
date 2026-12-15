"""F：冻结 C/D 分数在共同账户快照下的执行机会诊断。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS, DIAGNOSTIC_YEARS
from core.data.calendar import trading_calendar
from core.data.research import dev_file
from core.eval.execution_opportunity import counterfactual_orders, execution_snapshots
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.model_diagnostics import _annual_interval
from core.labels.return_path import BAR_COLUMNS, build_return_paths

ROOT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment'
OUT = ROOT/'stage_f_opportunity_v6'
AB = ROOT/'stage_ab_v1'
C = ROOT/'stage_c_v1'
D = ROOT/'stage_d_v1'
PAIRS = {
    'C_r10_minus_r1': {'left': 'r10', 'right': 'r1', 'stage': C},
    'D_D1_minus_D0': {'left': 'D1', 'right': 'D0', 'stage': D},
    'D_D1_minus_D2': {'left': 'D1', 'right': 'D2', 'stage': D},
}
EVAL_FILES = ('daily.parquet', 'selected.parquet', 'execution_daily.parquet', 'trades.parquet', 'execution.json')
QUOTE_COLUMNS = list(dict.fromkeys((*BAR_COLUMNS, 'preclose', 'limit_pct')))


def verify_stage(stage, year, evaluator):
    protocol = read_json(stage/'protocol.json')
    sources = read_json(stage/'sources.json')
    source_hash = file_sha(stage/'sources.json')
    complete_path = stage/str(year)/'complete.json'
    complete = read_json(complete_path)
    if complete['binding']['protocol_sha256'] != file_sha(stage/'protocol.json') or \
            complete['binding']['sources_sha256'] != source_hash:
        raise ValueError(f'{stage.name}/{year}: fold binding mismatch')
    for name, digest in complete['files'].items():
        if file_sha(stage/str(year)/name) != digest:
            raise ValueError(f'{stage.name}/{year}: archived model file changed: {name}')
    evaluation_path = stage/str(year)/'evaluation.json'
    evaluation = read_json(evaluation_path)
    if stage == C:
        if evaluation['script_sha256'] != file_sha(evaluator):
            raise ValueError(f'{stage.name}/{year}: evaluator fingerprint mismatch')
    else:
        if evaluation['binding'] != {'fold_sha256': file_sha(complete_path),
                                     'evaluator_sha256': file_sha(evaluator)}:
            raise ValueError(f'{stage.name}/{year}: evaluation binding mismatch')
    for name, digest in evaluation['files'].items():
        if file_sha(stage/str(year)/name) != digest:
            raise ValueError(f'{stage.name}/{year}: evaluation file changed: {name}')
    return protocol, sources


def source_entry(sources, relative):
    normalized = {key.replace('\\', '/'): value for key, value in sources.items()}
    return normalized.get(relative)


def _model_data(selected, execution, model):
    selections = selected.loc[selected.model.eq(model)].sort_values(['date'], kind='stable')
    if selections.duplicated(['date', 'code']).any():
        raise ValueError(f'duplicate archived selection: {model}')
    by_date = {date: group.code.tolist() for date, group in selections.groupby('date', sort=True)}
    account = execution.loc[execution.model.eq(model)].sort_values('date', kind='stable')
    if account.date.duplicated().any():
        raise ValueError(f'duplicate archived account date: {model}')
    return by_date, account


def audit_year(year, calendar, contract, source_hashes):
    c_protocol, c_sources = verify_stage(C, year, cfg.ROOT/'scripts/eval/evaluate_supervision.py')
    d_protocol, d_sources = verify_stage(D, year, cfg.ROOT/'scripts/eval/evaluate_technical_ablation.py')
    if c_protocol['execution'] != 'unchanged stage_ab_v1 proxy':
        raise ValueError('C execution contract reference changed')
    quote_paths = {year: source_hashes[year]}
    for source_map in (c_sources, d_sources):
        for quote_year, quote_path in quote_paths.items():
            expected = source_entry(source_map, f'data/clean/daily_{quote_year}.parquet')
            if expected is None or expected != file_sha(quote_path):
                raise ValueError(f'{year}: quote source differs from sealed evaluation')
    c_selected = pd.read_parquet(C/str(year)/'selected.parquet')
    c_daily = pd.read_parquet(C/str(year)/'daily.parquet')
    c_execution = pd.read_parquet(C/str(year)/'execution_daily.parquet')
    d_selected = pd.read_parquet(D/str(year)/'selected.parquet')
    d_daily = pd.read_parquet(D/str(year)/'daily.parquet')
    d_execution = pd.read_parquet(D/str(year)/'execution_daily.parquet')
    bars = pd.concat([pd.read_parquet(path, columns=QUOTE_COLUMNS)
                      for path in quote_paths.values()], ignore_index=True)
    quote = bars.set_index(['date', 'code'])
    days = [date for date in calendar if f'{year}-01-01' <= date <= f'{year}-12-31']
    labels = build_return_paths(bars, calendar, start=min(c_selected.date.min(), d_selected.date.min()),
                                end=max(c_selected.date.max(), d_selected.date.max()),
                                label_end=days[-1], horizon=10, terminal_only=True)
    label_lookup = labels.set_index(['date', 'code']).r_10.to_dict()
    pool_by_model = {}
    for daily in (c_daily, d_daily):
        r10 = daily.loc[daily.horizon.eq(10)]
        for model, frame in r10.groupby('model'):
            pool_by_model[model] = frame.set_index('date').pool_gross.to_dict()
    settings = {'slots': contract['slots'], 'hold': contract['hold_market_days'],
                'buy_cost': contract['buy_cost'], 'sell_cost': contract['sell_cost']}
    selections_by_model, excess_by_model, snapshots_by_model = {}, {}, {}
    for stage_data in ((c_selected, c_daily, c_execution, ('r1', 'r10')),
                       (d_selected, d_daily, d_execution, ('D0', 'D1', 'D2'))):
        selected, daily, execution, arms = stage_data
        for arm in arms:
            for seed in DIAGNOSTIC_SEEDS:
                model = f'{arm}_s{seed}'
                by_date, account = _model_data(selected, execution, model)
                daily_model = daily.loc[daily.model.eq(model) & daily.horizon.eq(10)]
                if daily_model.date.duplicated().any():
                    raise ValueError(f'duplicate archived R10 outcome date: {model}')
                excess_by_model[model] = daily_model.set_index('date').top5_excess.to_dict()
                selection_rows = selected.loc[selected.model.eq(model), ['date', 'code']]
                snapshots = execution_snapshots(quote, days, selection_rows, **settings)
                if len(snapshots) != len(account) or [s['date'] for s in snapshots] != account.date.tolist():
                    raise ValueError(f'{year}/{model}: snapshot dates differ from sealed account')
                expected_positions = account.positions.to_numpy(int)
                actual_positions = np.array([len(s['held']) for s in snapshots])
                if not np.array_equal(expected_positions, actual_positions) or not np.allclose(
                        account.cash.to_numpy(float), [s['cash'] for s in snapshots], rtol=0, atol=1e-10):
                    raise ValueError(f'{year}/{model}: reconstructed snapshot differs from sealed ledger')
                selections_by_model[model] = by_date
                snapshots_by_model[model] = snapshots
    records, order_records = [], []
    for comparison, pair in PAIRS.items():
        arms = (pair['left'], pair['right'])
        for seed in DIAGNOSTIC_SEEDS:
            left, right = (f'{arm}_s{seed}' for arm in arms)
            reference = snapshots_by_model[right]
            left_dates = selections_by_model[left]
            right_dates = selections_by_model[right]
            for snapshot in reference:
                date = snapshot['date']
                for model, candidate_map in ((left, left_dates), (right, right_dates)):
                    codes = candidate_map.get(date, [])
                    orders = counterfactual_orders(snapshot, codes, quote, days, **settings)
                    for order in orders:
                        order['r10_label'] = label_lookup.get((date, order['code']), np.nan)
                    head_labels = [order['r10_label'] for order in orders if np.isfinite(order['r10_label'])]
                    submitted_gross = float(np.mean(head_labels)) if head_labels else np.nan
                    fill_labels = [order['r10_label'] for order in orders
                                   if order['status'] == 'filled' and np.isfinite(order['r10_label'])]
                    filled_gross = float(np.mean(fill_labels)) if fill_labels else np.nan
                    pool_gross = pool_by_model[model].get(date, np.nan)
                    held_selected = sum(code in snapshot['held'] for code in codes)
                    fills = [order for order in orders if order['status'] == 'filled']
                    closed = [order for order in fills if order['exit_status'] in ('on_time', 'delayed')]
                    context = {'year': year, 'date': date, 'comparison': comparison, 'seed': seed,
                               'reference_model': right, 'model': model,
                               'top5_excess': excess_by_model[model].get(date, np.nan)}
                    order_records.extend(context | order for order in orders)
                    records.append({
                        **context, 'slots_available': snapshot['slots_available'], 'cash': snapshot['cash'],
                        'held_count': len(snapshot['held']), 'top5_selected': len(codes),
                        'held_selected': held_selected, 'eligible_top5': len(codes)-held_selected,
                        'submitted': len(orders), 'open_fills': len(fills),
                        'submitted_label_count': len(head_labels), 'filled_label_count': len(fill_labels),
                        'submitted_r10_gross': submitted_gross,
                        'submitted_r10_excess': submitted_gross - pool_gross,
                        'filled_r10_gross': filled_gross,
                        'filled_r10_excess': filled_gross - pool_gross,
                        'buy_failed': sum(order['status'] == 'buy_failed' for order in orders),
                        'cash_limited': sum(order['status'] == 'cash_limited' for order in orders),
                        'cash_capped': sum(order['cash_capped'] for order in orders),
                        'invested_value': float(sum(order['invested_value'] for order in orders)),
                        'closed_on_time': sum(order['exit_status'] == 'on_time' for order in fills),
                        'closed_delayed': sum(order['exit_status'] == 'delayed' for order in fills),
                        'unresolved': sum(order['exit_status'] == 'unresolved' for order in fills),
                        'gross_return_closed': float(np.mean([order['gross_return'] for order in closed])) if closed else np.nan,
                        'net_return_closed': float(np.mean([order['net_return'] for order in closed])) if closed else np.nan,
                    })
    return pd.DataFrame(records), pd.DataFrame(order_records)


def summarize(opportunities):
    metrics = ['top5_excess', 'submitted_r10_gross', 'submitted_r10_excess',
               'filled_r10_gross', 'filled_r10_excess', 'submitted_label_count', 'filled_label_count',
               'eligible_top5', 'submitted', 'open_fills', 'buy_failed', 'cash_limited',
               'cash_capped', 'invested_value', 'closed_on_time', 'closed_delayed', 'unresolved',
               'gross_return_closed', 'net_return_closed']
    annual = (opportunities.groupby(['year', 'comparison', 'model'], as_index=False)
              .agg(seed_days=('date', 'size'), vacancy_seed_days=('slots_available', lambda x: int(x.gt(0).sum())),
                   mean_slots_available=('slots_available', 'mean'),
                   **{f'mean_{metric}': (metric, 'mean') for metric in metrics}))
    pair_specs = {'C_r10_minus_r1': ('r10', 'r1'), 'D_D1_minus_D0': ('D1', 'D0'),
                  'D_D1_minus_D2': ('D1', 'D2')}
    paired_rows = []
    for comparison, (left, right) in pair_specs.items():
        pair = opportunities.loc[opportunities.comparison.eq(comparison)].pivot(
            index=['year', 'date'], columns='model', values=metrics)
        for metric in metrics:
            wide = pair[metric]
            seed_deltas = pd.concat([
                wide[f'{left}_s{seed}'] - wide[f'{right}_s{seed}']
                for seed in DIAGNOSTIC_SEEDS], axis=1)
            per_year = seed_deltas.groupby(level='year').mean().mean(axis=1, skipna=False)
            stats = _annual_interval(per_year)
            vacancy_seed_years, vacancy_counts, vacancy_valid_counts = [], [], []
            for seed in DIAGNOSTIC_SEEDS:
                seed_delta = wide[f'{left}_s{seed}'] - wide[f'{right}_s{seed}']
                vacancy = opportunities.loc[(opportunities.comparison.eq(comparison)) &
                                             opportunities.model.eq(f'{right}_s{seed}') &
                                             opportunities.slots_available.gt(0), ['year', 'date']]
                vacancy_index = pd.MultiIndex.from_frame(vacancy.drop_duplicates())
                vacancy_delta = seed_delta.where(seed_delta.index.isin(vacancy_index))
                vacancy_seed_years.append(vacancy_delta.groupby(level='year').mean())
                vacancy_counts.append(pd.Series(seed_delta.index.isin(vacancy_index),
                                                index=seed_delta.index).groupby(level='year').sum())
                vacancy_valid_counts.append(vacancy_delta.groupby(level='year').count())
            vacancy_by_year = pd.concat(vacancy_seed_years, axis=1).mean(axis=1, skipna=False)
            vacancy_stats = _annual_interval(vacancy_by_year)
            vacancy_counts = pd.concat(vacancy_counts, axis=1).sum(axis=1)
            valid_counts = seed_deltas.groupby(level='year').count()
            paired_rows.append({'comparison': comparison, 'metric': metric,
                                'mean_annual_difference': stats['mean'],
                                'ci95_across_years': stats['ci95'],
                                'positive_years': stats['positive_years'],
                                'negative_years': stats['negative_years'],
                                'vacancy_mean_annual_difference': vacancy_stats['mean'],
                                'vacancy_ci95_across_years': vacancy_stats['ci95'],
                                'vacancy_positive_years': vacancy_stats['positive_years'],
                                'vacancy_negative_years': vacancy_stats['negative_years'],
                                'vacancy_seed_days_by_year': vacancy_counts.to_dict(),
                                'valid_paired_seed_days_by_year': valid_counts.sum(axis=1).to_dict(),
                                'valid_paired_days_by_year_seed': {
                                    str(seed): valid_counts.iloc[:, i].to_dict()
                                    for i, seed in enumerate(DIAGNOSTIC_SEEDS)},
                                'vacancy_valid_paired_seed_days_by_year': pd.concat(
                                    vacancy_valid_counts, axis=1).sum(axis=1).to_dict(),
                                'years': stats['years'], 'vacancy_years': vacancy_stats['years'],
                                'excluding_2021_2022': _annual_interval(per_year.drop([2021, 2022], errors='ignore')),
                                'vacancy_excluding_2021_2022': _annual_interval(
                                    vacancy_by_year.drop([2021, 2022], errors='ignore')),
                                'by_year': per_year.to_dict(),
                                'vacancy_by_year': vacancy_by_year.to_dict()})
    return annual, paired_rows


def main():
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    product = dev_file(OUT/'summary.json')
    if product.exists():
        raise FileExistsError(product)
    contract = read_json(AB/'protocol.json')['execution']
    calendar = pd.Index(trading_calendar())
    quote_paths = {year: dev_file(cfg.CLEAN_DIR/f'daily_{year}.parquet') for year in DIAGNOSTIC_YEARS}
    quote_hashes = {year: file_sha(path) for year, path in quote_paths.items()}
    protocol = {
        'id': OUT.name, 'years': list(DIAGNOSTIC_YEARS), 'seeds': list(DIAGNOSTIC_SEEDS),
        'comparisons': {name: {'left': pair['left'], 'right': pair['right'],
                              'reference_snapshot': pair['right'], 'stage': pair['stage'].name}
                        for name, pair in PAIRS.items()},
        'snapshot': 'same right-arm T-close cash, held codes, and available slots for both arms; reconstructed from sealed proxy ledger',
        'candidate_rule': 'archived ranked Top5 only; remove currently held codes then take the first available-slot count; no future feasibility filtering or replacement',
        'entry_exit': 'unchanged stage_ab_v1 proxy; future open feasibility is outcome attribution only',
        'inference': 'exploratory; paired seed-day differences summarized by year equally; no promotion gate or model search',
        'execution_contract': contract, 'oos_access': False, 'training': False, 'production_change': False,
        'sources': {
            'scripts/eval/diagnose_execution_opportunities.py': file_sha(Path(__file__)),
            'core/eval/execution_opportunity.py': file_sha(cfg.ROOT/'core/eval/execution_opportunity.py'),
            'core/eval/trend_alignment.py': file_sha(cfg.ROOT/'core/eval/trend_alignment.py'),
            'scripts/eval/evaluate_supervision.py': file_sha(cfg.ROOT/'scripts/eval/evaluate_supervision.py'),
            'scripts/eval/evaluate_technical_ablation.py': file_sha(cfg.ROOT/'scripts/eval/evaluate_technical_ablation.py'),
            'data/experiments/trend_execution_alignment/stage_ab_v1/protocol.json': file_sha(AB/'protocol.json'),
            'data/experiments/trend_execution_alignment/stage_c_v1/protocol.json': file_sha(C/'protocol.json'),
            'data/experiments/trend_execution_alignment/stage_d_v1/protocol.json': file_sha(D/'protocol.json'),
            **{f'data/clean/daily_{year}.parquet': quote_hashes[year] for year in DIAGNOSTIC_YEARS},
        },
    }
    OUT.mkdir(exist_ok=True)
    protocol_path = OUT/'protocol.json'
    if protocol_path.exists():
        if read_json(protocol_path) != protocol:
            raise ValueError('protocol/source changed; create a new version')
    else:
        write_json(protocol_path, protocol)
    all_rows, all_orders = [], []
    for year in DIAGNOSTIC_YEARS:
        print(f'{year}: verify sealed ledgers and compare common snapshots', flush=True)
        year_rows, year_orders = audit_year(year, calendar, contract, quote_paths)
        all_rows.append(year_rows)
        all_orders.append(year_orders)
    opportunities = pd.concat(all_rows, ignore_index=True)
    order_details = pd.concat(all_orders, ignore_index=True)
    annual, paired = summarize(opportunities)
    opportunities.to_parquet(OUT/'opportunities.parquet', index=False)
    order_details.to_parquet(OUT/'orders.parquet', index=False)
    annual.to_parquet(OUT/'annual.parquet', index=False)
    write_json(product, {'protocol_sha256': file_sha(protocol_path), 'paired_differences': paired,
                         'coverage': [{'comparison': str(row.comparison),
                                       'reference_seed_days': int(row.reference_seed_days),
                                       'reference_vacancy_seed_days': int(row.reference_vacancy_seed_days)}
                                      for row in opportunities.loc[
                                          opportunities.model.eq(opportunities.reference_model)
                                      ].groupby('comparison').agg(
                                          reference_seed_days=('date', 'size'),
                                          reference_vacancy_seed_days=('slots_available', lambda x: int(x.gt(0).sum()))
                                      ).reset_index().itertuples(index=False)],
                         'interpretation': 'Candidate and outcome stages share a reconstructed reference snapshot. Closed-return means are descriptive because successful-entry cohorts differ.'})
    print(product, flush=True)


if __name__ == '__main__':
    main()
