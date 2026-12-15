"""固定共同支持集的订单结算算术分解。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.model_diagnostics import _annual_interval

ROOT = cfg.ACTIVE_DATA_DIR / 'experiments/trend_execution_alignment'
SOURCE = ROOT / 'stage_f_opportunity_v6'
OUT = ROOT / 'stage_g_settlement_v1'
KEY = ['year', 'comparison', 'seed', 'date']
LEVELS = ['submitted_fixed', 'filled_fixed', 'closed_gross', 'closed_net']


def settle_orders(orders, opportunities):
    if orders.duplicated(KEY + ['model', 'code']).any():
        raise ValueError('duplicate order')
    rows = []
    for key, group in orders.groupby(KEY + ['model'], sort=True):
        filled = group.status.eq('filled')
        closed = group.exit_status.isin(['on_time', 'delayed'])
        if (closed & ~filled).any():
            raise ValueError('unfilled order has exit')
        complete = bool(group.r10_label.notna().all() and
                        (closed[filled].all()) and
                        group.loc[filled, ['gross_return', 'net_return']].notna().all().all())
        n = len(group)
        row = dict(zip(KEY + ['model'], key))
        row.update(submitted=n, filled=int(filled.sum()),
                   missing_label=int(group.r10_label.isna().sum()),
                   unresolved=int((filled & ~closed).sum()),
                   rejected=int((~filled).sum()), cash_capped=int(group.cash_capped.sum()),
                   complete=complete)
        values = [group.r10_label.sum(), group.loc[filled, 'r10_label'].sum(),
                  group.loc[filled, 'gross_return'].sum(), group.loc[filled, 'net_return'].sum()]
        row.update({name: float(value / n) if complete else np.nan
                    for name, value in zip(LEVELS, values)})
        rows.append(row)
    daily = pd.DataFrame(rows)
    expected = opportunities.loc[opportunities.submitted.gt(0), KEY + ['model', 'submitted']]
    check = expected.merge(daily[KEY + ['model', 'submitted']], on=KEY + ['model'],
                           how='outer', suffixes=('_expected', '_actual'), validate='one_to_one')
    if not check.submitted_expected.eq(check.submitted_actual).all():
        raise ValueError('orders do not match sealed submission counts')
    pairs, coverage = [], []
    specs = {'C_r10_minus_r1': ('r10', 'r1'), 'D_D1_minus_D0': ('D1', 'D0'),
             'D_D1_minus_D2': ('D1', 'D2')}
    for comparison, (left, right) in specs.items():
        frame = daily.loc[daily.comparison.eq(comparison)]
        for seed in DIAGNOSTIC_SEEDS:
            a = frame.loc[frame.model.eq(f'{left}_s{seed}')].set_index(['year', 'date'])
            b = frame.loc[frame.model.eq(f'{right}_s{seed}')].set_index(['year', 'date'])
            if not a.index.equals(b.index) or not a.submitted.equals(b.submitted):
                raise ValueError('asymmetric submission support')
            common = a.complete & b.complete
            for year in a.index.get_level_values('year').unique():
                mask = a.index.get_level_values('year') == year
                coverage.append({'comparison': comparison, 'seed': seed, 'year': int(year),
                                 'opportunity_days': int(mask.sum()),
                                 'complete_days': int((common & mask).sum()),
                                 'excluded_days': int((~common & mask).sum()),
                                 **{f'{side}_{metric}': int(part.loc[mask, metric].sum())
                                    for side, part in [('left', a), ('right', b)]
                                    for metric in ['submitted', 'missing_label', 'unresolved', 'rejected', 'cash_capped']}})
            delta = a.loc[common, LEVELS] - b.loc[common, LEVELS]
            delta['entry_component'] = delta.filled_fixed - delta.submitted_fixed
            delta['exit_component'] = delta.closed_gross - delta.filled_fixed
            delta['cost_component'] = delta.closed_net - delta.closed_gross
            delta = delta.reset_index().assign(comparison=comparison, seed=seed)
            pairs.append(delta)
    return daily, pd.concat(pairs, ignore_index=True), pd.DataFrame(coverage)


def summarize(pairs):
    results = []
    for comparison, frame in pairs.groupby('comparison'):
        for metric in LEVELS + ['entry_component', 'exit_component', 'cost_component']:
            annual_seed = frame.groupby(['year', 'seed'])[metric].mean().unstack('seed')
            annual = annual_seed.reindex(columns=DIAGNOSTIC_SEEDS).mean(axis=1, skipna=False)
            results.append({'comparison': comparison, 'metric': metric,
                            'annual': annual.to_dict(), 'statistics': _annual_interval(annual),
                            'excluding_2021_2022': _annual_interval(annual.drop([2021, 2022], errors='ignore'))})
    return results


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    protocol = {'id': OUT.name, 'source': SOURCE.name, 'training': False, 'oos_access': False,
                'support': 'same seed/date; all submitted labels finite; all filled orders closed in both arms',
                'denominator': 'original equal positive submitted count; unfilled has zero profit, unresolved never zero',
                'interpretation': 'arithmetic attribution conditional on complete future outcomes, not account returns or causal effects',
                'sources': {str(path.relative_to(cfg.ROOT)): file_sha(path) for path in
                            [Path(__file__), SOURCE/'protocol.json', SOURCE/'summary.json',
                             SOURCE/'orders.parquet', SOURCE/'opportunities.parquet']}}
    if read_json(SOURCE/'summary.json')['protocol_sha256'] != file_sha(SOURCE/'protocol.json'):
        raise ValueError('F protocol binding mismatch')
    daily, pairs, coverage = settle_orders(pd.read_parquet(SOURCE/'orders.parquet'),
                                           pd.read_parquet(SOURCE/'opportunities.parquet'))
    OUT.mkdir()
    write_json(OUT/'protocol.json', protocol)
    daily.to_parquet(OUT/'all_order_daily.parquet', index=False)
    pairs.to_parquet(OUT/'paired_complete.parquet', index=False)
    coverage.to_parquet(OUT/'coverage.parquet', index=False)
    write_json(OUT/'summary.json', {'protocol_sha256': file_sha(OUT/'protocol.json'),
                                   'results': summarize(pairs),
                                   'files': {name: file_sha(OUT/name) for name in
                                             ['all_order_daily.parquet', 'paired_complete.parquet', 'coverage.parquet']}})
    print(OUT/'summary.json')


if __name__ == '__main__':
    main()
