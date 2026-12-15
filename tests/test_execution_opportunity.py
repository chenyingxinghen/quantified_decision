import numpy as np
import pandas as pd

from core.eval.execution_opportunity import counterfactual_orders, execution_snapshots
from core.eval.trend_alignment import replay_proxy


def bars_fixture(n=12):
    days = pd.bdate_range('2024-01-01', periods=n).strftime('%Y-%m-%d').tolist()
    rows = []
    for code in ('000001', '000002', '000003'):
        for i, day in enumerate(days):
            rows.append({'date': day, 'code': code, 'open': 100., 'close': 100.,
                         'nav': 100.+i, 'is_suspended': 0, 'preclose': 100., 'limit_pct': .1})
    return days, pd.DataFrame(rows)


def test_reconstructed_snapshots_match_sealed_proxy_ledger():
    days, bars = bars_fixture()
    selections = pd.DataFrame({'date': days, 'code': '000001'})
    expected, _, _ = replay_proxy(bars, days, selections, slots=2, hold=2)
    actual = execution_snapshots(bars, days, selections, slots=2, hold=2)
    assert [row['date'] for row in actual] == expected.date.tolist()
    assert [len(row['held']) for row in actual] == expected.positions.tolist()
    np.testing.assert_allclose([row['cash'] for row in actual], expected.cash, rtol=0, atol=1e-12)


def test_pair_uses_identical_snapshot_and_does_not_replace_failed_open_order():
    days, bars = bars_fixture()
    bars.loc[(bars.code == '000002') & (bars.date == days[2]), 'open'] = 110.
    base_selection = pd.DataFrame({'date': [days[0]], 'code': ['000001']})
    snapshot = execution_snapshots(bars, days, base_selection, slots=2, hold=3)[1]
    assert snapshot['held'] == frozenset({'000001'})
    assert snapshot['slots_available'] == 1
    left = counterfactual_orders(snapshot, ['000001', '000002', '000003'], bars, days,
                                 slots=2, hold=3)
    right = counterfactual_orders(snapshot, ['000001', '000003', '000002'], bars, days,
                                  slots=2, hold=3)
    assert [(x['code'], x['submitted_rank'], x['status']) for x in left] == [(('000002'), 2, 'buy_failed')]
    assert [(x['code'], x['submitted_rank'], x['status']) for x in right] == [(('000003'), 2, 'filled')]
    assert snapshot['held'] == frozenset({'000001'}) and snapshot['slots_available'] == 1


def test_cash_cap_and_delayed_exit_are_attributed_without_filtering_candidates():
    days, bars = bars_fixture()
    bars.loc[(bars.code == '000001') & (bars.date == days[3]), 'is_suspended'] = 1
    snapshot = {'date': days[0], 'index': 0, 'cash': .1, 'equity': 1.,
                'held': frozenset(), 'positions': {}, 'slots_available': 2}
    orders = counterfactual_orders(snapshot, ['000001', '000002'], bars, days,
                                  slots=5, hold=2)
    assert len(orders) == 2
    assert orders[0]['status'] == 'filled' and orders[0]['cash_capped']
    assert orders[1]['status'] == 'cash_limited'
    assert orders[0]['exit_status'] == 'delayed'
    assert orders[0]['exit_date'] == days[4]


def test_counterfactual_matches_proxy_with_close_budget_and_next_open_sale():
    days, bars = bars_fixture()
    bars.loc[bars.code.eq('000001'), 'open'] = 105.
    bars.loc[bars.code.eq('000002'), 'open'] = 103.
    selections = pd.DataFrame({'date': [days[0], days[2]],
                               'code': ['000001', '000003']})
    daily, trades, _ = replay_proxy(bars, days, selections, slots=2, hold=2)
    snapshots = execution_snapshots(bars, days, selections, slots=2, hold=2)
    snapshot = snapshots[2]
    assert snapshot['slots_available'] == 1
    assert snapshot['positions']['000001']['due'] == 3
    orders = counterfactual_orders(snapshot, ['000003'], bars, days, slots=2, hold=2)
    expected = trades.loc[trades.code.eq('000003')].iloc[0]
    assert orders[0]['exit_date'] == expected.exit_date
    np.testing.assert_allclose(orders[0]['net_return'], expected.net_return, atol=1e-12)
    row = bars.loc[bars.code.eq('000001') & bars.date.eq(days[3])].iloc[0]
    proceeds = snapshot['positions']['000001']['shares'] * row.nav * row.open / row.close * .995
    expected_value = min(snapshot['equity'] / 2, (snapshot['cash'] + proceeds) / 1.005)
    np.testing.assert_allclose(orders[0]['invested_value'], expected_value, atol=1e-12)
    np.testing.assert_allclose([s['cash'] for s in snapshots], daily.cash, atol=1e-12)


def test_summary_retains_offset_seed_pairs_and_reports_zero_vacancy():
    from scripts.eval.diagnose_execution_opportunities import PAIRS, summarize

    metrics = ['top5_excess', 'submitted_r10_gross', 'submitted_r10_excess',
               'filled_r10_gross', 'filled_r10_excess', 'submitted_label_count', 'filled_label_count',
               'eligible_top5', 'submitted', 'open_fills', 'buy_failed', 'cash_limited',
               'cash_capped', 'invested_value', 'closed_on_time', 'closed_delayed', 'unresolved',
               'gross_return_closed', 'net_return_closed']
    rows = []
    for comparison, pair in PAIRS.items():
        for seed in (7, 27):
            for i in range(3):
                for arm in (pair['left'], pair['right']):
                    value = (2. if seed == 7 else 4.) if arm == pair['left'] else 0.
                    outcome = value if i == (0 if seed == 7 else 1) else np.nan
                    rows.append({'year': 2024, 'date': f'2024-01-0{i+1}',
                                 'comparison': comparison, 'model': f'{arm}_s{seed}',
                                 'slots_available': 0 if seed == 7 else 1,
                                 **{metric: outcome if 'return' in metric else value for metric in metrics}})
    _, paired = summarize(pd.DataFrame(rows))
    result = next(row for row in paired if row['comparison'] == 'C_r10_minus_r1'
                  and row['metric'] == 'gross_return_closed')
    assert result['mean_annual_difference'] == 3.
    assert result['valid_paired_seed_days_by_year'] == {2024: 2}
    assert result['vacancy_seed_days_by_year'] == {2024: 3}
    assert result['vacancy_valid_paired_seed_days_by_year'] == {2024: 1}
    assert result['vacancy_years'] == 0


def test_common_settlement_keeps_rejection_zero_but_excludes_unresolved():
    from scripts.eval.diagnose_order_settlement import settle_orders, summarize

    rows, opportunities = [], []
    specs = {'C_r10_minus_r1': ('r10', 'r1'), 'D_D1_minus_D0': ('D1', 'D0'),
             'D_D1_minus_D2': ('D1', 'D2')}
    for comparison, arms in specs.items():
        for seed in (7, 27):
            for day in ('2024-01-01', '2024-01-02'):
                for i, arm in enumerate(arms):
                    base = {'year': 2024, 'comparison': comparison, 'seed': seed,
                            'date': day, 'model': f'{arm}_s{seed}'}
                    opportunities.append(dict(base, submitted=1))
                    rejected = i == 1
                    unresolved = day.endswith('02') and i == 0
                    rows.append(dict(base, code='000001', status='buy_failed' if rejected else 'filled',
                                     r10_label=.1, exit_status=None if rejected or unresolved else 'on_time',
                                     gross_return=np.nan if rejected or unresolved else .12,
                                     net_return=np.nan if rejected or unresolved else .11, cash_capped=False))
    daily, paired, coverage = settle_orders(pd.DataFrame(rows), pd.DataFrame(opportunities))
    assert len(paired) == 6
    assert coverage.complete_days.eq(1).all()
    assert daily.loc[daily.date.eq('2024-01-02') & daily.model.str.startswith(('r10_', 'D1_')),
                     'closed_net'].isna().all()
    np.testing.assert_allclose(paired.submitted_fixed, 0)
    np.testing.assert_allclose(paired.entry_component, .1)
    np.testing.assert_allclose(paired.exit_component, .02)
    np.testing.assert_allclose(paired.cost_component, -.01)
    np.testing.assert_allclose(paired.closed_net, paired.submitted_fixed + paired.entry_component +
                               paired.exit_component + paired.cost_component)
    assert all(row['statistics']['years'] == 1 for row in summarize(paired))


def test_rank_ensemble_is_date_local_scale_invariant_and_future_blind():
    from scripts.eval.evaluate_seed_ensemble import rank_ensemble

    universe = pd.DataFrame({'date': ['2024-01-01']*3 + ['2024-01-02']*3})
    first = np.array([1., 2., 3., 100., 100., 200.])
    second = np.array([3., 2., 1., 1., 3., 2.])
    expected = rank_ensemble(universe, first, second)
    np.testing.assert_allclose(expected[:3], 2/3)
    np.testing.assert_allclose(expected, rank_ensemble(universe, first*10+5, second*2-1))
    changed = first.copy()
    changed[3:] = [200., 100., 0.]
    np.testing.assert_allclose(expected[:3], rank_ensemble(universe, changed, second)[:3])
