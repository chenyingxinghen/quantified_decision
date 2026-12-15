import numpy as np
import pandas as pd

from core.eval.trend_alignment import selection_daily, replay_proxy
from core.labels.return_path import build_return_paths


def bars_fixture(n=40):
    days = pd.bdate_range('2024-01-01', periods=n).strftime('%Y-%m-%d')
    bars = pd.DataFrame({'date': days, 'code': '000001', 'open': 100., 'close': 100.,
                         'nav': 100.+np.arange(n), 'is_suspended': 0, 'is_tradable': 1,
                         'preclose': 100., 'limit_pct': .1})
    return days, bars


def test_market_axis_maturity_and_adjustment():
    days, bars = bars_fixture()
    bars = bars.drop(index=4)
    result = build_return_paths(bars, days, start=days[0], end=days[-1], label_end=days[-1], horizon=15)
    first = result.iloc[0]
    assert np.isclose(first.r_10, 111/101-1)
    assert np.isclose(first.r_5, 106/101-1)
    assert np.isclose(first.r_15, 116/101-1)
    assert np.isnan(result.loc[result.date.eq(days[-10]), 'r_10'].iloc[0])
    # Missing market day cannot shift the endpoint to the next observed stock row.
    assert np.isnan(result.loc[result.date.eq(days[3]), 'r_5'].iloc[0])


def test_missing_selection_not_replaced_or_zero():
    keys = pd.DataFrame({'date': ['2024-01-01']*6, 'code': [f'{i:06}' for i in range(6)]})
    label = keys.copy()
    for h in range(1, 16):
        label[f'r_{h}'] = [np.nan, .1, .1, .1, .1, 9.]
    label['mae_close'] = -.02
    trend = keys.assign(trend20=.1)
    daily, selected = selection_daily(keys, {'mlp_s7': np.arange(6, 0, -1.)}, label, 2024, trend)
    row = daily.loc[daily.horizon.eq(10)].iloc[0]
    assert np.isclose(row.top5_gross, .1)
    assert row.top5_selected == 5 and row.top5_observed == 4
    assert '000005' not in selected.code.tolist()


def test_repeated_signal_exit_delay_and_costs():
    days, bars = bars_fixture(20)
    bars.loc[11, 'is_suspended'] = 1
    selections = bars[['date', 'code']].copy()
    eq, trades, stats = replay_proxy(bars, days, selections, slots=1)
    first = trades.iloc[0]
    assert first.entry_date == days[1]
    assert first.exit_date == days[12]
    assert first.hold == 11
    assert np.isclose(first.net_return, (112/101)*.995/1.005-1)
    assert stats['sell_failed_days'] == 1
    assert stats['duplicate_ignored'] > 0
    assert eq.positions.max() == 1


def test_open_limit_cancels_not_full_day_feasibility():
    days, bars = bars_fixture(20)
    bars.loc[1, 'open'] = 110.
    selections = bars.iloc[:1][['date', 'code']]
    eq, trades, stats = replay_proxy(bars, days, selections)
    assert stats['buy_failed'] == 1
    assert eq.positions.max() == 0
    assert trades.empty


def test_no_year_end_liquidation_or_future_quote():
    days, bars = bars_fixture(6)
    selection = bars.iloc[:1][['date', 'code']]
    eq, trades, stats = replay_proxy(bars, days, selection)
    assert trades.empty
    assert stats['unliquidated'] == 1
    assert eq.iloc[-1].positions == 1
