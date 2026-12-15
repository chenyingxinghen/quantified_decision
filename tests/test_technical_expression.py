import numpy as np
import pandas as pd
import pytest
from scipy.stats import skew

from core.data.technical_expression import ACTIVITY, CHANNELS, GAP, LOOKBACK, ExpressionPanel, history_bank, local_skew20


def bars_for(dates, **values):
    return pd.DataFrame({'date': dates, 'code': '000001', 'open': 100., 'high': 101., 'low': 99.,
                         'close': 100., 'nav': 100., 'pctChg': 1., 'volume': 100., 'amount': 10000.,
                         'turnover_rate': 1., 'is_limit_up': 0., 'is_suspended': 0.} | values)


def panel_for(bars, keys, dates):
    bank, ids, counts = history_bank(bars, keys, dates)
    return ExpressionPanel(keys, bank, ids, pd.Index(dates).get_indexer(keys.date), counts)


def test_stock_history_has_no_cross_stock_or_future_prices():
    dates = pd.bdate_range('2024-01-01', periods=4).strftime('%Y-%m-%d')
    a = bars_for(dates, high=[102., 103., 999., 999.])
    b = bars_for(dates, code='000002', high=[102., 103., 111., 111.])
    bars = pd.concat([a, b], ignore_index=True)
    keys = bars.loc[bars.date.eq(dates[1]), ['date', 'code']]
    p = panel_for(bars, keys, dates)
    path = p.paths(np.array([0, 1]))
    assert (path[:, :-2] == 0).all()
    np.testing.assert_allclose(path[:, -2:, CHANNELS.index('high_vs_close')],
                               np.tile(np.log([1.02, 1.03]) / .05, (2, 1)), rtol=2e-7)
    assert np.all(path[:, -1, -1] == 1)
    assert np.all(p.history_counts == 2)
    np.testing.assert_array_equal(path[0], path[1])


def test_price_activity_and_return_masks_distinguish_missing_and_zero():
    dates = pd.bdate_range('2024-01-01', periods=3).strftime('%Y-%m-%d')
    bars = bars_for(dates, pctChg=[1., np.nan, 0.], high=[101., np.nan, 100.],
                    volume=[100., 40., 0.], amount=[10000., np.nan, 0.], turnover_rate=[2., 0., 1.])
    p = panel_for(bars, bars.iloc[-1:][['date', 'code']], dates)
    x = p.paths(np.array([0]))[0, -3:]
    for j, (field, unit) in enumerate(ACTIVITY, 4):
        expected = bars[field].to_numpy()
        known = np.isfinite(expected)
        np.testing.assert_allclose(np.expm1(x[known, j]) * unit, expected[known], rtol=1e-6)
        assert (x[~known, j] == -1).all()
    assert np.all(x[:, CHANNELS.index('return_known')] == [1, 0, 1])
    assert np.all(x[:, CHANNELS.index('high_known')] == [1, 0, 1])
    assert np.isfinite(x).all()


def test_sparse_history_keeps_310_rows_and_masks_gap_before_window():
    dates = pd.bdate_range('2020-01-01', periods=800).strftime('%Y-%m-%d')
    bars = bars_for(dates[::2])
    p = panel_for(bars, bars.iloc[-1:][['date', 'code']], dates)
    path = p.paths(np.array([0]))[0]
    assert p.history_counts[0] == LOOKBACK
    assert path[0, GAP] == 0
    assert np.isclose(np.expm1(path[:, GAP]).sum() + LOOKBACK - 1, 618)
    assert (path[:, -1] == 1).all()


def test_local_skew_ignores_extreme_prefix_and_suspended_rows():
    dates = pd.bdate_range('2024-01-01', periods=22).strftime('%Y-%m-%d')
    r = np.r_[3e7, -1e3, np.linspace(-2., 2., 19), 9.]
    bars = bars_for(dates, pctChg=r, is_suspended=np.r_[np.zeros(3), 1, np.zeros(18)])
    expected = skew(r[2:][bars.is_suspended.to_numpy()[2:] == 0], bias=False)
    assert local_skew20(bars)[-1] == pytest.approx(expected)
    assert local_skew20(bars.iloc[-20:])[-1] == pytest.approx(expected)
    bars['pctChg'] = 1.
    assert local_skew20(bars)[-1] == 0
    bars.loc[bars.index[-5:], 'is_suspended'] = 1
    assert np.isnan(local_skew20(bars)[-1])
