import numpy as np
import pandas as pd

from scripts.experiments.align_supervision import load_year


def test_paired_year_labels_obey_market_axis_and_year_cap(monkeypatch):
    days = pd.bdate_range('2023-12-01', '2024-02-29').strftime('%Y-%m-%d')
    bars = pd.DataFrame({'date': days, 'code': '000001', 'open': 100., 'close': 100.,
                         'nav': 100.+np.arange(len(days)), 'is_suspended': 0, 'is_tradable': 1})
    bars = bars.loc[bars.date.str.startswith('2023')].copy()
    features = bars[['date', 'code']].assign(factor=1.)

    def read(path, columns):
        frame = features if 'features_' in str(path) else bars
        return frame[columns].copy()

    monkeypatch.setattr(pd, 'read_parquet', read)
    f = load_year(2023, pd.Index(days), ['factor'])
    assert np.isnan(f.iloc[-1].r_10)
    assert f.date.max() < '2024-01-01'
    assert f.date.is_monotonic_increasing
    assert not f.duplicated(['date', 'code']).any()


def test_longest_endpoint_strictly_before_test_first():
    cal = pd.Index(pd.bdate_range('2023-11-01', '2024-01-31').strftime('%Y-%m-%d'))
    first = cal.searchsorted('2024-01-01')
    last_signal = first-17
    assert cal[last_signal+16] < cal[first]
    assert cal[last_signal+17] == cal[first]


def test_daily_level_error_is_invisible_to_stock_order():
    from scripts.eval.audit_r10_foundation import error_sums

    date = pd.Series(['a', 'a', 'b', 'b', 'b'])
    truth = np.array([1., 0., 0., 1., np.nan])
    score = np.array([.9, .1, .1, .9, 2.])
    total, level = error_sums(date, score, truth)
    shifted, new_level = error_sums(date, score + np.array([3., 3., -2., -2., -2.]), truth)
    np.testing.assert_allclose(total - level, shifted - new_level)
    np.testing.assert_allclose([total, level, new_level], [.04, 0., 26.], atol=1e-12)
