import numpy as np
import pandas as pd
import pytest

from scripts.experiments.return_path_labels import HORIZON
from scripts.experiments.return_path_realized_paths import basket_paths, paired


def test_fixed_picks_ignore_future_gaps_and_break_ties_by_code():
    days = ['2023-07-03', '2023-07-04']
    scores = pd.DataFrame({'date': np.repeat(days, 3), 'code': ['000003', '000002', '000001'] * 2,
                           'score': [0., 1., 1., 0., 1., 1.]})
    paths = scores[['date', 'code']].copy()
    for h in range(1, HORIZON + 1):
        paths[f'r_{h}'] = np.array([9., 0.02, 0.01] * 2) * h
    paths.loc[1, 'r_3'] = np.nan
    out = basket_paths(scores, paths, days, (1, 2))
    np.testing.assert_allclose(out[1], [np.arange(1, 8) * 0.01] * 2)
    assert np.isnan(out[2][0]).all()  # 不替补高收益的第三只，也不在剩余一只上重算。
    np.testing.assert_allclose(out[2][1], np.arange(1, 8) * 0.015)
    with pytest.raises(ValueError, match='键不一致'):
        basket_paths(scores, paths.iloc[::-1].reset_index(drop=True), days, (1, 2))


def test_realized_shape_removes_linear_terminal_advantage_and_pairs_same_dates():
    base = np.tile(np.arange(1, 8) * 0.01, (25, 1))
    own = 2 * base
    base[3, 0], own[2, 1] = np.nan, np.nan
    out = paired(own, base)
    assert (out['model_complete_days'], out['gbdt_complete_days'], out['paired_days']) == (24, 24, 23)
    np.testing.assert_allclose(out['delta_path_pp'], np.arange(1, 8))
    assert out['r7_ci95_pp'] == pytest.approx([7, 7])
    assert out['early_shape_delta_pp'] == pytest.approx(0, abs=1e-12)
    own[:, :6] += 0.01
    assert paired(own, base)['early_shape_delta_pp'] == pytest.approx(1.)
    thin = paired(own[:5], base[:5])
    assert thin['r7_ci95_pp'] is None and thin['early_shape_ci95_pp'] is None
