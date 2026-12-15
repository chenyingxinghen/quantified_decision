import numpy as np
import pandas as pd
import pytest

from scripts.experiments.return_path_score_returns import profile


def test_profile_separates_net_from_net_active_and_requires_identical_keys():
    days = pd.bdate_range('2022-05-02', periods=20).strftime('%Y-%m-%d')
    codes = [f'{i:06d}' for i in range(30)]
    keys = pd.MultiIndex.from_product((days, codes), names=('date', 'code')).to_frame(index=False)
    rank = np.tile(np.arange(30), len(days))
    market = np.repeat(np.linspace(-0.01, 0.02, len(days)), 30)
    scores = keys.assign(score=rank)
    returns = keys.assign(r1=market + (rank - 14.5) * 0.001)
    result, daily = profile(scores, returns)
    top = result['widths']['top5']
    # Static holdings: only the first day's establishment costs a buy leg.
    expected = (27 - 14.5) * 0.001 - 0.0008 / len(days)
    assert top['net_active']['mean_pp'] == pytest.approx(expected * 100, abs=0.00005)
    assert top['net']['mean_pp'] == pytest.approx((market.mean() + expected) * 100, abs=0.00005)
    assert daily['top5'].mean() == pytest.approx(expected)
    assert list(daily['top5'].index) == list(days)
    with pytest.raises(ValueError, match='键或顺序'):
        profile(scores, returns.iloc[::-1].reset_index(drop=True))
