import numpy as np
import pandas as pd
import pytest

from core.eval.fixed_holding import fixed_holding_daily


def test_fixed_holding_costs_missing_and_width():
    scores = pd.DataFrame({"date": ["2020-01-01"] * 4, "code": ["000001", "000002", "000003", "000004"],
                           "score": [4., 3., 2., 1.]})
    returns = pd.DataFrame({"date": ["2020-01-01"] * 4, "code": ["000001", "000002", "000003", "000004"],
                            "r1": [.02, .04, np.nan, -.01]})
    daily, report = fixed_holding_daily(scores, returns, top_k=2, widths=(2, 4))
    assert daily.loc[0, "top2_gross"] == pytest.approx(.03)
    assert daily.loc[0, "top2_net"] == pytest.approx(.02)
    assert daily.loc[0, "top2_coverage"] == 1.
    assert report["mean_pool_gross"] == pytest.approx(.0166666666667)
    assert report["buy_cost"] == report["sell_cost"] == .005


def test_missing_selected_return_keeps_cash_weight_without_replacement():
    scores = pd.DataFrame({"date": ["2020-01-01"] * 3, "code": ["000001", "000002", "000003"],
                           "score": [3., 2., 1.]})
    returns = pd.DataFrame({"date": ["2020-01-01"] * 3, "code": ["000001", "000002", "000003"],
                            "r1": [.02, np.nan, .50]})
    daily, _ = fixed_holding_daily(scores, returns, top_k=2, widths=(2,))
    assert daily.loc[0, "top2_gross"] == pytest.approx(.01)
    assert daily.loc[0, "top2_net"] == pytest.approx(.005)
    assert daily.loc[0, "top2_coverage"] == .5


def test_short_pool_leaves_empty_slots_and_ties_use_code():
    scores = pd.DataFrame({'date': ['2020-01-01'] * 3, 'code': ['000002', '000001', '000003'],
                           'score': [1., 1., 0.]})
    returns = scores[['date', 'code']].assign(r1=[.2, .1, np.inf])
    day, _ = fixed_holding_daily(scores, returns, top_k=1, widths=(1, 5))
    assert day.loc[0, 'top1_gross'] == pytest.approx(.1)
    assert day.loc[0, 'top5_gross'] == pytest.approx(.06)
    assert day.loc[0, 'top5_coverage'] == pytest.approx(.4)
    assert day.loc[0, 'pool_n'] == 3 and day.loc[0, 'observable_n'] == 2


def test_fixed_holding_rejects_duplicate_keys():
    scores = pd.DataFrame({"date": ["2020-01-01"] * 2, "code": ["000001"] * 2, "score": [1., 2.]})
    returns = pd.DataFrame({"date": ["2020-01-01"], "code": ["000001"], "r1": [.01]})
    with pytest.raises(ValueError, match="duplicate"):
        fixed_holding_daily(scores, returns)
