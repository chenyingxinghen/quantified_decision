import json

import numpy as np
import pandas as pd
import pytest

from core.eval.four_target_returns import evaluate

# 非默认费率用于验证执行合约确实被传入回放器。
CONTRACT = {"slots": 5, "hold_market_days": 10, "buy_cost": .01, "sell_cost": .02}


def _bars(days, codes):
    return pd.DataFrame([
        {"date": day, "code": code, "open": 100., "close": 100., "nav": 100.,
         "is_suspended": 0, "is_tradable": 1, "preclose": 100., "limit_pct": .1}
        for day in days for code in codes
    ])


def test_fixed_top5_no_replacement_and_account_costs():
    days = pd.bdate_range("2024-01-02", periods=13).strftime("%Y-%m-%d").tolist()
    codes = list("EDCBAZ")
    keys = pd.DataFrame({"date": [days[0]]*6 + [days[1]],
                         "code": pd.Categorical(codes + ["A"], categories=codes)},
                        index=range(20, 27))
    scores = np.array([1., 1., 1., 1., 1., 2., 1.])
    bars = _bars(days, codes)
    terminal = bars["date"].eq(days[11])
    bars.loc[terminal, "nav"] = bars.loc[terminal, "code"].map(
        {"Z": 95., "A": 105., "B": 105., "C": 105., "D": 140., "E": 150.}
    )
    day1 = bars["date"].eq(days[1])
    bars.loc[day1 & bars["code"].ne("A"), "is_tradable"] = 0
    bars.loc[bars["date"].eq(days[12]) & bars["code"].eq("A"), "nav"] = 120.
    bars = bars.loc[~(day1 & bars["code"].eq("D"))]

    metrics, daily, trades = evaluate(bars, days, keys, scores, CONTRACT)

    # Z 首选；同分按代码取 A-D，D 缺 T+1 价，E 不得递补（但计入池均值）。
    assert trades["code"].tolist() == ["Z", "A", "B", "C"]
    assert trades["entry_date"].eq(days[1]).all() and trades["exit_date"].eq(days[11]).all()
    assert metrics["closed_trades"] == 4 and metrics["unliquidated"] == 0
    assert metrics["buy_failed"] == 1 and metrics["duplicate_ignored"] == 1
    assert daily["date"].tolist() == days
    first = daily.iloc[0]
    assert (first.top5_selected, first.top5_observed, first.pool_n, first.pool_observed) == (5, 4, 6, 5)
    assert first.pool_r10 == pytest.approx(.12)
    assert first.top5_r10 == pytest.approx(.025)
    assert first.label_coverage == pytest.approx(.8)
    assert metrics["label_coverage"] == pytest.approx(5/6)
    # 第二日只有 A：已持仓不再买，但技术 R10 仍纳入等权日均。
    assert daily["top5_r10"].iat[1] == pytest.approx(.2)
    assert metrics["top5_r10"] == pytest.approx((.025 + .2)/2)
    assert metrics["top5_excess"] == pytest.approx(-.095/2)
    assert daily["top5_r10"].iloc[2:].isna().all()

    ending_equity = 1 - 4*.2*1.01 + .2*(.95 + 3*1.05)*.98
    assert trades.set_index("code").loc["A", "net_return"] == pytest.approx(1.05*.98/1.01 - 1)
    assert daily["net_return"].iat[1] == pytest.approx(-.008)
    assert daily["equity"].iat[-1] == pytest.approx(ending_equity)
    assert metrics["net_return"] == pytest.approx(ending_equity - 1)
    assert metrics["max_drawdown"] == pytest.approx(.008)
    assert metrics["occupancy"] == pytest.approx(4*10/(5*len(days)))

    # 截到买入日，保留标记持仓，不读窗口外终点价、不强平。
    short, _, short_trades = evaluate(bars, days[:2], keys, scores, CONTRACT)
    assert short_trades.empty and short["unliquidated"] == 4
    assert short["net_return"] == pytest.approx(-.008)
    assert short["top5_r10"] is None


def test_nonfinite_scores_rejected_and_no_fills_are_json_safe():
    days = ["2024-01-02", "2024-01-03"]
    bars = _bars(days, ["A"])
    bars["open"] = pd.array([100., pd.NA], dtype="Float64")
    keys = bars.loc[bars["date"].eq(days[0]), ["date", "code"]]
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite"):
            evaluate(bars, days, keys, np.array([bad]), CONTRACT)

    metrics, daily, trades = evaluate(bars, days, keys, np.array([1.]), CONTRACT)
    assert trades.empty
    assert metrics["closed_trades"] == metrics["unliquidated"] == 0
    assert metrics["net_return"] == metrics["max_drawdown"] == metrics["occupancy"] == 0.
    assert metrics["buy_failed"] == 1 and metrics["label_coverage"] == 0.
    assert metrics["top5_r10"] is None and metrics["top5_excess"] is None
    assert daily["equity"].eq(1.).all() and daily["net_return"].eq(0.).all()
    assert daily["top5_excess"].isna().all()
    assert json.loads(json.dumps(metrics, allow_nan=False)) == metrics
