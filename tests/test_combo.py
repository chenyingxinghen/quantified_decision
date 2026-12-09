"""组合层评估原语自检：与 holding.event_hold_metrics 数值一致 + 零假设口径等价。

运行（训练解释器）：
    python tests/test_combo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from core.eval.combo import DailyPanel
from core.eval.holding import event_hold_metrics


def _frame(days: int = 40, per_day: int = 30) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(7)
    n = days * per_day
    df = pd.DataFrame({
        "date": np.repeat(pd.date_range("2024-01-01", periods=days), per_day),
        "event_return": rng.normal(0.02, 0.1, n),
        "hold_days": rng.integers(1, 20, n).astype(float),
    })
    # 注入少量无效值，验证过滤口径
    df.loc[rng.choice(n, 20, replace=False), "event_return"] = np.nan
    return df, rng.normal(size=n)


def test_numeric_equivalence() -> None:
    df, pred = _frame()
    old = event_hold_metrics(df, pred)
    new = DailyPanel.from_frame(df, pred).net()
    for key in ("net_per_trade", "excess_vs_universe", "hit_rate", "avg_hold_days", "days"):
        assert np.isclose(old[key], new[key], atol=1e-12), (key, old[key], new[key])


def test_null_distribution() -> None:
    df, pred = _frame(days=60, per_day=40)
    dp = DailyPanel.from_frame(df, pred)
    res = dp.null(reps=500, seed=42)
    assert 0.0 <= res["p"] <= 1.0
    assert res["null_mean"] < res["real"] + 0.05  # 随机抽样不应远高于真实
    assert res["reps"] == 500


def test_regime_split() -> None:
    df, pred = _frame(days=40, per_day=30)
    df["regime"] = (df["date"].dt.dayofyear > 180).astype(int)
    dp = DailyPanel.from_frame(df, pred, regime_col="regime")
    bull, bear = dp.net(regime=1), dp.net(regime=0)
    assert bull["days"] + bear["days"] == dp.net()["days"]


if __name__ == "__main__":
    test_numeric_equivalence()
    test_null_distribution()
    test_regime_split()
    print("test_combo: 3 tests passed")
