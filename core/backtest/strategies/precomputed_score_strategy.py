"""把外部预计算分数接进原项目回测引擎的适配策略。

用途：跨项目对齐时，只替换信号源（例如研究侧 rank_gbdt_causal 的每日分数），
撮合、成本、ATR 止损/止盈、时间止损全部沿用原项目 BacktestEngine 与 config。
不训练、不改原策略、不写因子缓存。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import talib

from config import strategy_config as sc
from core.backtest.strategy import BaseStrategy, StrategySignal


class PrecomputedScoreStrategy(BaseStrategy):
    """按 date/code/score 的预计算表生成 TopN 买入信号。"""

    def __init__(self, scores: pd.DataFrame, *, max_positions: int = 5,
                 risk_min_price: Optional[float] = sc.ML_FACTOR_RISK_MIN_PRICE,
                 risk_exclude_st: bool = sc.ML_FACTOR_RISK_EXCLUDE_ST,
                 name: str = "预计算分数策略"):
        super().__init__(name=name)
        if not {"date", "code", "score"}.issubset(scores.columns):
            raise ValueError("scores 必须包含 date/code/score")
        self.max_positions = int(max_positions)
        self.risk_min_price = risk_min_price
        self.risk_exclude_st = bool(risk_exclude_st)
        d = scores[["date", "code", "score"]].copy()
        d["date"] = d["date"].astype(str)
        d["code"] = d["code"].astype(str)
        d["score"] = d["score"].astype(float)
        d = d.sort_values(["date", "score"], ascending=[True, False], kind="mergesort")
        self._by_date = {dt: g[["code", "score"]].to_numpy(object)
                         for dt, g in d.groupby("date", sort=False)}

    @staticmethod
    def _passes_basic_risk_filter(bar: Optional[Dict[str, Any]],
                                  min_price: Optional[float],
                                  exclude_st: bool) -> bool:
        if bar is None:
            return False
        if exclude_st and int(bar.get("is_st", 0)) == 1:
            return False
        if min_price is not None:
            price = float(bar.get("raw_close", bar.get("close", np.nan)))
            if not np.isfinite(price) or price < min_price:
                return False
        return True

    @staticmethod
    def _calculate_atr(data: pd.DataFrame, period: int = 14) -> float:
        if len(data) < period + 1:
            return 0.0
        try:
            atr = talib.ATR(data["high"].values.astype(np.float64),
                            data["low"].values.astype(np.float64),
                            data["close"].values.astype(np.float64),
                            timeperiod=period)
            val = atr[-1]
            return float(val) if np.isfinite(val) else 0.0
        except Exception:
            return 0.0

    def generate_signals(self, current_date: str, market_data: Any,
                         portfolio_state: Dict[str, Any],
                         criteria: Optional[Dict] = None,
                         min_confidence: Optional[float] = None) -> List[StrategySignal]:
        rows = self._by_date.get(str(current_date))
        if rows is None:
            return []
        positions = portfolio_state.get("positions", {})
        slots = portfolio_state.get("available_slots",
                                    self.max_positions - len(positions))
        if slots <= 0:
            return []

        signals: List[StrategySignal] = []
        for code, score in rows:
            code = str(code)
            if code in positions:
                continue
            bar = market_data.get_bar(code)
            if not self._passes_basic_risk_filter(
                    bar, self.risk_min_price, self.risk_exclude_st):
                continue
            close = float(bar["close"])
            atr = self._calculate_atr(market_data[code])
            signals.append(StrategySignal(
                stock_code=code, signal_type="buy", timestamp=str(current_date),
                price=close, confidence=float(score),
                stop_loss=close - sc.ATR_STOP_MULTIPLIER * atr,
                take_profit=close + sc.ATR_TARGET_MULTIPLIER * atr,
                metadata={"strategy": "precomputed_score", "prediction": float(score),
                          "source": "rank_gbdt_causal"},
            ))
            if len(signals) >= slots:
                break
        return signals
