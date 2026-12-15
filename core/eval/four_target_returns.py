"""冻结分数的 R10 Top5 技术评价与有限资金回放。"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from core.eval.trend_alignment import replay_proxy
from core.labels.return_path import BAR_COLUMNS, build_return_paths

_KEY = ["date", "code"]
_QUOTE_COLUMNS = [*BAR_COLUMNS, "preclose", "limit_pct"]
_TRADE_COLUMNS = ["code", "entry_date", "exit_date", "hold", "net_return", "cost_cash"]
_REJECTIONS = ("buy_failed", "sell_failed_days", "duplicate_ignored", "cash_limited")


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def evaluate(
    bars: pd.DataFrame, days: list[str], keys: pd.DataFrame | Iterable[tuple[str, str]],
    scores: np.ndarray, contract: dict,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """按 keys 行序接收全池分数，使用 stage_ab_v1 execution 回放。

    R10 为 T+1 到 T+11 的开盘毛收益。技术日均值只用可观测标签，
    不重选；跨日按有值日等权。覆盖率为可观测 Top5 数 / 入选数，
    包括未成熟日的入选。daily 保留所有市场日；metrics 可严格 JSON 序列化。
    """
    axis = pd.Index(days)
    if (axis.empty or not all(isinstance(day, str) for day in axis)
            or not axis.is_unique or not axis.is_monotonic_increasing):
        raise ValueError("days must be a non-empty, strictly increasing market calendar")
    if not isinstance(keys, pd.DataFrame):
        keys = pd.DataFrame.from_records(keys, columns=_KEY)
    candidates = keys.loc[:, _KEY]
    if candidates.isna().any().any() or candidates.duplicated().any():
        raise ValueError("candidate (date, code) keys must be non-null and unique")
    if not candidates["date"].isin(axis).all():
        raise ValueError("candidate dates must be on the market calendar")
    if (not isinstance(scores, np.ndarray) or scores.shape != (len(candidates),)
            or scores.dtype.kind not in "iuf" or not np.isfinite(scores).all()):
        raise ValueError("scores must be a one-dimensional finite numeric ndarray aligned to keys")

    ranked = candidates.assign(score=scores).sort_values(
        ["date", "score", "code"], ascending=[True, False, True], ignore_index=True,
        key=lambda col: col.astype(object) if isinstance(col.dtype, pd.CategoricalDtype) else col,
    )[_KEY]
    ranked["top5"] = ranked.groupby("date", sort=False, observed=True).cumcount().lt(5)
    selections = ranked.loc[ranked["top5"], _KEY]

    quotes = bars.loc[bars["date"].between(axis[0], axis[-1]), _QUOTE_COLUMNS]
    # replay_proxy 识别 np.nan；把可空数值列中的 pd.NA/None 转成 np.nan。
    for col in ("open", "close", "nav", "is_suspended", "preclose", "limit_pct"):
        dtype = quotes[col].dtype
        if not isinstance(dtype, np.dtype) or dtype.kind == "O":
            quotes[col] = pd.to_numeric(quotes[col]).to_numpy(dtype=float, na_value=np.nan)

    if ranked.empty:
        labeled = ranked.assign(r_10=np.nan)
    else:
        paths = build_return_paths(
            quotes, axis, start=ranked["date"].iat[0], end=ranked["date"].iat[-1],
            label_end=axis[-1], horizon=10, terminal_only=True,
        )
        labeled = ranked.merge(paths[_KEY + ["r_10"]], on=_KEY, how="left", validate="one_to_one")
    technical = labeled.assign(top5_r10=labeled["r_10"].where(labeled["top5"])).groupby(
        "date", sort=False,
    ).agg(
        pool_n=("r_10", "size"), pool_observed=("r_10", "count"), pool_r10=("r_10", "mean"),
        top5_selected=("top5", "sum"), top5_observed=("top5_r10", "count"),
        top5_r10=("top5_r10", "mean"),
    )

    account, trades, stats = replay_proxy(
        quotes, axis, selections, slots=contract["slots"], hold=contract["hold_market_days"],
        buy_cost=contract["buy_cost"], sell_cost=contract["sell_cost"],
    )
    daily = account.join(technical, on="date", validate="one_to_one")
    counts = ["pool_n", "pool_observed", "top5_selected", "top5_observed"]
    daily[counts] = daily[counts].fillna(0).astype(int)
    daily["top5_excess"] = daily["top5_r10"] - daily["pool_r10"]
    daily["label_coverage"] = daily["top5_observed"] / daily["top5_selected"].where(daily["top5_selected"] > 0)
    if trades.empty:
        trades = trades.reindex(columns=_TRADE_COLUMNS)

    equity = np.r_[1.0, daily["equity"].to_numpy(dtype=float)]
    drawdown = 1.0 - equity / np.maximum.accumulate(equity)
    n_selected = int(daily["top5_selected"].sum())
    metrics = {
        "net_return": _finite_or_none(equity[-1] - 1.0),
        "max_drawdown": _finite_or_none(drawdown.max()),
        "top5_r10": _finite_or_none(daily["top5_r10"].mean()),
        "top5_excess": _finite_or_none(daily["top5_excess"].mean()),
        "closed_trades": len(trades),
        "unliquidated": stats["unliquidated"],
        "occupancy": _finite_or_none(stats["mean_occupancy"]),
        "label_coverage": int(daily["top5_observed"].sum()) / n_selected if n_selected else None,
        **{name: stats[name] for name in _REJECTIONS},
    }
    return metrics, daily, trades
