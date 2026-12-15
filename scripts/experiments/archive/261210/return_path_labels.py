"""开盘到开盘的研究标签；不包含成交规则或未来可交易性筛选。"""
from __future__ import annotations

import numpy as np
import pandas as pd

BAR_COLUMNS = ("date", "code", "open", "close", "nav", "is_suspended", "is_tradable")
HORIZON = 7


def return_columns(horizon: int = HORIZON) -> list[str]:
    return [f"r_{h}" for h in range(1, horizon + 1)]


def build_return_paths(
    bars: pd.DataFrame, calendar, *, start: str, end: str, label_end: str,
    horizon: int = HORIZON, terminal_only: bool = False,
) -> pd.DataFrame:
    """保留所有 T 日合格候选，逐期限计算 R_h（小数），不可观测值为 NaN。

    日期是 ISO 交易日，bars 需覆盖 [start, label_end]。按市场日历查找
    T+1 入场和 T+1+h 计价，不能按单股行偏移；停牌价不冒充有效开盘。
    entry_observed 和 r_* 只属于标签时点，不能传给评分层。
    terminal_only 只计算终点，不改变终点标签的价格和成熟契约。
    """
    if not start <= end <= label_end or horizon < 1:
        raise ValueError("要求 start <= end <= label_end，且 horizon >= 1")
    horizons = (horizon,) if terminal_only else range(1, horizon + 1)
    columns = [f"r_{h}" for h in horizons]
    days = pd.Index(calendar)
    if days.empty or days.hasnans or not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError("市场日历必须非空、无缺失、严格递增")
    d = bars.loc[bars["date"].between(start, label_end), list(BAR_COLUMNS)]
    if d.empty:
        return d[["date", "code"]].assign(
            entry_observed=np.empty(0, dtype=bool),
            **{c: np.empty(0, dtype=float) for c in columns},
        )

    day_idx = days.get_indexer(d["date"])
    code_idx = pd.factorize(d["code"], sort=False)[0]
    if (day_idx < 0).any() or (code_idx < 0).any():
        raise ValueError("行情包含非市场交易日或缺失证券代码")
    cutoff = days.searchsorted(label_end, side="right")
    width = len(days)
    key = code_idx.astype(np.int64, copy=False) * width + day_idx
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    if (sorted_key[1:] == sorted_key[:-1]).any():
        raise ValueError("行情 (date, code) 键重复")

    op, cl, nav = (d[col].to_numpy(dtype=np.float64, na_value=np.nan) for col in ("open", "close", "nav"))
    tradable_quote = d["is_suspended"].eq(0).fillna(False).to_numpy(dtype=bool)
    valid = (tradable_quote & np.isfinite(op) & np.isfinite(cl) & np.isfinite(nav)
             & (op > 0) & (cl > 0) & (nav > 0))
    adj_open = np.full(len(d), np.nan)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        adj_open[valid] = nav[valid] * (op[valid] / cl[valid])
    adj_open[~np.isfinite(adj_open) | (adj_open <= 0)] = np.nan
    sorted_open = adj_open[order]

    selected = (d["date"].le(end) & d["is_tradable"].eq(1)).fillna(False).to_numpy(dtype=bool)
    signal_day = day_idx[selected]
    base_key = key[selected]

    def quote(offset: int) -> np.ndarray:
        wanted = base_key + offset
        idx = np.searchsorted(sorted_key, wanted).clip(max=len(sorted_key) - 1)
        hit = (signal_day + offset < cutoff) & (sorted_key[idx] == wanted)
        return np.where(hit, sorted_open[idx], np.nan)

    entry = quote(1)
    labels = {"entry_observed": np.isfinite(entry)}
    for h, column in zip(horizons, columns, strict=True):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ret = quote(1 + h) / entry - 1.0
        ret[~np.isfinite(ret)] = np.nan
        labels[column] = ret
    return d.loc[selected, ["date", "code"]].reset_index(drop=True).assign(**labels)
