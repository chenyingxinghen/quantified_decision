"""交易日历与 purge：从 scripts/pipeline/29/33 提取，行为保持一致。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg
from config import ablation as ab

_CAL: np.ndarray | None = None


def trading_calendar() -> np.ndarray:
    """全市场交易日历（字符串 YYYY-MM-DD，升序）。进程内缓存。"""
    global _CAL
    if _CAL is None:
        d = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date"],
                            filters=[("date", "<=", cfg.SPLIT["val_end"])])
        _CAL = np.array(sorted(d["date"].astype(str)))
    return _CAL


def reset_calendar_cache() -> None:
    global _CAL
    _CAL = None


def purge_cutoff(end: str, days: int | None = None) -> str:
    """训练集结束日往前推 days 个交易日，作为 purge 后的实际截止日。"""
    days = ab.PURGE_DAYS if days is None else days
    cal = trading_calendar()
    i = int(np.searchsorted(cal, end, side="right") - 1) - days
    if i < 0:
        raise ValueError(f"{end} 前不足 {days} 个交易日")
    return str(cal[i])


def development_label_end(year: int) -> str:
    train_end, val_end = cfg.SPLIT["train_end"], cfg.SPLIT["val_end"]
    return min(f"{year + 1}-12-31", train_end if year <= int(train_end[:4]) else val_end)


def calendar_range(start: str, end: str) -> np.ndarray:
    """闭区间内的交易日。"""
    cal = trading_calendar()
    lo = int(np.searchsorted(cal, start, side="left"))
    hi = int(np.searchsorted(cal, end, side="right"))
    return cal[lo:hi]
