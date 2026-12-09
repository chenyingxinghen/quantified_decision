"""nav 构造与滚动估计量。

硬约束（01 §2.2 四条统一口径）：
1. 停牌收益双轨：nav 累乘填 0；估计量（波动/相关/beta）置 NaN；
2. min_periods = 窗口 80%（20→16、60→48、120→96、250→200）；
3. 滚动相关成对有效；
4. beta 分子分母同一样本。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg


def min_periods(window: int) -> int:
    return int(np.ceil(window * 0.8))


def nav_from_pctchg(df: pd.DataFrame) -> pd.Series:
    """按 code 累乘有序收益，缺失与明确标记的停牌收益均记 0。"""
    r = pd.to_numeric(df["pctChg"], errors="coerce").fillna(0.0)
    if "is_suspended" in df:
        r = r.mask(df["is_suspended"].astype(bool), 0.0)
    return (1.0 + r / 100.0).groupby(df["code"]).cumprod()


def rolling_beta(y: pd.Series, x: pd.Series, window: int = 60,
                 min_obs: int | None = None) -> pd.Series:
    """滚动 OLS beta，分子分母同一样本；有效观测不足则 NaN。"""
    mo = max(40, min_periods(window)) if min_obs is None else min_obs
    both = np.isfinite(y) & np.isfinite(x)
    x, y = x.where(both), y.where(both)
    cov = y.rolling(window, min_periods=mo).cov(x)
    var = x.rolling(window, min_periods=mo).var()
    return cov / var.replace(0, np.nan)


def rolling_corr(y: pd.Series, x: pd.Series, window: int = 60) -> pd.Series:
    """滚动相关，任一侧缺失时两侧同时排除（pandas rolling.cov 的成对有效语义）。"""
    return y.rolling(window, min_periods=min_periods(window)).corr(x)


def load_year_with_warmup(year: int | str, src_cols: list[str]) -> tuple[pd.DataFrame, int]:
    """读当年 clean 面板并拼上一年作 warmup，返回 (df, warmup 行数)。"""
    cur = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{year}.parquet", columns=src_cols)
    py = str(int(year) - 1)
    prev_path = cfg.CLEAN_DIR / f"daily_{py}.parquet"
    n_warm = 0
    if prev_path.exists():
        prev = pd.read_parquet(prev_path, columns=src_cols)
        n_warm = len(prev)
        cur = pd.concat([prev, cur], ignore_index=True)
    return cur.sort_values(["code", "date"], kind="stable").reset_index(drop=True), n_warm
