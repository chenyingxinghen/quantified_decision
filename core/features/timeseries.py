"""stage head 的个股时序特征（01 §4.3 stage 行）。

全部为**尺度不变**构造：只用 nav 的比值 / 滚动统计，以及由 nav 复原的复权高低点
（`adj_high = nav * high/close`），因此 nav 乘任意常数后特征不变（02 §2.1-6）。

已存在于 `data/features/features_*.parquet` 的列（slope20 / r2_20 / dist_high20 /
dist_high60 / up_ratio_20 / ts_pos_250 / ts_pos_120 / trend_age / age_since_local_low）
**不在此重复计算**，由 `core.data.panels.load_stage_panel` 在读取时 join。

停牌口径：nav 已在 clean 层按 pctChg 累乘（停牌填 0 收益），滚动估计量用
`min_periods = 窗口 80%`，不足置 NaN（01 §4.2-4）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .rolling import min_periods

STAGE_TS_FEATURES = [
    "ma5_over_ma10", "ma10_over_ma20", "ma5_over_ma20",
    "ma_pressure", "boll_width", "boll_width_chg20",
    "rsi14", "kdj_k", "kdj_d", "kdj_j",
]

RSI_WIN = 14
KDJ_WIN = 9
KDJ_ALPHA = 1.0 / 3.0


def _groll(s: pd.Series, codes: pd.Series, window: int, fn: str = "mean") -> pd.Series:
    """按 code 分组的滚动统计（mean/std/max/min），保持原索引顺序。"""
    r = getattr(s.groupby(codes, sort=False).rolling(window, min_periods=min_periods(window)), fn)()
    return r.reset_index(level=0, drop=True).sort_index()


def _gshift(s: pd.Series, codes: pd.Series, k: int) -> pd.Series:
    return s.groupby(codes, sort=False).shift(k)


def _gewm(s: pd.Series, codes: pd.Series, alpha: float) -> pd.Series:
    r = s.groupby(codes, sort=False).ewm(alpha=alpha, adjust=False).mean()
    return r.reset_index(level=0, drop=True).sort_index()


def stage_ts_features(df: pd.DataFrame) -> pd.DataFrame:
    """输入含 date/code/nav/high/low/close/is_suspended；输出 date/code + STAGE_TS_FEATURES。

    内部按 (code, date) 排序后计算，输出顺序与该排序一致（尺度不变校验依赖此确定性）。
    """
    d = df[["date", "code", "nav", "high", "low", "close", "is_suspended"]].copy()
    d["date"] = d["date"].astype(str)
    d = d.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    codes = d["code"]
    active = ~d["is_suspended"].astype(bool)

    nav = pd.to_numeric(d["nav"], errors="coerce")
    close = pd.to_numeric(d["close"], errors="coerce").replace(0, np.nan)
    # 复权高低点：nav 缩放 c 倍时同比例缩放，KDJ 的比值形式不变
    adj_high = (nav * pd.to_numeric(d["high"], errors="coerce") / close).where(active)
    adj_low = (nav * pd.to_numeric(d["low"], errors="coerce") / close).where(active)

    ma5 = _groll(nav, codes, 5)
    ma10 = _groll(nav, codes, 10)
    ma20 = _groll(nav, codes, 20)

    out = d[["date", "code"]].copy()
    out["ma5_over_ma10"] = ma5 / ma10 - 1.0
    out["ma10_over_ma20"] = ma10 / ma20 - 1.0
    out["ma5_over_ma20"] = ma5 / ma20 - 1.0
    out["ma_pressure"] = (nav / ma20 - 1.0).clip(upper=0.0)   # MA 反压：只在均线下方计
    observed_nav = nav.where(active)
    std20 = _groll(observed_nav, codes, 20, "std")
    # Rolling variance can retain a numerical residual on a constant window.
    flat20 = _groll(observed_nav, codes, 20, "max") == _groll(observed_nav, codes, 20, "min")
    std20 = std20.mask(flat20, 0.0)
    out["boll_width"] = (4.0 * std20 / ma20).where(active)
    prev_bw = _gshift(out["boll_width"], codes, 20)
    out["boll_width_chg20"] = (out["boll_width"] / prev_bw - 1.0).where(prev_bw > 0)

    delta = nav.groupby(codes, sort=False).diff().where(active)
    gain = _groll(delta.clip(lower=0.0), codes, RSI_WIN)
    loss = _groll((-delta).clip(lower=0.0), codes, RSI_WIN)
    # RSI is neutral when observed prices are flat.
    flat14 = (_groll(delta, codes, RSI_WIN, "max") == 0) & (_groll(delta, codes, RSI_WIN, "min") == 0)
    gain = gain.mask(flat14, 0.0)
    loss = loss.mask(flat14, 0.0)
    rs = gain / loss.replace(0, np.nan)
    out["rsi14"] = np.where(loss > 0, 100.0 - 100.0 / (1.0 + rs), 100.0)
    out.loc[flat14, "rsi14"] = 50.0
    out.loc[gain.isna() | loss.isna() | ~active, "rsi14"] = np.nan

    hh = _groll(adj_high, codes, KDJ_WIN, "max")
    ll = _groll(adj_low, codes, KDJ_WIN, "min")
    span = (hh - ll).replace(0, np.nan)
    rsv = ((nav - ll) / span * 100.0).clip(0.0, 100.0).where(active)
    valid_rsv = rsv.notna()
    out["kdj_k"] = _gewm(rsv, codes, KDJ_ALPHA).where(valid_rsv)
    out["kdj_d"] = _gewm(out["kdj_k"], codes, KDJ_ALPHA).where(valid_rsv)
    out["kdj_j"] = 3.0 * out["kdj_k"] - 2.0 * out["kdj_d"]
    return out
