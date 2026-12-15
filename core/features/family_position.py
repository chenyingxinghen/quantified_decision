from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg


FEATS = ["ts_pos_250", "ts_pos_120", "ts_pos_chg_60",
         "ts_pos_turn_250", "ts_pos_vol_250", "ts_pos_range_250"]
DEF = {
    "ts_pos_250": "nav 在过去 250 交易日的时序分位（0~1）",
    "ts_pos_120": "nav 在过去 120 交易日的时序分位（0~1）",
    "ts_pos_chg_60": "ts_pos_250 相对 60 个交易日前的变化（−1~1）",
    "ts_pos_turn_250": "当日换手率在过去 250 日中的时序分位",
    "ts_pos_vol_250": "20 日滚动波动率在过去 250 日中的时序分位",
    "ts_pos_range_250": "nav 在过去 250 日 [min,max] 区间中的位置（0=最低,1=最高）",
}
SRC = ["code", "date", "pctChg", "nav", "turnover_rate", "is_suspended"]
WARMUP_YEARS = 2
# 窗口内允许的最少有效观测：250→200、120→96（80%）。
# 用 min_periods == 窗口时，窗口内只要有零星停牌缺失，整段就全 NaN——
# 实测 2010/2011 年 ts_pos_turn_250 每天只有 2 只有值。
MIN_OBS_RATIO = 0.8


def flat(s: pd.Series) -> pd.Series:
    """groupby.rolling 返回 MultiIndex，压平回原索引。"""
    return s.reset_index(level=0, drop=True) if isinstance(s.index, pd.MultiIndex) else s


def compute(df: pd.DataFrame) -> pd.DataFrame:
    """df 按 (code,date) 升序。"""
    g = df.groupby("code", sort=False)

    m250, m120 = int(250 * MIN_OBS_RATIO), int(120 * MIN_OBS_RATIO)
    df["ts_pos_250"] = flat(g["nav"].rolling(250, min_periods=m250).rank(pct=True))
    df["ts_pos_120"] = flat(g["nav"].rolling(120, min_periods=m120).rank(pct=True))

    # 位置变化：250 日分位相对 60 交易日前（逐 code 移位）
    df["ts_pos_chg_60"] = (df["ts_pos_250"] -
                           df.groupby("code", sort=False)["ts_pos_250"].shift(60))

    df["ts_pos_turn_250"] = flat(
        g["turnover_rate"].rolling(250, min_periods=m250).rank(pct=True))

    # 20 日波动率在自身 250 日中的分位
    # 波动率用屏蔽停牌后的收益（停牌日记 0 会低估波动、记 NaN 会切断窗口）
    _susp = (df["is_suspended"].fillna(0).astype(bool) | df["pctChg"].isna()).to_numpy()
    df["_ret_est"] = np.where(_susp, np.nan, df["pctChg"].to_numpy() / 100.0)
    df["_vol20"] = g["_ret_est"].transform(
        lambda s: s.rolling(20, min_periods=16).std(ddof=0))
    df["ts_pos_vol_250"] = flat(
        df.groupby("code", sort=False)["_vol20"].rolling(250, min_periods=m250).rank(pct=True))

    # 区间位置
    mn = g["nav"].transform(lambda s: s.rolling(250, min_periods=m250).min())
    mx = g["nav"].transform(lambda s: s.rolling(250, min_periods=m250).max())
    df["ts_pos_range_250"] = (df["nav"] - mn) / (mx - mn).replace(0, np.nan)
    return df


def check_scale(sample: pd.DataFrame) -> dict:
    """nav 乘 7.3 后所有列不变（分位/区间位置只依赖序）。"""
    a = compute(sample.copy())[FEATS]
    b = sample.copy()
    b["nav"] = b["nav"] * 7.3
    b = compute(b)[FEATS]
    rel = {}
    for c in FEATS:
        da, db = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        denom = float(np.nanmax(np.abs(da))) or 1.0
        r = float(np.nanmax(np.abs(da - db))) / denom
        rel[c] = r
        if r > 1e-10:
            raise AssertionError(f"尺度不变校验失败 {c}: {r:.3e}")
    return {c: float(f"{v:.2e}") for c, v in rel.items()}


