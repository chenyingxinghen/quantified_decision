from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg


FEATS = ["trend_age", "age_since_local_low"]
DEF = {
    "trend_age": "连续同向天数带符号（收盘涨+ / 跌-），变向重置 ±1，|·|≤20（run-length，纯因果）",
    "age_since_local_low": "距过去 60 日窗口内 nav 最低交易日的天数（每日重算，因果近似，非事后确认点）",
}
SRC = ["code", "date", "pctChg", "nav"]
WINDOW = 60


def compute(df: pd.DataFrame) -> pd.DataFrame:
    """df 按 (code,date) 升序，返回含两列的 df。"""
    g = df.groupby("code", sort=False)

    # --- trend_age：连续同向 run-length ---
    up = (df["pctChg"] > 0).astype(np.int8)
    dn = (df["pctChg"] < 0).astype(np.int8)
    # 每次符号改变（含由0/持平转同向）视作新 run 起点
    sign = np.sign(df["pctChg"].to_numpy())
    prev_sign = pd.Series(sign, index=df.index).groupby(df["code"], sort=False).shift(1).fillna(0)
    # 与前一日符号不同 → 新 run 起点
    new_run = pd.Series(sign != prev_sign.to_numpy(), index=df.index)
    grp = (df["code"] != df["code"].shift(1)).cumsum()
    run_id = new_run.groupby(grp).cumsum()
    # 在每个 code × run 内累计同号天数；用 sign 的正负给符号
    run_len = pd.Series(1, index=df.index).groupby(
        [df["code"], run_id], sort=False).cumsum().clip(upper=20)
    df["trend_age"] = (run_len * np.where(sign != 0, sign, 0)).astype(np.float64)
    df.loc[sign == 0, "trend_age"] = 0.0

    # --- age_since_local_low：距滚动 60 日最低点天数 ---
    # 逐 code 计算：argmin 位置相对当前行的距离。用 rolling.apply(raw=True) 得
    # 当前窗口内最低值的相对位置，再换算天数 = 59 - argmin。
    def argmin_age(arr: np.ndarray) -> float:
        v = arr[-1]
        if np.isnan(v):
            return np.nan
        a = arr[~np.isnan(arr)]
        if len(a) == 0:
            return np.nan
        # 最低值可能并列，取最靠后的（最新低点，更保守）
        k = len(a) - 1 - int(np.argmin(a[::-1]))
        return float(len(a) - 1 - k)

    age = g["nav"].rolling(WINDOW, min_periods=WINDOW).apply(argmin_age, raw=True) \
        .reset_index(level=0, drop=True)
    df["age_since_local_low"] = age.to_numpy(dtype=float)
    return df


def check_scale_invariance(sample: pd.DataFrame) -> dict:
    """nav 乘常数后两列不变（均为计数/相对位置，与 nav 尺度无关）。"""
    a = compute(sample.copy())[FEATS]
    b = sample.copy()
    b["nav"] = b["nav"] * 7.3
    b = compute(b)[FEATS]
    rel = {}
    for c in FEATS:
        da, db = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        denom = float(np.nanmax(np.abs(da))) or 1.0
        diff = float(np.nanmax(np.abs(da - db)))
        rel[c] = diff / denom
        if rel[c] > 1e-9:
            raise AssertionError(f"尺度不变校验失败 {c}: {rel[c]:.3e}")
    return {c: float(f"{v:.2e}") for c, v in rel.items()}


