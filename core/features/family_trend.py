from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg


FAMILY_SPECS = {
    "A": {
        "name": "动量/趋势",
        "mechanism": "信息扩散滞后 → 方向延续；不预测拐点、不预测趋势剩余寿命",
        "source_cols": ["code", "date", "nav", "pctChg", "is_tradable"],
        "features": ["ret_5", "ret_10", "ret_20", "ret_60", "skip1_mom20",
                     "slope20", "r2_20", "dist_high20", "dist_high60"],
        "definitions": {
            "ret_5": "nav_t/nav_{t-5}-1（5 交易日动量）",
            "ret_10": "nav_t/nav_{t-10}-1",
            "ret_20": "nav_t/nav_{t-20}-1",
            "ret_60": "nav_t/nav_{t-60}-1",
            "skip1_mom20": "nav_{t-1}/nav_{t-21}-1（跳过最近 1 日，规避短期反转）",
            "slope20": "20 日 nav 对时间(0..19)的 OLS 斜率 ÷ 窗口 nav 均值（归一化，尺度不变）",
            "r2_20": "上述线性回归的 R²（趋势平滑度/强度）",
            "dist_high20": "nav_t / max(nav_{t-19..t}) - 1（距 20 日高点比例，≤0）",
            "dist_high60": "nav_t / max(nav_{t-59..t}) - 1（距 60 日高点比例，≤0）",
        },
        "window": 60,
    },
}


def compute_family_a(df: pd.DataFrame) -> pd.DataFrame:
    """计算 A 族 9 个特征。df 必须按 (code,date) 升序且含 nav 列。"""
    g = df.groupby("code", sort=False)["nav"]

    for k in (5, 10, 20, 60):
        df[f"ret_{k}"] = df["nav"] / g.shift(k) - 1.0

    df["skip1_mom20"] = g.shift(1) / g.shift(21) - 1.0

    # 20 日 OLS 斜率：x=0..19，w_i=(i-x̄)/Sxx，slope=Σ w_i·nav_{t-19+i}
    n = 20
    x = np.arange(n, dtype=float)
    w = x - x.mean()
    sxx = float((w ** 2).sum())
    w = w / sxx
    slope = np.zeros(len(df), dtype=float)
    for i in range(n):
        slope += w[i] * g.shift(n - 1 - i).to_numpy(dtype=float)
    mean20 = g.transform(lambda s: s.rolling(n, min_periods=n).mean())
    df["slope20"] = slope / mean20.to_numpy(dtype=float)

    # R² = slope²·Sxx / Syy，Syy = n·var(ddof=0)
    var20 = g.transform(lambda s: s.rolling(n, min_periods=n).var(ddof=0))
    syy = (var20 * n).to_numpy(dtype=float)
    df["r2_20"] = np.where(syy > 0, slope ** 2 * sxx / np.where(syy > 0, syy, 1.0), np.nan)
    df["r2_20"] = np.clip(df["r2_20"], 0.0, 1.0)

    for k in (20, 60):
        hi = g.transform(lambda s: s.rolling(k, min_periods=k).max())
        df[f"dist_high{k}"] = df["nav"] / hi.to_numpy(dtype=float) - 1.0
    return df


def check_scale_invariance(sample: pd.DataFrame, feats: list[str]) -> dict:
    """硬约束：nav 整体乘常数后所有特征值不变。失败抛错。"""
    a = compute_family_a(sample.copy())[feats]
    b_df = sample.copy()
    b_df["nav"] = b_df["nav"] * 7.3
    b = compute_family_a(b_df)[feats]
    rel = {}
    for c in feats:
        denom = float(np.nanmax(np.abs(a[c].to_numpy(dtype=float)))) or 1.0
        diff = float(np.nanmax(np.abs(a[c].to_numpy(dtype=float) -
                                      b[c].to_numpy(dtype=float))))
        rel[c] = diff / denom
        if rel[c] > 1e-8:
            raise AssertionError(f"尺度不变校验失败 {c}: rel={rel[c]:.3e}")
    return {c: float(f"{v:.2e}") for c, v in rel.items()}


