"""个股能量标签（沿用 labels_v2 口径 + 训练前单调性硬约束）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import labels as lb


def resid_return(event_return: float, beta_mkt: float, market_hold: float,
                 beta_blk: float, block_hold: float) -> float:
    """剥市场 β 与行业/块 β 的事件残差收益（01 §2.2）。"""
    return float(event_return - beta_mkt * market_hold - beta_blk * block_hold)


def path_efficiency(resid_total: float, daily_resid: np.ndarray, eps: float = 1e-12) -> float:
    """路径效率 = |终点残差| / Σ|每日残差|。"""
    denom = float(np.abs(np.asarray(daily_resid, dtype=float)).sum()) + eps
    return float(np.clip(abs(float(resid_total)) / denom, 0.0, 1.0))


def energy_label(resid_total: float, hold_days: int, daily_resid: np.ndarray,
                 clip: float | None = None) -> float:
    """单位时间有符号残差 (r/hold_days)·path_eff。

    2026-12-06：**默认不再裁剪**。实测 clip ±0.05 命中 8.4% 样本、使事件收益净额少 0.61pp
    （14.32%→14.93%，见日志 41 §4.6）；去裁后 |raw| 的 p95=0.068、p99=0.114、max≈0.20，
    量纲仍适配 `ENERGY_CLIP` 作为损失归一尺度。需要复现旧口径时显式传 clip=lb.ENERGY_CLIP。
    """
    if hold_days <= 0:
        return np.nan
    r = float(resid_total)
    eff = path_efficiency(r, daily_resid)
    raw = (r / hold_days) * eff
    return float(raw if clip is None else np.clip(raw, -clip, clip))


def monotonicity_check(df: pd.DataFrame, label_col: str = "energy_label",
                       fwd_col: str = "fwd_return", q: int = 5) -> dict:
    """训练前硬约束：标签分档后未来收益须单调。不单调即抛错。

    df 须含 label_col 与 fwd_col。分档用分位数，返回每档均值与单调性判定。
    """
    if label_col not in df or fwd_col not in df:
        raise KeyError(f"需要列 {label_col} 与 {fwd_col}")
    sub = df[[label_col, fwd_col]].dropna()
    if len(sub) < q * 20:
        raise ValueError(f"样本不足: {len(sub)}")
    try:
        bins = pd.qcut(sub[label_col], q, labels=False, duplicates="drop")
    except ValueError as e:
        raise ValueError(f"标签分档失败: {e}") from e
    grp = sub.groupby(bins)[fwd_col].mean().sort_index()
    inc = len(grp) == q and bool((np.diff(grp.to_numpy()) >= 0).all()) and grp.iloc[-1] > grp.iloc[0]
    if not inc:
        raise AssertionError(f"标签未形成 {q} 档递增未来收益: {grp.round(6).to_dict()}")
    return {"monotonic": True, "direction": "increasing",
            "bin_means": grp.round(6).to_dict(), "n": int(len(sub))}
