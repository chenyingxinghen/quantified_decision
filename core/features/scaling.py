"""截面分位、稳健归一化、尺度不变校验。

从 scripts/pipeline/05/06/16/17 提取，统一口径：
- 截面分位按日 rank(pct=True)，训练/推理同一函数，无全样本统计；
- 尺度不变硬约束：nav 乘常数后所有特征不变，误差 > 1e-8 抛错。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_cs_columns(df: pd.DataFrame, feats: list[str]) -> list[str]:
    """按日截面分位归一化，返回新增列名。原地修改 df。"""
    out = []
    for c in feats:
        cs = f"{c}_cs"
        df[cs] = df.groupby("date", sort=False)[c].rank(pct=True)
        out.append(cs)
    return out


def winsorize_by_date(s: pd.Series, p: float = 0.01) -> pd.Series:
    """按日缩尾。s 须为 MultiIndex(date, ...) 或带 date 列的 Series。"""
    if isinstance(s.index, pd.MultiIndex) and "date" in s.index.names:
        return s.groupby(level="date").transform(
            lambda x: x.clip(x.quantile(p), x.quantile(1 - p)))
    raise ValueError("winsorize_by_date 需要 MultiIndex 含 date 层")


def robust_normalize(s: pd.Series, clip: float = 10.0) -> pd.Series:
    """robust median/IQR + clip，供 sigmoid 前使用。"""
    med = s.median()
    iqr = s.quantile(0.75) - s.quantile(0.25)
    if not np.isfinite(iqr) or iqr == 0:
        iqr = 1.0
    return ((s - med) / iqr).clip(-clip, clip)


def check_scale_invariance(sample: pd.DataFrame, feats: list[str],
                           transform, factor: float = 7.3, tol: float = 1e-8) -> dict[str, float]:
    """尺度不变硬约束校验。transform 接收 DataFrame 返回含 feats 的 DataFrame。

    fail-fast：任一列相对误差 > tol 抛 AssertionError。
    """
    a = transform(sample.copy())[feats]
    b_df = sample.copy()
    b_df["nav"] = b_df["nav"] * factor
    b = transform(b_df)[feats]
    rel: dict[str, float] = {}
    for c in feats:
        va = a[c].to_numpy(dtype=float)
        vb = b[c].to_numpy(dtype=float)
        finite = np.isfinite(va)
        if not finite.any() or not np.array_equal(np.isnan(va), np.isnan(vb)) or np.isinf(va).any() or np.isinf(vb).any():
            raise AssertionError(f"尺度不变校验缺少有效样本或覆盖率改变: {c}")
        denom = float(np.max(np.abs(va[finite]))) or 1.0
        diff = float(np.max(np.abs(va[finite] - vb[finite])))
        rel[c] = diff / denom
        if rel[c] > tol:
            raise AssertionError(f"尺度不变校验失败 {c}: rel={rel[c]:.3e}")
    return {c: float(f"{v:.2e}") for c, v in rel.items()}
