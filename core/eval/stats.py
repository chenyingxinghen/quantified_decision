"""统计检验：Holm 校正、配对 t、Spearman。从 06/29b 提取。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from config import ablation as ab


def holm(pvals: dict[str, float | None], n_declared: int | None = None,
         alpha: float | None = None) -> dict[str, dict]:
    """Holm step-down；缺失 p 不参与校正，但计入固定比较数分母。"""
    n = n_declared if n_declared is not None else ab.N_COMPARISONS
    a = alpha if alpha is not None else ab.HOLM_ALPHA
    keys = [k for k, v in pvals.items() if v is not None]
    out = {k: {"p": v, "p_holm": None, "rank": None, "reject": False}
           for k, v in pvals.items()}
    if not keys:
        return out
    order = sorted(keys, key=lambda k: pvals[k])
    m = max(n, len(order))
    running = 0.0
    for i, k in enumerate(order, start=1):
        running = max(running, (m - i + 1) * float(pvals[k]))
        out[k]["p_holm"] = round(min(1.0, running), 6)
        out[k]["rank"] = i
        out[k]["reject"] = out[k]["p_holm"] < a
    out["_meta"] = {"n_declared": n, "n_tested": len(order)}
    return out


def paired_t(a: np.ndarray, b: np.ndarray) -> dict:
    """配对 t 检验（a - b）。"""
    x = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or np.allclose(x, 0):
        return {"t": 0.0, "p": 1.0, "mean_diff": 0.0, "n": int(len(x))}
    res = sps.ttest_1samp(x, 0.0)
    return {"t": round(float(res.statistic), 3), "p": round(float(res.pvalue), 6),
            "mean_diff": round(float(x.mean()), 6), "n": int(len(x))}


def t_stat(x: np.ndarray) -> dict:
    d = np.asarray(x, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2 or np.std(d) == 0:
        return {"t": 0.0, "p": 1.0, "mean": float(np.mean(d)) if len(d) else np.nan}
    res = sps.ttest_1samp(d, 0.0)
    return {"t": round(float(res.statistic), 3), "p": round(float(res.pvalue), 6),
            "mean": round(float(d.mean()), 6)}


def spearman(a, b) -> float:
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))
