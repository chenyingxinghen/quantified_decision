"""加权秩 IC：按预测名次加权、在当日全截面上计算，宽度由持仓数反解。

不用「全截面均匀 IC」（把永远不买的股票按同权计入），也不用「最顶部切片 IC」
（样本极少，且是目标本身没给的题目）。这里用 `w_k ∝ k^-α`，α 由
`N_eff(α) = (Σw)² / Σw² = 持仓数` 反解，所以权重形状由交易规则决定，不看结果挑。

纯函数，不做撮合、不读 OOS；返回逐日序列，汇总与区间由调用方决定。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def effective_width(alpha: float, n: int) -> float:
    """权重 w_k = k^-α 的有效宽度 (Σw)²/Σw²；α=0 时等于 n，α 越大越接近 1。"""
    if n < 1:
        raise ValueError("n 必须为正")
    k = np.arange(1, n + 1, dtype=np.float64)
    w = k ** (-alpha)
    return float(w.sum() ** 2 / (w ** 2).sum())


def alpha_for_width(width: float, n: int, *, lo: float = 0.0, hi: float = 8.0,
                    tol: float = 1e-4) -> float:
    """反解 α 使有效宽度等于持仓数；width 越大 α 越小。"""
    if not 0 < width <= n:
        raise ValueError(f"持仓数须在 (0, {n}] 内，收到 {width}")
    if effective_width(lo, n) <= width:
        return lo
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if effective_width(mid, n) > width:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def weighted_rank_ic(rank: np.ndarray, y: np.ndarray, alpha: float) -> float:
    """rank 为 1..n 的预测名次（1=最好）；返回加权秩相关，正值代表名次越高收益越好。"""
    n = len(rank)
    if n < 20:
        return np.nan
    k = np.asarray(rank, dtype=np.float64)
    x = -k
    yr = pd.Series(np.asarray(y, dtype=np.float64)).rank().to_numpy()
    if not np.isfinite(yr).all() or x.std() == 0 or yr.std() == 0:
        return np.nan
    w = k ** (-alpha)
    w = w / w.sum()
    mx, my = float((w * x).sum()), float((w * yr).sum())
    cov = float((w * (x - mx) * (yr - my)).sum())
    vx = float((w * (x - mx) ** 2).sum())
    vy = float((w * (yr - my) ** 2).sum())
    if vx <= 0 or vy <= 0:
        return np.nan
    return cov / np.sqrt(vx * vy)


def daily_weighted_ic(dates, score, y, alpha: float) -> pd.DataFrame:
    """逐日加权秩 IC；同分按代码原序，不因排序不稳定引入额外噪声。"""
    d = pd.DataFrame({"date": np.asarray(dates), "score": np.asarray(score, float),
                      "y": np.asarray(y, float)})
    d = d[np.isfinite(d["score"]) & np.isfinite(d["y"])]
    rows = []
    for dt, g in d.groupby("date"):
        s = g["score"].to_numpy()
        if s.size < 2 or s.std() == 0:
            rows.append({"date": dt, "ic": np.nan, "n": int(s.size)})
            continue
        order = np.argsort(-s, kind="mergesort")
        rank = np.empty(len(s), dtype=np.int64)
        rank[order] = np.arange(1, len(s) + 1)
        rows.append({"date": dt, "ic": weighted_rank_ic(rank, g["y"].to_numpy(), alpha),
                     "n": len(s)})
    return pd.DataFrame(rows)
