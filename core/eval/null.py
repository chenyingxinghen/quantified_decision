"""随机零假设：打乱标签/排序，估计观测指标的偶然分布。

K=5 时组合收益方差极大，重复次数 ≥10000（01 §4）。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def industry_ic_null(pred: np.ndarray, labels: np.ndarray, *, reps: int, block_days: int, seed: int = 7) -> dict:
    p, y = (rankdata(x, axis=1).astype(float) for x in (pred, labels))
    p -= p.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(p, axis=1) * np.linalg.norm(y, axis=1)
    usable = norm > 0
    if not usable.any():
        raise ValueError("缺少可排序的行业截面")
    p, y = p[usable] / norm[usable, None], y[usable]
    blocks = (np.arange(len(pred)) // block_days)[usable]
    real = float(np.sum(p * y, axis=1).mean())
    rng = np.random.default_rng(seed)
    vals = np.empty(reps)
    for i in range(reps):
        perm = rng.random((blocks[-1] + 1, p.shape[1])).argsort(axis=1)[blocks]
        vals[i] = np.sum(p * np.take_along_axis(y, perm, axis=1), axis=1).mean()
    return {"real": real, "p": float(((vals >= real).sum() + 1) / (reps + 1)),
            "null_mean": float(vals.mean()), "null_p95": float(np.quantile(vals, .95)),
            "reps": reps, "block_days": block_days, "days": int(usable.sum())}


def random_null(metric_fn, real_score: float, labels: np.ndarray,
                reps: int = 10000, seed: int = 42,
                shuffle_features: bool = False,
                pred: np.ndarray | None = None) -> dict:
    """通用随机零假设。

    metric_fn(pred, true) -> float。
    - 传入 `pred`（推荐）：固定真实预测，打乱标签，零分布 = metric_fn(pred, y_perm)，
      回答「这个预测分数是否显著优于标签随机时的表现」。
    - 不传 `pred`：退化为标签自相关口径 metric_fn(y, y_perm)，**不含预测信息**，
      只用于无预测基线的对照，不要用它给预测分数做显著性。
    - shuffle_features=True 时改为打乱 pred。
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(labels)
    vals = np.empty(reps, dtype=float)
    for i in range(reps):
        p = rng.permutation(y)
        if shuffle_features:
            vals[i] = metric_fn(p, y)
        elif pred is not None:
            vals[i] = metric_fn(np.asarray(pred), p)
        else:
            vals[i] = metric_fn(y, p)
    vals = vals[np.isfinite(vals)]
    pval = float((vals >= real_score).sum() + 1) / (len(vals) + 1)
    return {"real": float(real_score), "p": pval,
            "null_mean": round(float(vals.mean()), 6),
            "null_p95": round(float(np.quantile(vals, 0.95)), 6),
            "reps": int(reps),
            "mode": "pred_vs_shuffled_label" if pred is not None and not shuffle_features
                    else ("shuffled_pred" if shuffle_features else "label_autocorr")}


def block_null(metric_fn, real_score: float, labels: np.ndarray,
               pred: np.ndarray, block: int = 20, reps: int = 10000,
               seed: int = 42) -> dict:
    """分块置换零假设：保持标签的短程自相关结构，只打乱块顺序。

    日级标签（如 market playability）lag-1 自相关常 >0.9，逐点置换会破坏持续性，
    使零分布过窄、p 值虚高。分块置换是这类序列的正确零假设。
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(labels)
    p = np.asarray(pred)
    n = len(y)
    block = max(1, min(int(block), n))
    starts = np.arange(0, n, block)
    vals = np.empty(reps, dtype=float)
    for i in range(reps):
        order = rng.permutation(len(starts))
        perm = np.concatenate([y[starts[j]:starts[j] + block] for j in order])[:n]
        vals[i] = metric_fn(p, perm)
    vals = vals[np.isfinite(vals)]
    return {"real": float(real_score),
            "p": float((vals >= real_score).sum() + 1) / (len(vals) + 1),
            "null_mean": round(float(vals.mean()), 6),
            "null_p95": round(float(np.quantile(vals, 0.95)), 6),
            "reps": int(reps), "block": int(block), "mode": "block_permutation"}


def noise_null(sizes: list[int], reps: int, seed: int) -> dict[int, dict]:
    """列数匹配的噪声列零假设（同列数随机特征的性能分布）。

    需外部模型工厂，故本函数只生成随机矩阵与种子，调用方负责训练/评估。
    """
    rng = np.random.default_rng(seed)
    out: dict[int, dict] = {}
    for n in sorted(set(sizes)):
        out[n] = {"seeds": [int(rng.integers(0, 2**31)) for _ in range(reps)],
                  "n_cols": n}
    return out
