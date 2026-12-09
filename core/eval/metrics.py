"""排序与命中指标。从 scripts/pipeline/29/33/34 提取，行为一致。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ndcg_at_k(pred: np.ndarray, true: np.ndarray, k: int = 5) -> float:
    """NDCG@k。relevance 须为数值；按 pred 排序取前 k。"""
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    if len(pred) != len(true) or len(pred) == 0:
        return np.nan
    k = min(k, len(pred))
    order = np.argsort(-pred, kind="stable")[:k]
    dcg = float(np.sum(true[order] / np.log2(np.arange(2, k + 2))))
    ideal = np.sort(true)[::-1][:k]
    idcg = float(np.sum(ideal / np.log2(np.arange(2, k + 2))))
    return dcg / idcg if idcg > 0 else 0.0


def rank_ic(pred: np.ndarray, true: np.ndarray) -> float:
    """截面 Spearman IC。"""
    a = pd.Series(np.asarray(pred, dtype=float))
    b = pd.Series(np.asarray(true, dtype=float))
    return float(a.corr(b, method="spearman"))


def daily_ic(df: pd.DataFrame, sig: str, fwd: str) -> pd.Series:
    """逐日截面 IC。df 须含 date / sig / fwd。"""
    return df.groupby("date")[[sig, fwd]].apply(
        lambda g: g[sig].corr(g[fwd], method="spearman") if len(g) > 10 else np.nan
    ).rename("ic")


def topk_hit_rate(df: pd.DataFrame, score_col: str, hit_col: str, k: int = 5) -> float:
    """逐日 TopK 平均命中率。df 须含 date / score_col / hit_col(0/1)。"""
    def _one(g: pd.DataFrame) -> float:
        if len(g) < k:
            return np.nan
        top = g.nlargest(k, score_col)
        return float(top[hit_col].mean())
    return float(df.groupby("date", group_keys=False).apply(_one).mean())
