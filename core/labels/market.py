"""市场赚钱效应标签（market head 的监督目标）。

关键：标签必须是残差口径的全池赚钱效应，不得用指数收益（否则撞 H4b 反证）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def market_playability(energy_by_day: pd.DataFrame, mode: str = "positive_share",
                       quantile: float = 0.8, min_stocks: int = 100,
                       bounds: tuple[float, float] | None = None) -> pd.Series:
    """日级赚钱效应。

    energy_by_day: 每行一只股票当日，须含 date / energy_label。
    mode = positive_share : P(energy > 0 | 当日有效事件样本)，天然 ∈[0,1]
    mode = upper_tail     : 上尾 quantile 分位均值（原始量，单位与 energy_label 相同）

    bounds：仅 upper_tail 使用。给定时按 (lo, hi) 做仿射映射并截到 [0,1]，
    必须由**训练期**统计量给出，不得使用全样本 min/max（那会把 Val/OOS 的量纲带进训练）。
    不给定时返回原始上尾均值；排序类指标（Spearman / NDCG）对其仿射变换不变。
    """
    if mode == "positive_share":
        valid = energy_by_day[np.isfinite(energy_by_day["energy_label"])]
        stats = valid.assign(positive=valid["energy_label"] > 0).groupby("date")["positive"].agg(["size", "mean"])
        dates = pd.Index(energy_by_day["date"].unique(), name="date").sort_values()
        out = stats["mean"].where(stats["size"] >= min_stocks).reindex(dates)
    elif mode == "upper_tail":
        def _tail(x: pd.Series) -> float:
            v = x.dropna()
            if len(v) < min_stocks:
                return np.nan
            thr = v.quantile(quantile)
            return float(v[v >= thr].mean())
        out = energy_by_day.groupby("date")["energy_label"].apply(_tail)
        if bounds is not None:
            lo, hi = float(bounds[0]), float(bounds[1])
            if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
                raise ValueError(f"bounds 非法: {bounds}")
            out = ((out - lo) / (hi - lo)).clip(0.0, 1.0)
    else:
        raise ValueError(f"未知 mode: {mode}")
    return out.astype(float).rename("playability")


def market_playability_stats(labels: pd.Series, pred: pd.Series) -> dict:
    """market head 检验辅助：Spearman 相关 + Top-quintile 分离度。"""
    sub = pd.concat([labels.rename("y"), pred.rename("p")], axis=1).dropna()
    if len(sub) < 40:
        raise ValueError("样本不足")
    rho = float(sub["y"].corr(sub["p"], method="spearman"))
    q = pd.qcut(sub["p"], 5, labels=False, duplicates="drop")
    from sklearn.metrics import roc_auc_score

    top = sub.loc[q == q.max(), "y"].mean()
    bot = sub.loc[q == q.min(), "y"].mean()
    above_median = sub["y"] > sub["y"].median()
    auc = float(roc_auc_score(above_median, sub["p"])) if above_median.nunique() == 2 else None
    return {"spearman": rho, "top_quintile_y": float(top), "mean_y": float(sub["y"].mean()),
            "bottom_quintile_y": float(bot), "spread": float(top - bot),
            "top_vs_all": float(top - sub["y"].mean()), "auc_above_median": auc, "n": int(len(sub))}
