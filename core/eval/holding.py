"""持有收益尺：**事件收益**口径（与退出规则一致），替代固定 5 日的 fwd5 尺。

背景（日志 41 §3.4/§4.6）：rank 的标签是"变窗口趋势内收益"，用固定 5 日收益评价会把
长趋势的收益摊薄、把结论算反。本模块把评价统一到事件口径：

    per-trade = mean(event_return of TopK) − round-trip 成本
    excess    = per-trade − 当日事件池等权 event_return
    hit       = TopK 中 event_return > 0 的比例
    hold      = TopK 平均持有天数

并按持有期分层（≤5 日 / 5–20 日 / >20 日）报告，防止"只靠长窗或只靠短窗"。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg

COST_RT = cfg.BUY_COST + cfg.SELL_COST


def event_hold_metrics(df: pd.DataFrame, pred: np.ndarray, *, k: int = 5,
                       cost: float = COST_RT, date_col: str = "date",
                       ret_col: str = "event_return", hold_col: str = "hold_days") -> dict:
    """逐日 TopK 的事件口径收益。df 与 pred 行对齐，需含 date/ret/hold。"""
    t = df[[date_col, ret_col, hold_col]].copy()
    t["p"] = np.asarray(pred, dtype=float)
    t = t[np.isfinite(t["p"]) & np.isfinite(t[ret_col])]
    if t.empty:
        return {"days": 0, "net_per_trade": np.nan, "excess_vs_universe": np.nan,
                "hit_rate": np.nan, "avg_hold_days": np.nan}

    rows = []
    for _, g in t.groupby(date_col, sort=True):
        if len(g) < k:
            continue
        sel = g.iloc[np.argsort(-g["p"].to_numpy(), kind="stable")[:k]]
        rows.append((float(sel[ret_col].mean()) - cost, float(g[ret_col].mean()),
                     float(sel[ret_col].gt(0).mean()), float(sel[hold_col].mean()),
                     sel))
    r = pd.DataFrame([x[:4] for x in rows],
                     columns=["net", "univ", "hit", "hold"])
    sel_all = pd.concat([x[4] for x in rows]) if rows else pd.DataFrame(columns=[ret_col, hold_col])
    n = len(r)
    se = float(r["net"].std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan

    def bucket(lo, hi):
        m = (sel_all[hold_col] > lo) & (sel_all[hold_col] <= hi) if hi else (sel_all[hold_col] > lo)
        if not m.any():
            return None, 0
        return float(sel_all.loc[m, ret_col].mean() - cost), int(m.sum())

    out = {"days": n, "net_per_trade": float(r["net"].mean()), "net_se": se,
           "excess_vs_universe": float((r["net"] - r["univ"]).mean()),
           "hit_rate": float(r["hit"].mean()), "avg_hold_days": float(r["hold"].mean()),
           "median_net": float(r["net"].median()), "cost_rt": cost}
    out["short_le5"], out["n_short"] = bucket(-1.0, 5)
    out["mid_5_20"], out["n_mid"] = bucket(5, 20)
    out["long_gt20"], out["n_long"] = bucket(20, None)
    return out


def label_sufficiency(df: pd.DataFrame, label_col: str = "energy_label",
                      ret_col: str = "event_return", bins: int = 10) -> dict:
    """标签充分性：十分位单调 + 顶档价差 + 饱和比例（替代只看 5 档均值）。"""
    sub = df[[label_col, ret_col]].dropna()
    if len(sub) < bins * 50:
        return {"ok": False, "reason": "样本不足"}
    q = pd.qcut(sub[label_col], bins, labels=False, duplicates="drop")
    means = sub.groupby(q)[ret_col].mean()
    diffs = np.diff(means.to_numpy())
    mono = bool((diffs >= 0).all())
    absx = sub[label_col].abs()
    # 去 clip 后不再有"截断堆积"，改为检查**边界堆积**：落在最大绝对值附近的样本占比。
    # 若标签又被 clip，这一项会接近 clip 命中率（旧口径 8.4%），从而报警。
    pileup = float((absx >= absx.max() * 0.999).mean())
    top_spread = float(means.iloc[-1] - means.iloc[0])
    return {"ok": mono and len(means) == bins and pileup < 0.01, "monotone_deciles": mono,
            "bin_means": {int(k): round(float(v), 6) for k, v in means.items()},
            "top_minus_bottom": top_spread, "boundary_pileup": pileup,
            "max_abs": float(absx.max()), "n": int(len(sub))}
