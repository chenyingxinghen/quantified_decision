"""因果/旧评价尺上的组合层评估原语（从 59_causal_vs_legacy 抽取，口径逐字保留）。

评价尺：
  legacy = labels_{y}（事后枢轴段幅，含前视，日志 47 §1 已作废）
  causal = labels_causal_{y}（已确认上行入场 + R1/R2/TRAIL 出场，纯实时，日志 49）

对指定尺与 rank 分数算：池内等权、Top5 净收益（扣 COST_RT）、同日随机抽 5 的
零假设、rank 分五层的逐笔收益。rank 分数须在**全样本**上预测（因果池含非事件行，
不能用 only_events=True 的旧池）。

从 scripts/diagnostics/59_causal_vs_legacy.py 抽取，函数体与常量不变；62 通过
importlib 动态加载 59 的写法改为直接 import 本模块。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg

YEARS = (2023, 2024)
VAL_CUT = "2024-10-08"
COST_RT = 0.0021
TOP_K = 5
REPS = 2000


def load_ruler(kind: str, years: tuple[int, ...] | list[int] | None = None) -> pd.DataFrame:
    """读取评价尺标签；kind ∈ {legacy, causal}。

    years 默认仍为 (2023, 2024)；OOS 评估显式传年份，不覆盖现役基线窗口。
    """
    ys = tuple(years) if years is not None else YEARS
    if kind == "legacy":
        fs = [pd.read_parquet(cfg.LABELS_DIR / f"labels_{y}.parquet",
                              columns=["date", "code", "can_enter", "event_observed",
                                       "is_censored", "event_return", "hold_days", "exit_reason"])
              for y in ys]
    elif kind == "causal":
        fs = [pd.read_parquet(cfg.DATA_DIR / "labels_causal" / f"labels_causal_{y}.parquet",
                              columns=["date", "code", "can_enter", "event_observed",
                                       "is_censored", "event_return", "hold_days", "exit_reason"])
              for y in ys]
    else:
        raise SystemExit(f"未知评价尺 {kind}（仅 legacy/causal）")
    d = pd.concat(fs, ignore_index=True)
    d["date"] = d["date"].astype(str)
    d["code"] = d["code"].astype(str)
    return d


def eval_ruler(kind: str, sc: pd.DataFrame, reps: int = REPS, *,
               years: tuple[int, ...] | list[int] | None = None,
               start: str = "2023-01-01", end: str = VAL_CUT) -> dict:
    """在评价尺上评估 rank 分数的 Top5 表现（函数体从 59 逐字抽取）。

    years/start/end 可显式指向 OOS；默认值与现役 Val 基线完全一致。
    """
    lab = load_ruler(kind, years=years)
    d = lab.merge(sc, on=["date", "code"], how="inner")
    d = d[(d["date"] >= start) & (d["date"] <= end)]
    d = d[(d["can_enter"] == 1) & (d["event_observed"] == 1) & (d["is_censored"] == 0)]
    d = d[np.isfinite(d["event_return"]) & np.isfinite(d["rank"])]
    d = d.sort_values(["date", "rank"], ascending=[True, False], kind="mergesort")
    d["r"] = d.groupby("date")["rank"].rank(ascending=False, method="first")

    top = d[d["r"] <= TOP_K]
    day = top.groupby("date")["event_return"].agg(["mean", "size"])
    net = float(day["mean"].mean() - COST_RT)
    pool = float(d.groupby("date")["event_return"].mean().mean())

    d = d.copy()
    d["pct"] = d.groupby("date")["rank"].rank(pct=True)
    d["q"] = pd.cut(d["pct"], [0, .2, .4, .6, .8, 1.0], labels=False, include_lowest=True)
    quint = d.groupby("q").agg(ret=("event_return", "mean"),
                               hold=("hold_days", "mean"), n=("code", "size")).reset_index()

    g = d.groupby("date")
    vals, idx_of_date = [], {}
    flat = []
    offs = [0]
    for dt, sub in g:
        idx_of_date[dt] = len(offs) - 1
        flat.extend(sub["event_return"].to_numpy(float))
        offs.append(len(flat))
    flat = np.asarray(flat, dtype=float)
    offs = np.asarray(offs, dtype=np.int64)
    rng = np.random.default_rng(7)
    days = list(idx_of_date.keys())
    null = np.empty(reps)
    for t in range(reps):
        tot, cnt = 0.0, 0
        for di, dt in enumerate(days):
            a, b = offs[di], offs[di + 1]
            k = min(TOP_K, b - a)
            if k <= 0:
                continue
            pick = rng.choice(b - a, size=k, replace=False) + a
            tot += flat[pick].mean()
            cnt += 1
        null[t] = tot / max(cnt, 1) - COST_RT
    p = float((null >= net).mean())

    return {"days": int(len(day)),
            "pool_net": pool - COST_RT,
            "top5_net": net,
            "excess_vs_pool": net - (pool - COST_RT),
            "avg_hold": float(top["hold_days"].mean()),
            "null_mean": float(null.mean()),
            "lift_vs_null": float(net / null.mean()) if null.mean() != 0 else float("nan"),
            "p_random": p,
            "quintiles": [{"q": int(q["q"]), "ret": round(float(q["ret"]), 5),
                           "hold": round(float(q["hold"]), 2), "n": int(q["n"])}
                          for q in quint.to_dict("records")]}
