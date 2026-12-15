"""事件评价尺：旧 62 的已评分候选诊断，以及旧 82 的全合格池对照。

causal 标签沿用确认上行入场、R1/R2/TRAIL 出场；legacy 标签含事后枢轴，
仅供原诊断脚本取证。62 用评分交集作基线，小截面可少于 5；82 用全合格池作
基线，模型统计要求当日满 5。两者保留各自池的排序、等权、成本和抽样顺序。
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
    return eval_causal_candidates(lab[lab["date"].between(start, end)], sc, reps)


def eligible_events(labels: pd.DataFrame) -> pd.DataFrame:
    """按旧评价尺取合格事件；保留标签的原始行序。"""
    return labels[(labels["can_enter"] == 1) & (labels["event_observed"] == 1)
                  & (labels["is_censored"] == 0) & np.isfinite(labels["event_return"])]


def _joined_events(pool: pd.DataFrame, sc: pd.DataFrame) -> pd.DataFrame:
    d = pool.merge(sc, on=["date", "code"], how="inner")
    d = d[np.isfinite(d["rank"])]
    return d.sort_values(["date", "rank"], ascending=[True, False], kind="mergesort")


def eval_causal_candidates(labels: pd.DataFrame, sc: pd.DataFrame, reps: int = REPS, *,
                           full_pool: bool = False) -> dict:
    """sc 的 rank 是模型分数。默认沿用 62；full_pool 沿用 82 的单模型同尺统计。"""
    eligible = eligible_events(labels)
    d = _joined_events(eligible, sc)
    top = d[d.groupby("date")["rank"].rank(ascending=False, method="first") <= TOP_K]
    if full_pool:
        # 82：生产分数可仅覆盖头部。模型日须凑满 5，基线仍取整个窗口的全合格池。
        counts = top.groupby("date").size()
        top = top[top["date"].isin(counts[counts >= TOP_K].index)]
        if top.empty:
            raise ValueError("全池同尺：没有凑满 Top5 的日期")
        day = top.groupby("date")["event_return"].mean()
        net = float(day.mean() - COST_RT)
        pool_net = float(eligible.groupby("date")["event_return"].mean().mean() - COST_RT)
        null = _random_top5(eligible, reps)
        return {"days": int(len(day)), "n_top5": int(len(top)), "pool_net": pool_net,
                "top5_net": net, "excess_vs_pool": net - pool_net,
                "avg_hold": float(top["hold_days"].mean()), "null_mean": float(null.mean()),
                "p_random": float((null >= net).mean())}

    day = top.groupby("date")["event_return"].agg(["mean", "size"])
    net = float(day["mean"].mean() - COST_RT)
    pool = float(d.groupby("date")["event_return"].mean().mean())

    d = d.copy()
    d["pct"] = d.groupby("date")["rank"].rank(pct=True)
    d["q"] = pd.cut(d["pct"], [0, .2, .4, .6, .8, 1.0], labels=False, include_lowest=True)
    quint = d.groupby("q").agg(ret=("event_return", "mean"),
                               hold=("hold_days", "mean"), n=("code", "size")).reset_index()

    null = _random_top5(d, reps)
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


def _random_top5(pool: pd.DataFrame, reps: int) -> np.ndarray:
    # 保留 62/82 的抽样顺序、逐日累加及 RNG；各自的池行序由调用者保证。
    flat = []
    offs = [0]
    for _, sub in pool.groupby("date"):
        flat.extend(sub["event_return"].to_numpy(float))
        offs.append(len(flat))
    flat = np.asarray(flat, dtype=float)
    offs = np.asarray(offs, dtype=np.int64)
    rng = np.random.default_rng(7)
    null = np.empty(reps)
    for t in range(reps):
        tot = cnt = 0
        for di in range(len(offs) - 1):
            a, b = offs[di], offs[di + 1]
            k = min(TOP_K, b - a)
            pick = rng.choice(b - a, size=k, replace=False) + a
            tot += flat[pick].mean()
            cnt += 1
        null[t] = tot / max(cnt, 1) - COST_RT
    return null
