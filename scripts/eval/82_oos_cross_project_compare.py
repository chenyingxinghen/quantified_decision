"""OOS 跨项目公平对比：两侧信号在同一因果尺、同一成本、同一窗口上评估。

研究侧读 81_oos_rank_eval.py 的全截面分数；原项目侧读 export_oos_topk.py 导出的
逐日 Top10 原始分。两者只提供「当日选中的候选」，评价尺、事件收益与随机零假设
完全沿用 core.eval.ruler 的口径（COST_RT/TOP_K/rng seed=7），不比较各自执行规则。

用法：
    QUANTIFIED_DATA_DIR=<隔离OOS目录> python scripts/eval/82_oos_cross_project_compare.py \
        --decision-scores <T147 top10 parquet> --out <report.json>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.eval.ruler import COST_RT, TOP_K, load_ruler

YEARS = (2025, 2026)


def _full_pool(start: str, end: str) -> pd.DataFrame:
    d = load_ruler("causal", years=YEARS)
    d = d[(d["date"] >= start) & (d["date"] <= end)]
    d = d[(d["can_enter"] == 1) & (d["event_observed"] == 1) & (d["is_censored"] == 0)]
    return d[np.isfinite(d["event_return"])]


def _pool(scores: pd.DataFrame, score_col: str, start: str, end: str) -> pd.DataFrame:
    lab = _full_pool(start, end)
    d = lab.merge(scores, on=["date", "code"], how="inner")
    d = d[(d["date"] >= start) & (d["date"] <= end)]
    d = d[(d["can_enter"] == 1) & (d["event_observed"] == 1) & (d["is_censored"] == 0)]
    d = d[np.isfinite(d["event_return"]) & np.isfinite(d[score_col])]
    return d.sort_values(["date", score_col], ascending=[True, False], kind="mergesort")


def _metrics(d: pd.DataFrame, score_col: str, reps: int, pool: pd.DataFrame) -> dict:
    """pool 必须是全量合格池；原项目只导出 Top10 时不能用其候选池冒充全池。"""
    d = d.copy()
    d["r"] = d.groupby("date")[score_col].rank(ascending=False, method="first")
    top = d[d["r"] <= TOP_K]
    # 与 eval_ruler 一致：只统计当日至少凑够 Top5 的截面，避免候选缺失时变成 Top3/Top4。
    enough = top.groupby("date").size()
    top = top[top["date"].isin(enough[enough >= TOP_K].index)]
    day = top.groupby("date")["event_return"].mean()
    net = float(day.mean() - COST_RT)
    pool_net = float(pool.groupby("date")["event_return"].mean().mean() - COST_RT)

    g = pool.groupby("date")
    flat, offs = [], [0]
    for _, sub in g:
        flat.extend(sub["event_return"].to_numpy(float))
        offs.append(len(flat))
    flat = np.asarray(flat, float)
    offs = np.asarray(offs, np.int64)
    rng = np.random.default_rng(7)
    null = np.empty(reps)
    for t in range(reps):
        tot = cnt = 0
        for di in range(len(offs) - 1):
            a, b = offs[di], offs[di + 1]
            k = min(TOP_K, b - a)
            if k <= 0:
                continue
            tot += flat[rng.choice(b - a, size=k, replace=False) + a].mean()
            cnt += 1
        null[t] = tot / max(cnt, 1) - COST_RT
    return {"days": int(len(day)), "n_top5": int(len(top)), "pool_net": pool_net,
            "top5_net": net, "excess_vs_pool": net - pool_net,
            "avg_hold": float(top["hold_days"].mean()) if "hold_days" in top else None,
            "null_mean": float(null.mean()), "p_random": float((null >= net).mean())}


def _top5(d: pd.DataFrame, score_col: str) -> pd.DataFrame:
    t = d[d.groupby("date")[score_col].rank(ascending=False, method="first") <= TOP_K]
    enough = t.groupby("date").size()
    return t[t["date"].isin(enough[enough >= TOP_K].index)]


def _paired(a: pd.DataFrame, b: pd.DataFrame, reps: int = 500) -> dict:
    """按日配对比较 a−b；5 日块自助给出 CI。"""
    x = a.groupby("date")["event_return"].mean()
    y = b.groupby("date")["event_return"].mean()
    idx = sorted(set(x.index) & set(y.index))
    diff = (x.loc[idx] - y.loc[idx]).to_numpy(float)
    rng = np.random.default_rng(7)
    n = len(diff)
    boot = np.empty(reps)
    for t in range(reps):
        starts = rng.integers(0, n, size=int(np.ceil(n / 5)))
        sample = np.concatenate([diff[i:i + 5] for i in starts])[:n]
        boot[t] = sample.mean()
    return {"days": n, "mean_diff": float(diff.mean()),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "win_share": float((diff > 0).mean())}


def main() -> int:
    if not os.environ.get("QUANTIFIED_DATA_DIR"):
        raise SystemExit("必须显式设置 QUANTIFIED_DATA_DIR 指向隔离 OOS 目录")
    ap = argparse.ArgumentParser()
    ap.add_argument("--research-scores", default=str(cfg.DATA_DIR / "eval" / "rank_causal_oos_scores.parquet"))
    ap.add_argument("--decision-scores", required=True)
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-12-08")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rs = pd.read_parquet(a.research_scores)
    ds = pd.read_parquet(a.decision_scores)
    full = _full_pool(a.start, a.end)
    out: dict = {"spec": {"window": [a.start, a.end], "reps": a.reps,
                          "cost": COST_RT, "top_k": TOP_K,
                          "decision_score_source": f"production Top{int(ds['rank'].max())} prob (MLFS_DEBUG_RANK)"}}
    tops: dict[str, pd.DataFrame] = {}
    for seed in sorted(rs["seed"].unique()):
        s = rs[rs["seed"] == seed].copy()
        s["score"] = s["rank"].astype(float)   # 81 里的 rank 列是模型分数，不是名次
        d = _pool(s, "score", a.start, a.end)
        key = f"rank_gbdt_causal_s{seed}"
        out[key] = _metrics(d, "score", a.reps, full)
        tops[key] = _top5(d, "score")
        print(f"[{key}] top5={out[key]['top5_net']:+.4f} excess={out[key]['excess_vs_pool']:+.4f} "
              f"p={out[key]['p_random']:.4f} days={out[key]['days']}", flush=True)

    d = ds[np.isfinite(ds["prob"])].copy()   # rank 列是导出名次，不再二次截断
    dd = _pool(d, "prob", a.start, a.end)
    dlabel = f"T147_nam_top{int(ds['rank'].max())}"
    out[dlabel] = _metrics(dd, "prob", a.reps, full)
    tops[dlabel] = _top5(dd, "prob")
    print(f"[{dlabel}] top5={out[dlabel]['top5_net']:+.4f} "
          f"excess={out[dlabel]['excess_vs_pool']:+.4f} "
          f"p={out[dlabel]['p_random']:.4f} days={out[dlabel]['days']}", flush=True)

    common_dates = set(tops[dlabel]["date"])
    pool_common = full[full["date"].isin(common_dates)]
    for key in list(tops):
        if key.startswith("rank_gbdt_causal"):
            d_common = tops[key] if set(tops[key]["date"]) == common_dates else None
            if d_common is None:
                # 用完整当日 Top5 重算在共同日期上的指标，不能只取交集行。
                rs_seed = int(key.split("_s")[-1])
                s = rs[rs["seed"] == rs_seed].copy()
                s["score"] = s["rank"].astype(float)
                d_common = _top5(_pool(s, "score", a.start, a.end), "score")
                d_common = d_common[d_common["date"].isin(common_dates)]
            out[f"{key}_on_common_days"] = _metrics(d_common, "score", a.reps, pool_common)
            out[f"paired_{dlabel}_minus_{key}"] = _paired(tops[dlabel], tops[key])

    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[write] {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
