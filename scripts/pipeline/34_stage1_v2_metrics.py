"""A1：Stage 1 v2 三层评估口径补全（对象 = 49 列全集模型）。

只做诊断，不改训练口径、不开 OOS。口径见
`docs/工作日志/15_Stage1_v2后续验证预注册.md` §2。

产物：
- data/_meta/stage1_v2_metrics.json
- logs/stage1_v2_metrics.md
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ablation as ab  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("stage1_v2_metrics", "stage1_v2_metrics.log")
BUY_COST = cfg.BUY_COST
SELL_COST = cfg.SELL_COST
TOPQ = 0.05
CAP_COL = "log_mktcap_cs"


def _load33():
    spec = importlib.util.spec_from_file_location(
        "a33", ROOT / "scripts/pipeline/33_stage1_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _daily_groups(df: pd.DataFrame):
    for _, g in df.groupby("date", sort=False):
        yield g


def _random_ndcg(df: pd.DataFrame, seed: int) -> float:
    """每日随机排序的 NDCG@5 均值（随机基线）。"""
    rng = np.random.default_rng(seed)
    vals = []
    for g in _daily_groups(df):
        if len(g) < ab.MIN_GROUP_FOR_TOPK:
            continue
        y = g["eval_energy"].to_numpy()
        p = rng.random(len(g))
        order = np.argsort(-p)[:ab.MIN_GROUP_FOR_TOPK]
        rel = pd.Series(y).rank(pct=True).to_numpy()[order]
        gains = 2 ** rel - 1
        disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
        dcg = float((gains * disc).sum())
        ideal = np.sort(2 ** pd.Series(y).rank(pct=True).to_numpy() - 1)[::-1][:ab.MIN_GROUP_FOR_TOPK]
        idcg = float((ideal * disc[:len(ideal)]).sum())
        vals.append(dcg / idcg if idcg > 0 else np.nan)
    a = np.asarray([v for v in vals if np.isfinite(v)])
    return float(a.mean()) if len(a) else np.nan


def _pool_baseline(va: pd.DataFrame) -> dict:
    """无选择基准：事件池里**随便选**一只可完成事件的票，扣成本后的收益分布。

    事件标签按趋势阶段构造，样本天然偏正（出场规则截取趋势），且入场时无法知道
    趋势会形成。因此「模型 Top5 的绝对收益」必须减去这个池基线，才是选择带来的增量。
    """
    ev = va[(va["can_enter"] == 1) & (va["event_observed"] == 1)]
    net = (ev["event_return"].to_numpy(dtype=float) - (BUY_COST + SELL_COST))
    net = net[np.isfinite(net)]
    if len(net) == 0:
        return {"mean": None, "median": None, "positive_ratio": None, "n": 0,
                "monthly_positive_ratio": None}
    mon = ev.assign(_net=net).assign(mon=lambda x: x["date"].astype(str).str[:7]) \
            .groupby("mon")["_net"].mean()
    return {
        "mean": round(float(net.mean()), 6),
        "median": round(float(np.median(net)), 6),
        "positive_ratio": round(float((net > 0).mean()), 4),
        "n": int(len(net)),
        "monthly_positive_ratio": round(float((mon > 0).mean()), 4) if len(mon) else None,
        "monthly_mean_min": round(float(mon.min()), 6) if len(mon) else None,
        "monthly_mean_max": round(float(mon.max()), 6) if len(mon) else None,
    }


def _metrics(pred: np.ndarray, va: pd.DataFrame, seed: int) -> dict:
    d = va.copy()
    d["_p"] = pred
    ndcg, top5_ex, topq_ex, ic, ic_neu, buckets = [], [], [], [], [], [[] for _ in range(5)]
    trade_net, cap_pick, ev_cov, cen_cov = [], [], [], []
    monthly = {}
    for g in _daily_groups(d):
        if len(g) < ab.MIN_GROUP_FOR_TOPK:
            continue
        p = g["_p"].to_numpy()
        y = g["eval_energy"].to_numpy()
        ndcg.append(float(_ndcg_at_k(p, y)))
        top5 = np.argsort(-p)[:ab.MIN_GROUP_FOR_TOPK]
        pool_mean = float(y.mean())
        top5_ex.append(float(y[top5].mean() - pool_mean))
        k = max(ab.MIN_GROUP_FOR_TOPK, int(len(g) * TOPQ))
        topq = np.argsort(-p)[:k]
        topq_ex.append(float(y[topq].mean() - pool_mean))
        if np.std(p) > 0 and np.std(y) > 0:
            ic.append(float(pd.Series(p).corr(pd.Series(y), method="spearman")))
        cap = g[CAP_COL].to_numpy(dtype=float)
        if np.isfinite(cap).all() and np.std(cap) > 0:
            pn = p - np.polyval(np.polyfit(cap, p, 1), cap)
            yn = y - np.polyval(np.polyfit(cap, y, 1), cap)
            if np.std(pn) > 0 and np.std(yn) > 0:
                ic_neu.append(float(pd.Series(pn).corr(pd.Series(yn), method="spearman")))
        q = pd.qcut(pd.Series(p).rank(method="first"), 5, labels=False, duplicates="drop")
        for b in range(5):
            m = (q == b).to_numpy()
            if m.any():
                buckets[b].append(float(y[m].mean()))
        # 可执行性：Top5 逐笔
        sub = g.iloc[top5]
        net = sub["event_return"].to_numpy(dtype=float) - (BUY_COST + SELL_COST)
        fin = np.isfinite(net)
        trade_net.extend(net[fin].tolist())
        cap_pick.append(float(sub[CAP_COL].mean()))
        ev_cov.append(float((sub["can_enter"].to_numpy() == 1).mean()))
        cen_cov.append(float(((sub["can_enter"].to_numpy() == 1)
                              & (sub["event_observed"].to_numpy() == 0)).mean()))
        mon = str(g["date"].iloc[0])[:7]
        if fin.any():
            monthly.setdefault(mon, []).extend(net[fin].tolist())

    def stat(a):
        a = np.asarray([x for x in a if np.isfinite(x)], dtype=float)
        if len(a) == 0:
            return {"mean": None, "sd": None, "n": 0}
        return {"mean": round(float(a.mean()), 6),
                "sd": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 6),
                "n": int(len(a))}

    tr = np.asarray(trade_net, dtype=float)
    mon_mean = {m: round(float(np.mean(v)), 6) for m, v in sorted(monthly.items())}
    mon_vals = np.asarray(list(mon_mean.values()), dtype=float)
    pos_months = int((mon_vals > 0).sum()) if len(mon_vals) else 0
    tot = float(mon_vals.sum()) if len(mon_vals) else 0.0
    max_share = (float(mon_vals.max() / tot) if tot > 0 and len(mon_vals) else None)
    ic_arr = np.asarray([x for x in ic if np.isfinite(x)], dtype=float)
    ic_neu_arr = np.asarray([x for x in ic_neu if np.isfinite(x)], dtype=float)
    return {
        "ndcg@5": stat(ndcg),
        "top5_excess": stat(top5_ex),
        "top5_topq_excess": stat(topq_ex),
        "rank_ic": stat(ic),
        "rank_ic_mkt_neutral": stat(ic_neu),
        "icir": round(float(ic_arr.mean() / ic_arr.std(ddof=1)), 4)
        if len(ic_arr) > 1 and ic_arr.std(ddof=1) > 0 else None,
        "ic_pos_ratio": round(float((ic_arr > 0).mean()), 4) if len(ic_arr) else None,
        "bucket_eval_energy": [stat(b) for b in buckets],
        "trade_net_excess": {
            "mean": round(float(tr.mean()), 6) if len(tr) else None,
            "median": round(float(np.median(tr)), 6) if len(tr) else None,
            "positive_ratio": round(float((tr > 0).mean()), 4) if len(tr) else None,
            "n": int(len(tr)),
        },
        "top5_event_coverage": stat(ev_cov),
        "top5_censored_ratio": stat(cen_cov),
        "top5_cap_percentile": stat(cap_pick),
        "monthly_net_excess": mon_mean,
        "monthly_positive_ratio": round(pos_months / len(mon_vals), 4) if len(mon_vals) else None,
        "month_max_share": round(max_share, 4) if max_share is not None else None,
        "pool_baseline": _pool_baseline(va),
    }


def _ndcg_at_k(pred: np.ndarray, true: np.ndarray, k: int = 5) -> float:
    order = np.argsort(-pred)[:k]
    rel = pd.Series(true).rank(pct=True).to_numpy()[order]
    gains = 2 ** rel - 1
    disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
    dcg = float((gains * disc).sum())
    ideal = np.sort(2 ** pd.Series(true).rank(pct=True).to_numpy() - 1)[::-1][:k]
    idcg = float((ideal * disc[:len(ideal)]).sum())
    return dcg / idcg if idcg > 0 else np.nan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="ridge,lightgbm,mlp3")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    args = ap.parse_args()
    seeds = args.seeds or list(ab.SEEDS)

    m33 = _load33()
    gc = m33.group_columns()
    cols = sum((gc[g] for g in ab.GROUPS), [])
    assert CAP_COL in cols, f"{CAP_COL} 不在 POOL 列中"

    years_train = list(range(2009, 2023))
    years_eval = [2023, 2024]
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "label_version": "v2", "cols": len(cols),
           "cost": {"buy": BUY_COST, "sell": SELL_COST},
           "arms": {}}
    t0 = time.time()
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        arm_out = {"seeds": {}, "random_ndcg": {}, "cap_only_ndcg": {}}
        for seed in seeds:
            tr_rank = m33.load_panel(years_train, cols, sample=True, seed=seed,
                                     split_end=ab.SPLIT["train_end"], pool="rank")
            tr_all = m33.load_panel(years_train, cols, sample=True, seed=seed,
                                    split_end=ab.SPLIT["train_end"], pool="all")
            va = m33.load_panel(years_eval, cols, sample=False, seed=seed,
                                split_end=ab.SPLIT["val_end"], pool="all")
            pred = m33.fit_predict(tr_rank, tr_all, va, cols, arm, seed=seed)
            m = _metrics(np.asarray(pred), va, seed)
            m["random_ndcg@5"] = round(_random_ndcg(va, seed), 6)
            # 市值单列基线
            cap_only = _metrics(va[CAP_COL].to_numpy(dtype=float), va, seed)
            m["cap_only_ndcg@5"] = cap_only["ndcg@5"]
            m["cap_only_top5_excess"] = cap_only["top5_excess"]
            m["cap_only_top5_cap_percentile"] = cap_only["top5_cap_percentile"]
            pb = m["pool_baseline"]
            tn = m["trade_net_excess"]
            m["trade_net_edge_vs_pool"] = (round(tn["mean"] - pb["mean"], 6)
                                           if tn["mean"] is not None and pb["mean"] is not None
                                           else None)
            arm_out["seeds"][str(seed)] = m
            arm_out["random_ndcg"][str(seed)] = m["random_ndcg@5"]
            arm_out["cap_only_ndcg"][str(seed)] = cap_only["ndcg@5"]
            LOG.info("%s seed=%d ndcg=%s random=%s top5_ex=%s net=%s",
                     arm, seed, m["ndcg@5"]["mean"], m["random_ndcg@5"],
                     m["top5_excess"]["mean"], m["trade_net_excess"]["mean"])
        out["arms"][arm] = arm_out
    out["seconds"] = round(time.time() - t0, 1)
    (cfg.META_DIR / "stage1_v2_metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# Stage 1 v2 三层评估口径（A1）", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s　列数：{out['cols']}", "",
         "| 臂 | 种子 | NDCG@5 | 随机基线 | 市值单列 | Top5超额 | 扣成本净超额 | 池基线净超额 | 选择增量 | 净超额胜率 | 月度胜率 | 池基线月胜率 | 最大月占比 | Top5市值分位 | 市值中性化IC |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, ao in out["arms"].items():
        for s, m in ao["seeds"].items():
            tn = m["trade_net_excess"]
            pb = m["pool_baseline"]
            L.append(f"| {arm} | {s} | {m['ndcg@5']['mean']} | {m['random_ndcg@5']} | "
                     f"{m['cap_only_ndcg@5']['mean']} | {m['top5_excess']['mean']} | "
                     f"{tn['mean']} | {pb['mean']} | {m['trade_net_edge_vs_pool']} | "
                     f"{tn['positive_ratio']} | {m['monthly_positive_ratio']} | "
                     f"{pb['monthly_positive_ratio']} | "
                     f"{m['month_max_share']} | {m['top5_cap_percentile']['mean']} | "
                     f"{m['rank_ic_mkt_neutral']['mean']} |")
    (cfg.LOGS_DIR / "stage1_v2_metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
