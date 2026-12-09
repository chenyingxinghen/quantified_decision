"""LGBM 的种子稳定性（回答"Transformer 的 2 seed 离散 vs LGBM 是否更稳"）。

口径与 `scripts/exp/feature_screening.py` 一致：
- 同一 Train/Val 切分（train ≤ 2022-09-30，val 2023-01-01~2024-10-08）；
- 同一特征集（默认读 `feature_screening_rank.json` 的 chosen 列表）；
- LightGBM 参数与筛选探针相同（含 bagging/feature_fraction 的随机性，故换 seed 是真随机）；
- 指标：逐日 NDCG@5、Spearman IC；稳定性：跨 seed 的逐日 Top5 Jaccard、预测 Spearman 相关。

用法：
    export QUANTIFIED_DATA_DIR="$(pwd -W)/data/development"
    python scripts/exp/lgbm_seed_stability.py --task rank --seeds 7 27 42 101 2026
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import config.models as mcfg
from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, load_rank_panel, rank_pool_columns
from core.models import NormStats
from scripts.exp.feature_screening import eval_val
from scripts.models.common import date_masks, feature_selection, write_report


def _fit(Xtr, ytr, Xva, seed: int) -> np.ndarray:
    import lightgbm as lgb
    params = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 31,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "min_data_in_leaf": 100, "lambda_l2": 1.0, "verbose": -1,
              "seed": seed, "bagging_seed": seed + 1, "feature_fraction_seed": seed + 2,
              "data_random_seed": seed + 3, "num_threads": 0}
    booster = lgb.train(params, lgb.Dataset(Xtr, label=ytr), num_boost_round=400)
    return booster.predict(Xva)


def _topk_sets(dates: np.ndarray, p: np.ndarray, k: int = 5) -> dict[str, set[str]]:
    df = pd.DataFrame({"d": dates, "p": p})
    out = {}
    for d, g in df.groupby("d", sort=False):
        idx = np.argsort(-g["p"].to_numpy(), kind="stable")[:k]
        out[d] = set(g.index[idx].tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="rank", choices=["rank", "industry"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 27, 42, 101, 2026])
    ap.add_argument("--rounds", type=int, default=400)
    args = ap.parse_args()

    t0 = time.time()
    chosen = (feature_selection(args.task) or {}).get("features")
    if args.task == "rank":
        base = rank_pool_columns()
        panel = load_rank_panel(range(2009, 2025), feature_cols=base, only_events=True,
                                extra_cols=RANK_EXTRA_COLS)
        feat = chosen or (base + RANK_EXTRA_COLS)
        label = "energy_label"
    else:
        from scripts.models.train_industry import build_dataset
        panel, cols, _ = build_dataset(5, feature_set="extra")
        feat = chosen or cols
        label = "label"
    feat = [c for c in feat if c in panel.columns]
    panel = panel[np.isfinite(panel[label])].reset_index(drop=True)
    m = date_masks(panel["date"])
    df = panel[m["train"] | m["val"]].reset_index(drop=True)
    masks = date_masks(df["date"])
    tr, va = masks["train"], masks["val"]

    norm = NormStats.fit(df.loc[tr, feat].to_numpy(dtype=float))
    Xtr = norm.transform(df.loc[tr, feat].to_numpy(dtype=float))
    Xva = norm.transform(df.loc[va, feat].to_numpy(dtype=float))
    ytr = df.loc[tr, label].to_numpy(dtype=float)
    yva = df.loc[va, label].to_numpy(dtype=float)
    dva = df.loc[va, "date"].astype(str).to_numpy()
    print(f"[{args.task}] rows={len(df)} feats={len(feat)} seeds={args.seeds}", flush=True)

    preds, rows = {}, {}
    for seed in args.seeds:
        t1 = time.time()
        p = _fit(Xtr, ytr, Xva, seed)
        preds[seed] = p
        met = eval_val(dva, p, yva)
        met["seconds"] = round(time.time() - t1, 1)
        rows[str(seed)] = met
        print(f"seed={seed:>4} NDCG={met['ndcg5']:.4f} IC={met['ic']:.4f} "
              f"top5={met['top5']:+.4f} bottom20={met['bottom20']:+.4f} ({met['seconds']}s)",
              flush=True)

    topk = {s: _topk_sets(dva, p) for s, p in preds.items()}
    pairs = list(combinations(args.seeds, 2))
    jac = {}
    for a, b in pairs:
        vals = []
        for d in topk[a]:
            union = topk[a][d] | topk[b][d]
            vals.append(len(topk[a][d] & topk[b][d]) / len(union) if union else np.nan)
        jac[f"{a}-{b}"] = float(np.nanmean(vals))
    pred_corr = {}
    for a, b in pairs:
        pred_corr[f"{a}-{b}"] = float(np.corrcoef(rankdata(preds[a]), rankdata(preds[b]))[0, 1])

    nd = np.array([rows[str(s)]["ndcg5"] for s in args.seeds])
    ic = np.array([rows[str(s)]["ic"] for s in args.seeds])
    payload = {"task": args.task, "features": len(feat), "seeds": args.seeds,
               "rounds": args.rounds, "per_seed": rows,
               "ndcg_mean": float(nd.mean()), "ndcg_std": float(nd.std(ddof=0)),
               "ndcg_range": float(nd.max() - nd.min()),
               "ic_mean": float(ic.mean()), "ic_std": float(ic.std(ddof=0)),
               "ic_range": float(ic.max() - ic.min()),
               "top5_jaccard": jac, "pred_spearman": pred_corr,
               "seconds": round(time.time() - t0, 1)}
    write_report(f"seed_stability_{args.task}_lgbm", payload)
    print(json.dumps({k: payload[k] for k in ("ndcg_mean", "ndcg_std", "ndcg_range",
                                              "ic_mean", "ic_std", "ic_range")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
