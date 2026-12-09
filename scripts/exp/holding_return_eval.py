"""用**持有收益**（不是 NDCG/IC）对照 LGBM 与 Transformer。

口径：
- 同一 Train/Val 切分（train ≤ 2022-09-30，val 2023-01-01~2024-10-08）；
- 同一特征集（`feature_screening_rank.json` 的 chosen，64 列）；
- 每日在**可交易事件样本**里按模型分数取 Top5，等权持 5 日：单笔收益 = mean(fwd5) − 成本；
  成本取项目定案 round-trip 0.0008 + 0.0013 = 0.0021（01 §3.3 / 02 §2.3-21）；
- 同时报"相对当日合格池等权"的超额（剥掉市场 beta），以及命中率（fwd5>0 占比）；
- 多 seed 报均值/极差；另报跨模型 Top5 的逐日 Jaccard。

用法：
    export QUANTIFIED_DATA_DIR="$(pwd -W)/data/development"
    python scripts/exp/holding_return_eval.py --models lgbm
    python scripts/exp/holding_return_eval.py --models transformer --device cuda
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

import config.models as mcfg
from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, load_rank_panel, rank_pool_columns
from core.models import NormStats, build_model
from core.models.trainer import fit_model, predict
from scripts.models.common import TrainSpec, date_masks, feature_selection, write_report

COST_RT = cfg.BUY_COST + cfg.SELL_COST      # 0.0021
TOP_K = 5


def load_panel() -> tuple[pd.DataFrame, list[str]]:
    base = rank_pool_columns()
    panel = load_rank_panel(range(2009, 2025), feature_cols=base, only_events=True,
                            extra_cols=RANK_EXTRA_COLS)
    feat = [c for c in (feature_selection("rank").get("features") or base + RANK_EXTRA_COLS)
            if c in panel.columns]
    panel = panel[np.isfinite(panel["energy_label"])].reset_index(drop=True)
    return panel, feat


def fit_lgbm(Xtr, ytr, Xva, seed: int) -> np.ndarray:
    import lightgbm as lgb
    params = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 31,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
              "min_data_in_leaf": 100, "lambda_l2": 1.0, "verbose": -1,
              "seed": seed, "bagging_seed": seed + 1, "feature_fraction_seed": seed + 2,
              "data_random_seed": seed + 3, "num_threads": 0}
    return lgb.train(params, lgb.Dataset(Xtr, label=ytr), num_boost_round=400).predict(Xva)


def fit_transformer(Xtr, ytr, Xva, yva, dates, val_dates, seed: int) -> np.ndarray:
    import torch
    t = mcfg.TRANSFORMER
    spec = TrainSpec(epochs=t["epochs"], lr=t["lr"], weight_decay=t["weight_decay"],
                     grad_clip=t["grad_clip"], batch_size=t["batch_size"])
    model = build_model(Xtr.shape[1], seed=seed)
    fit_model(model, Xtr, ytr, spec, loss_fn=torch.nn.MSELoss(),
              X_val=Xva, y_val=yva, dates=dates, val_dates=val_dates, device=args_device)
    return predict(model, Xva)


def daily_trade(dates, pred, fwd, k: int = TOP_K) -> dict:
    """逐日 TopK 等权持 5 日的净收益与超额。"""
    df = pd.DataFrame({"d": dates, "p": pred, "f": fwd})
    df = df[np.isfinite(df["p"]) & np.isfinite(df["f"])]
    rows = []
    for d, g in df.groupby("d", sort=True):
        if len(g) < k:
            continue
        order = np.argsort(-g["p"].to_numpy(), kind="stable")
        sel = g.iloc[order[:k]]
        gross = float(sel["f"].mean())
        rows.append((d, gross, gross - COST_RT, float(g["f"].mean()), float(sel["f"].gt(0).mean())))
    r = pd.DataFrame(rows, columns=["d", "gross", "net", "univ", "hit"])
    n = len(r)
    se = float(r["net"].std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    return {"days": n, "gross_per_trade": float(r["gross"].mean()),
            "net_per_trade": float(r["net"].mean()), "net_se": se,
            "excess_vs_universe": float((r["net"] - r["univ"]).mean()),
            "hit_rate": float(r["hit"].mean()),
            "annualized_approx": float(r["net"].mean() * (244 / 5))}


def topk_sets(dates, pred, k: int = TOP_K) -> dict:
    df = pd.DataFrame({"d": dates, "p": pred}).reset_index(drop=True)
    out = {}
    for d, g in df.groupby("d", sort=False):
        idx = np.argsort(-g["p"].to_numpy(), kind="stable")[:k]
        out[d] = set(g.index[idx].tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["lgbm"], choices=["lgbm", "transformer"])
    ap.add_argument("--lgbm-seeds", nargs="*", type=int, default=[7, 27, 42, 101, 2026])
    ap.add_argument("--tf-seeds", nargs="*", type=int, default=list(mcfg.SEEDS))
    ap.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    global args_device
    args_device = args.device

    t0 = time.time()
    panel, feat = load_panel()
    m = date_masks(panel["date"])
    df = panel[m["train"] | m["val"]].reset_index(drop=True)
    masks = date_masks(df["date"])
    tr, va = masks["train"], masks["val"]
    norm = NormStats.fit(df.loc[tr, feat].to_numpy(dtype=float))
    Xtr = norm.transform(df.loc[tr, feat].to_numpy(dtype=float))
    Xva = norm.transform(df.loc[va, feat].to_numpy(dtype=float))
    ytr = df.loc[tr, "energy_label"].to_numpy(dtype=float)
    yva = df.loc[va, "energy_label"].to_numpy(dtype=float)
    dva = df.loc[va, "date"].astype(str).to_numpy()
    dtr = df.loc[tr, "date"].astype(str).to_numpy()
    fwd = df.loc[va, "fwd5"].to_numpy(dtype=float)
    print(f"rows={len(df)} feats={len(feat)} val={int(va.sum())} cost_rt={COST_RT}", flush=True)

    out = {"features": len(feat), "cost_rt": COST_RT, "top_k": TOP_K,
           "n_train": int(tr.sum()), "n_val": int(va.sum()), "models": {}}
    preds = {}
    for name in args.models:
        seeds = args.lgbm_seeds if name == "lgbm" else args.tf_seeds
        per, ps = {}, {}
        for seed in seeds:
            t1 = time.time()
            if name == "lgbm":
                p = fit_lgbm(Xtr, ytr, Xva, seed)
            else:
                p = fit_transformer(Xtr, ytr, Xva, yva, dtr, dva, seed)
            per[str(seed)] = {**daily_trade(dva, p, fwd), "seconds": round(time.time() - t1, 1)}
            ps[seed] = p
            print(f"[{name}] seed={seed} net={per[str(seed)]['net_per_trade']:+.5f} "
                  f"excess={per[str(seed)]['excess_vs_universe']:+.5f} "
                  f"hit={per[str(seed)]['hit_rate']:.3f} ({per[str(seed)]['seconds']}s)", flush=True)
        ens = np.mean([ps[s] for s in seeds], axis=0)
        per["ensemble"] = daily_trade(dva, ens, fwd)
        nets = [per[str(s)]["net_per_trade"] for s in seeds]
        exc = [per[str(s)]["excess_vs_universe"] for s in seeds]
        out["models"][name] = {"per_seed": per,
                               "net_mean": float(np.mean(nets)),
                               "net_range": float(np.max(nets) - np.min(nets)),
                               "excess_mean": float(np.mean(exc)),
                               "excess_range": float(np.max(exc) - np.min(exc))}
        preds[name] = ens
        print(f"[{name}] ensemble net={per['ensemble']['net_per_trade']:+.5f} "
              f"range={out['models'][name]['net_range']:.5f}", flush=True)

    sets = {n: topk_sets(dva, p) for n, p in preds.items()}
    jac = {}
    for a, b in combinations(sets, 2):
        vals = []
        for d in sets[a]:
            u = sets[a][d] | sets[b][d]
            vals.append(len(sets[a][d] & sets[b][d]) / len(u) if u else np.nan)
        jac[f"{a}-{b}"] = float(np.nanmean(vals))
    out["cross_model_top5_jaccard"] = jac
    out["seconds"] = round(time.time() - t0, 1)
    write_report("holding_return_rank", out)
    print(json.dumps({"models": {k: {kk: round(vv, 5) for kk, vv in v.items()
                                    if isinstance(vv, float)} for k, v in out["models"].items()},
                      "jaccard": {k: round(v, 3) for k, v in jac.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
