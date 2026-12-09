"""训练 rank 的 LGBM 候选并落盘产物（与 Transformer 对照用）。

产物：artifacts/models/rank_lgbm/... （model.txt + norm.json + metrics + manifest）
用法：python scripts/experiments/fit_lgbm_artifact.py --seeds 7 27
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, load_event_fields, load_rank_panel, rank_pool_columns
from core.models import NormStats
from core.models.artifact import save_lgbm
from scripts.models.common import date_masks, feature_selection
from scripts.experiments.feature_screening import eval_val
from scripts.experiments.holding_return_eval import fit_lgbm, daily_trade

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", nargs="*", type=int, default=[7, 27])
ap.add_argument("--rounds", type=int, default=400)
args = ap.parse_args()

t0 = time.time()
base = rank_pool_columns()
panel = load_rank_panel(range(2009, 2025), feature_cols=base, only_events=True,
                        extra_cols=RANK_EXTRA_COLS)
feat = [c for c in (feature_selection("rank").get("features") or base + RANK_EXTRA_COLS)
        if c in panel.columns]
panel = panel.merge(load_event_fields(range(2009, 2025)), on=["date", "code"], how="left")
panel = panel[np.isfinite(panel["energy_raw"])].reset_index(drop=True)
m = date_masks(panel["date"]); df = panel[m["train"] | m["val"]].reset_index(drop=True)
masks = date_masks(df["date"]); tr, va = masks["train"], masks["val"]
Xtr_raw = df.loc[tr, feat].to_numpy(float); Xva_raw = df.loc[va, feat].to_numpy(float)
norm = NormStats.fit(Xtr_raw)
Xtr, Xva = norm.transform(Xtr_raw), norm.transform(Xva_raw)
ytr = df.loc[tr, "energy_raw"].to_numpy(float)
yva = df.loc[va, "energy_raw"].to_numpy(float)
dva = df.loc[va, "date"].astype(str).to_numpy(); fwd = df.loc[va, "fwd5"].to_numpy(float)
print(f"rows={len(df)} feats={len(feat)} val={int(va.sum())}", flush=True)

import lightgbm as lgb
params = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 31,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "min_data_in_leaf": 100, "lambda_l2": 1.0, "verbose": -1, "num_threads": 0}
for seed in args.seeds:
    p = dict(params, seed=seed, bagging_seed=seed + 1,
             feature_fraction_seed=seed + 2, data_random_seed=seed + 3)
    booster = lgb.train(p, lgb.Dataset(Xtr, label=ytr), num_boost_round=args.rounds)
    pred = booster.predict(Xva)
    met = eval_val(dva, pred, yva)
    met.update(daily_trade(dva, pred, fwd))
    d = save_lgbm(booster, "rank_lgbm", seed, feat, norm, met,
                  {"fingerprint": None, "feature_set": "chosen", "label": "energy_raw",
                   "rows": {"train": int(tr.sum()), "val": int(va.sum())},
                   "rounds": args.rounds, "cost_rt": 0.0021})
    print(f"seed={seed} NDCG={met['ndcg5']:.4f} IC={met['ic']:.4f} "
          f"net={met['net_per_trade']:+.5f} -> {d}", flush=True)
