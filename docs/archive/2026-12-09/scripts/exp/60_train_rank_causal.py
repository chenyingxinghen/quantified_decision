"""A 路：用 labels_causal 的 energy 目标重训 rank_gbdt（与生产模型完全隔离）。

与 `scripts/models/train_rank_gbdt.py` 的差别**只有面板来源和产物名**：
- 事件池 = labels_causal（因果入场 + R1/R2/TRAIL 出场），不是旧前视池；
- 目标 = 因果标签的 energy_raw = (event_return_resid / hold_days) · path_eff；
- 模型名 = rank_gbdt_causal，绝不覆盖生产 rank_gbdt。

超参、特征集（chosen）、切分、lambdarank 分组全部沿用，不调参 —— 这是预注册的单次对照。

产出：artifacts/models/rank_gbdt_causal/{seed}/ + _meta/rank_gbdt_causal_train.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import lightgbm as lgb

from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, rank_pool_columns, _read_features, _read_factor_panel
from core.eval.holding import event_hold_metrics
from core.models import NormStats
from core.models.artifact import save_lgbm
from scripts.models.common import DEV_YEARS, date_masks, resolve_features, preflight

MODEL = "rank_gbdt_causal"
CAUSAL_DIR = cfg.LABELS_CAUSAL_DIR
EV_COLS = ["date", "code", "can_enter", "event_observed", "is_censored",
           "event_return", "event_return_resid", "hold_days", "path_eff", "exit_reason"]


def build_frame(years, feature_cols, extra_cols):
    frames = []
    extra_set = set(extra_cols or [])
    base_cols = [c for c in feature_cols if c not in extra_set]
    for y in years:
        f = _read_features(y, base_cols)
        lab = pd.read_parquet(CAUSAL_DIR / f"labels_causal_{y}.parquet", columns=EV_COLS)
        lab["date"] = lab["date"].astype(str)
        lab["code"] = lab["code"].astype(str)
        lab = lab[(lab["event_observed"] == 1) & (lab["is_censored"] == 0)]
        ok = ((lab["hold_days"].fillna(0) > 0) & np.isfinite(lab["event_return_resid"])
              & np.isfinite(lab["path_eff"]))
        lab["energy_raw"] = np.where(
            ok, (lab["event_return_resid"] / lab["hold_days"]) * lab["path_eff"], np.nan)
        lab = lab[np.isfinite(lab["energy_raw"])]
        m = f.merge(lab, on=["date", "code"], how="inner")
        if extra_cols:
            m = m.merge(_read_factor_panel(y, extra_cols), on=["date", "code"], how="inner")
        frames.append(m)
    return pd.concat(frames, ignore_index=True).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 27])
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--feature-set", choices=["base", "extra", "chosen"], default="chosen")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.model_name = MODEL
    a.label = "energy_raw"
    a.max_rows = 0
    years = a.years or list(DEV_YEARS)
    base = rank_pool_columns()
    feat = resolve_features(a, MODEL, base, RANK_EXTRA_COLS)
    t0 = time.time()
    # 与生产脚本一致：chosen 集本身含 24 个 extra 因子，面板必须始终 merge factor 表
    panel = build_frame(years, feat, RANK_EXTRA_COLS)
    panel["date"] = panel["date"].astype(str)
    print(f"因果事件样本 {len(panel)} 行，特征 {len(feat)} 列", flush=True)

    masks = date_masks(panel["date"])
    tr, va = masks["train"], masks["val"]
    norm = NormStats.fit(panel.loc[tr, feat].to_numpy(float))
    Xtr = norm.transform(panel.loc[tr, feat].to_numpy(float))
    Xva = norm.transform(panel.loc[va, feat].to_numpy(float))
    ytr = panel.loc[tr, "energy_raw"].to_numpy(float)
    dtr = panel.loc[tr, "date"].to_numpy()
    va_df = panel.loc[va].reset_index(drop=True)
    order = np.argsort(dtr, kind="stable")
    uniq, counts = np.unique(dtr[order], return_counts=True)
    rel = pd.Series(ytr).groupby(pd.Series(dtr)).rank(pct=True).to_numpy()
    rel_int = np.minimum((rel * 5).astype(int), 4).clip(0)[order]
    ds = lgb.Dataset(Xtr[order], label=rel_int, group=counts)
    params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [5],
              "lambdarank_truncation_level": 30, "learning_rate": 0.03,
              "num_leaves": 15, "min_data_in_leaf": 200, "feature_fraction": 0.6,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "verbose": -1, "num_threads": 0}

    reports = {}
    for seed in a.seeds:
        t1 = time.time()
        p = dict(params, seed=seed, bagging_seed=seed + 1, feature_fraction_seed=seed + 2)
        booster = lgb.train(p, ds, num_boost_round=a.rounds)
        pred = booster.predict(Xva)
        ev = event_hold_metrics(va_df, pred)
        rep = {"event": {k: (round(v, 6) if isinstance(v, float) else v)
                         for k, v in ev.items()},
               "seconds": round(time.time() - t1, 1)}
        reports[str(seed)] = rep
        print(f"seed={seed} net={ev['net_per_trade']:+.5f} "
              f"excess={ev['excess_vs_universe']:+.5f} hit={ev['hit_rate']:.3f}", flush=True)
        if not a.smoke:
            save_lgbm(booster, MODEL, seed, feat, norm, rep,
                      {"ruler": "causal", "label": "energy_raw",
                       "feature_set": a.feature_set, "rounds": a.rounds,
                       "rows": {"train": int(tr.sum()), "val": int(va.sum())}})
    out = {"stage": "D-causal", "ruler": "causal", "label": "energy_raw",
           "features": feat, "feature_set": a.feature_set, "rounds": a.rounds,
           "rows": {"train": int(tr.sum()), "val": int(va.sum())},
           "seeds": reports, "elapsed_s": round(time.time() - t0, 1)}
    p = cfg.META_DIR / f"{MODEL}_train.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"-> {p}")
    return


if __name__ == "__main__":
    main()
