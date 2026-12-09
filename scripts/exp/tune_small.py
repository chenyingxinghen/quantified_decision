"""小数据集上的调参与模型选型（LGBM vs Transformer，energy vs fwd5 目标）。

为什么要小数据：全量 rank 训练一次 23~82 min/seed，调参网格跑不起。这里用
2019–2021 的**按天抽样**训练集 + 2022 上半年的内层验证集做选型，最后只把胜出配置
在官方 Val（2023–2024）上验证一次，避免在 Val 上反复挑选。

口径：
- 内层：train 2019-01-01 ~ 2021-12-31（purge 60 已留出，标签窗口自动截断），
  inner-val 2022-01-01 ~ 2022-06-30；训练集按天抽样 `--day-frac`；
- 官方：train ≤ 2022-09-30（purge 60），val 2023-01-01 ~ 2024-10-08；
- 指标：NDCG@5、rank IC（对 energy_label）、持有收益 net/excess（对 fwd5，成本 0.0021）；
- 选型规则：内层以 **net_per_trade** 为主、NDCG 为副（两者同时报，冲突时以 net 为准，
  与 01 §3.3「双尺子冲突时以成交层为准」一致）。

用法：
    export QUANTIFIED_DATA_DIR="$(pwd -W)/data/development"
    python scripts/exp/tune_small.py --stage inner
    python scripts/exp/tune_small.py --stage final --device cuda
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

import config.models as mcfg
from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, load_rank_panel, rank_pool_columns
from core.models import NormStats, build_model
from core.models.trainer import fit_model, predict
from scripts.exp.feature_screening import eval_val
from scripts.exp.holding_return_eval import daily_trade
from scripts.models.common import TrainSpec, date_masks, feature_selection, write_report

LGBM_GRID = [
    {"num_leaves": lv, "min_data_in_leaf": md, "feature_fraction": ff,
     "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0}
    for lv in (7, 15, 31) for md in (200, 500) for ff in (0.6, 0.8)
]
TF_GRID = [
    {"d_model": 32, "n_layers": 1, "lr": 1e-3, "epochs": 8},
    {"d_model": 32, "n_layers": 2, "lr": 1e-3, "epochs": 8},
    {"d_model": 64, "n_layers": 1, "lr": 1e-3, "epochs": 8},
    {"d_model": 64, "n_layers": 2, "lr": 1e-3, "epochs": 8},
    {"d_model": 64, "n_layers": 2, "lr": 3e-4, "epochs": 8},
]


def _panel() -> tuple[pd.DataFrame, list[str]]:
    base = rank_pool_columns()
    p = load_rank_panel(range(2009, 2025), feature_cols=base, only_events=True,
                        extra_cols=RANK_EXTRA_COLS)
    feat = [c for c in (feature_selection("rank").get("features") or base + RANK_EXTRA_COLS)
            if c in p.columns]
    p = p[np.isfinite(p["energy_label"])].reset_index(drop=True)
    return p, feat


def _split(df: pd.DataFrame, official: bool) -> tuple[np.ndarray, np.ndarray]:
    d = df["date"].astype(str)
    if official:
        m = date_masks(d)
        return m["train"].to_numpy(), m["val"].to_numpy()
    tr = (d >= "2019-01-01") & (d <= "2021-12-31")
    va = (d >= "2022-01-01") & (d <= "2022-06-30")
    return tr.to_numpy(), va.to_numpy()


def _subsample_days(df: pd.DataFrame, mask: np.ndarray, frac: float, seed: int) -> np.ndarray:
    if frac >= 1.0:
        return mask
    days = np.sort(df.loc[mask, "date"].unique())
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(days, size=max(20, int(len(days) * frac)), replace=False))
    return mask & df["date"].isin(keep).to_numpy()


def _fit_lgbm(Xtr, ytr, Xva, cfg_: dict, seed: int, rounds: int) -> np.ndarray:
    import lightgbm as lgb
    params = {"objective": "regression", "learning_rate": 0.03, "verbose": -1,
              "seed": seed, "bagging_seed": seed + 1, "feature_fraction_seed": seed + 2,
              "data_random_seed": seed + 3, "num_threads": 0, **cfg_}
    return lgb.train(params, lgb.Dataset(Xtr, label=ytr), num_boost_round=rounds).predict(Xva)


def _fit_tf(Xtr, ytr, Xva, yva, dtr, dva, cfg_: dict, seed: int, device: str) -> np.ndarray:
    import torch
    model = build_model(Xtr.shape[1], seed=seed, task="regression",
                        d_model=cfg_["d_model"], n_layers=cfg_["n_layers"],
                        dim_feedforward=cfg_["d_model"] * 2, dropout=0.1)
    spec = TrainSpec(epochs=cfg_["epochs"], lr=cfg_["lr"], weight_decay=1e-4,
                     grad_clip=5.0, batch_size=512)
    fit_model(model, Xtr, ytr, spec, loss_fn=torch.nn.MSELoss(), X_val=Xva, y_val=yva,
              dates=dtr, val_dates=dva, device=device)
    return predict(model, Xva)


def _metrics(dva, pred, y_energy, fwd) -> dict:
    m = eval_val(dva, pred, y_energy)
    m.update({f"hold_{k}": v for k, v in daily_trade(dva, pred, fwd).items()})
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["inner", "final"], default="inner")
    ap.add_argument("--day-frac", type=float, default=0.35, help="内层训练集按天抽样比例")
    ap.add_argument("--lgbm-rounds", type=int, default=300)
    ap.add_argument("--seeds", nargs="*", type=int, default=[7])
    ap.add_argument("--models", nargs="*", default=["lgbm", "transformer"])
    ap.add_argument("--targets", nargs="*", default=["energy", "fwd5"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tf-target", choices=["energy", "fwd5"], default="energy")
    ap.add_argument("--best", default="", help="final 阶段要验证的内层胜出配置名")
    args = ap.parse_args()

    t0 = time.time()
    panel, feat = _panel()
    official = args.stage == "final"
    tr_m, va_m = _split(panel, official)
    if not official:
        tr_used = _subsample_days(panel, tr_m, args.day_frac, seed=7)
    else:
        tr_used = tr_m
    df_tr, df_va = panel[tr_used], panel[va_m]
    print(f"[{args.stage}] train={len(df_tr)} val={len(df_va)} feats={len(feat)} "
          f"days_train={df_tr['date'].nunique()} days_val={df_va['date'].nunique()}", flush=True)

    norm = NormStats.fit(df_tr[feat].to_numpy(float))
    Xtr = norm.transform(df_tr[feat].to_numpy(float))
    Xva = norm.transform(df_va[feat].to_numpy(float))
    y_energy_tr = df_tr["energy_label"].to_numpy(float)
    y_fwd_tr = df_tr["fwd5"].fillna(0.0).to_numpy(float)
    y_energy_va = df_va["energy_label"].to_numpy(float)
    y_fwd_va = df_va["fwd5"].fillna(0.0).to_numpy(float)
    dva = df_va["date"].astype(str).to_numpy()
    fwd_va = df_va["fwd5"].to_numpy(float)
    dtr = df_tr["date"].astype(str).to_numpy()

    # 基线：单列动量
    mom = df_va["skip1_mom20_cs"].to_numpy(float)
    base_mom = _metrics(dva, mom, y_energy_va, fwd_va)
    print(f"baseline momentum: NDCG={base_mom['ndcg5']:.4f} net={base_mom['hold_net_per_trade']:+.5f} "
          f"excess={base_mom['hold_excess_vs_universe']:+.5f}", flush=True)

    out = {"stage": args.stage, "train": int(len(df_tr)), "val": int(len(df_va)),
           "day_frac": args.day_frac, "features": len(feat),
           "momentum_baseline": base_mom, "results": {}}

    if args.stage == "inner":
        if "lgbm" in args.models:
            for i, g in enumerate(LGBM_GRID):
                for target, ytr in (("energy", y_energy_tr),):
                    name = f"lgbm_{i}_lv{g['num_leaves']}_md{g['min_data_in_leaf']}_ff{g['feature_fraction']}_{target}"
                    t1 = time.time()
                    pred = _fit_lgbm(Xtr, ytr, Xva, g, args.seeds[0], args.lgbm_rounds)
                    met = _metrics(dva, pred, y_energy_va, fwd_va)
                    met["seconds"] = round(time.time() - t1, 1)
                    out["results"][name] = {"config": g, "target": target, **met}
                    print(f"{name:48s} NDCG={met['ndcg5']:.4f} net={met['hold_net_per_trade']:+.5f} "
                          f"excess={met['hold_excess_vs_universe']:+.5f} ({met['seconds']}s)", flush=True)
            # 目标函数对照：同一配置下训练 fwd5
            g0 = LGBM_GRID[4]
            name = f"lgbm_targetfwd5_lv{g0['num_leaves']}_md{g0['min_data_in_leaf']}"
            t1 = time.time()
            pred = _fit_lgbm(Xtr, y_fwd_tr, Xva, g0, args.seeds[0], args.lgbm_rounds)
            met = _metrics(dva, pred, y_energy_va, fwd_va)
            met["seconds"] = round(time.time() - t1, 1)
            out["results"][name] = {"config": g0, "target": "fwd5", **met}
            print(f"{name:48s} NDCG={met['ndcg5']:.4f} net={met['hold_net_per_trade']:+.5f} "
                  f"excess={met['hold_excess_vs_universe']:+.5f} ({met['seconds']}s)", flush=True)
        if "transformer" in args.models:
            for i, g in enumerate(TF_GRID):
                name = f"tf_{i}_d{g['d_model']}_l{g['n_layers']}_lr{g['lr']}"
                t1 = time.time()
                tf_y, tf_yv = ((y_energy_tr, y_energy_va) if args.tf_target == "energy"
                               else (y_fwd_tr, y_fwd_va))
                pred = _fit_tf(Xtr, tf_y, Xva, tf_yv, dtr, dva, g, args.seeds[0], args.device)
                met = _metrics(dva, pred, y_energy_va, fwd_va)
                met["seconds"] = round(time.time() - t1, 1)
                out["results"][name] = {"config": g, "target": "energy", **met}
                print(f"{name:48s} NDCG={met['ndcg5']:.4f} net={met['hold_net_per_trade']:+.5f} "
                      f"excess={met['hold_excess_vs_universe']:+.5f} ({met['seconds']}s)", flush=True)

        ranked = sorted(out["results"].items(), key=lambda kv: kv[1]["hold_net_per_trade"], reverse=True)
        out["best_inner"] = {"name": ranked[0][0], "net": ranked[0][1]["hold_net_per_trade"],
                             "ndcg": ranked[0][1]["ndcg5"], "config": ranked[0][1]["config"]}
        write_report("tune_small_inner", out)
        print("BEST", json.dumps(out["best_inner"], ensure_ascii=False))
        return

    # final：只验证内层胜出配置（+ 动量基线），不再挑选
    inner = json.loads((cfg.META_DIR / "tune_small_inner.json").read_text(encoding="utf-8"))
    best = inner["best_inner"]
    cfg_ = best["config"]
    ytr = y_energy_tr
    pred = (_fit_lgbm(Xtr, ytr, Xva, {k: v for k, v in cfg_.items()
                                      if k in ("num_leaves", "min_data_in_leaf", "feature_fraction",
                                               "bagging_fraction", "bagging_freq", "lambda_l2")},
                      args.seeds[0], args.lgbm_rounds)
            if best["name"].startswith("lgbm") else
            _fit_tf(Xtr, ytr, Xva, y_energy_va, dtr, dva, cfg_, args.seeds[0], args.device))
    met = _metrics(dva, pred, y_energy_va, fwd_va)
    out["best"] = {"name": best["name"], "config": cfg_, **met}
    write_report("tune_small_final", out)
    print(f"FINAL best={best['name']} NDCG={met['ndcg5']:.4f} net={met['hold_net_per_trade']:+.5f} "
          f"excess={met['hold_excess_vs_universe']:+.5f} vs momentum net={base_mom['hold_net_per_trade']:+.5f}")


if __name__ == "__main__":
    main()
