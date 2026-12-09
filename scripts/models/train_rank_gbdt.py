"""rank 生产模型：LightGBM lambdarank（按日分组、日内 5 档相关度）。

为什么不是 Transformer（日志 41 §4.7/§4.8）：
- 同口径下 lambdarank 超额 +9.25pp、命中 80.6%，均高于 LGBM 回归（8.99pp/78.3%）
  与全部神经网（MLP 6.86pp、TabM 6.48pp、Transformer 7.2~8.3pp）；
- 训练 30 s（vs Transformer 1.2 h/2 seed），且对标签重尾与低信噪比更稳健。

口径：
- 目标 `energy_raw`（去 clip 的 (r/hold_days)·path_eff）；
- 组 = 单个交易日；相关度 = 日内分位映射到 0..4（与 `lambda_ndcg` 的 5 档一致）；
- 评价 = **事件收益尺**（`core/eval/holding.py`）+ NDCG@5 + rank IC；
- 产物 = `artifacts/models/rank_gbdt/{seed}`（model.txt + norm + metrics + manifest）。

用法：
    python scripts/models/train_rank_gbdt.py --seeds 7 27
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

import torch

import config.models as mcfg
from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, load_event_fields, load_rank_panel, rank_pool_columns
from core.eval.holding import event_hold_metrics
from core.eval.metrics import ndcg_at_k, rank_ic
from core.labels.energy import monotonicity_check
from core.models.losses import relevance
from core.models import NormStats
from core.models.artifact import save_lgbm
from scripts.models.common import (DEV_YEARS, base_parser, date_masks, feature_selection,
                                   preflight, resolve_features, sample_days, write_report)

MODEL = "rank_gbdt"
LOG = None


def _logger():
    global LOG
    if LOG is None:
        import logging
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                            datefmt="%H:%M:%S", stream=sys.stdout)
        LOG = logging.getLogger(MODEL)
    return LOG


def build_frame(args, logger) -> tuple[pd.DataFrame, list[str]]:
    base = rank_pool_columns()
    years = args.years or list(DEV_YEARS)
    panel = load_rank_panel(years, feature_cols=base, only_events=True, extra_cols=RANK_EXTRA_COLS)
    panel = panel.merge(load_event_fields(years), on=["date", "code"], how="left")
    feat = resolve_features(args, MODEL, base, RANK_EXTRA_COLS)
    panel = panel[np.isfinite(panel[args.label])].reset_index(drop=True)
    if args.max_rows:
        panel = sample_days(panel, args.max_rows)
        panel = panel.reset_index(drop=True)
    logger.info("事件样本 %d 行，特征 %d 列，标签 %s", len(panel), len(feat), args.label)
    return panel, feat


def daily_groups(dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(dates, kind="stable")
    uniq, counts = np.unique(dates[order], return_counts=True)
    return order, counts


def main() -> None:
    ap = base_parser(MODEL)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--max-rows", type=int, default=0, help="每个集合最多抽多少行（0=不抽）")
    ap.add_argument("--feature-set", choices=["base", "extra", "chosen"], default="chosen")
    ap.add_argument("--label", choices=["energy_raw", "energy_label"], default="energy_raw")
    args = ap.parse_args()
    args.model_name = MODEL
    logger = _logger()
    fp = preflight(args, logger)

    panel, feat_cols = build_frame(args, logger)
    mono = {f"fwd{h}": monotonicity_check(panel, args.label, f"fwd{h}", q=5) for h in (5, 10)}
    m = date_masks(panel["date"])
    tr, va = m["train"], m["val"]
    if args.smoke:
        tr, va = m["train"], m["val"]

    norm = NormStats.fit(panel.loc[tr, feat_cols].to_numpy(dtype=float))
    Xtr = norm.transform(panel.loc[tr, feat_cols].to_numpy(dtype=float))
    Xva = norm.transform(panel.loc[va, feat_cols].to_numpy(dtype=float))
    y_tr = panel.loc[tr, args.label].to_numpy(dtype=float)
    y_va = panel.loc[va, args.label].to_numpy(dtype=float)
    dtr = panel.loc[tr, "date"].astype(str).to_numpy()
    dva = panel.loc[va, "date"].astype(str).to_numpy()
    va_df = panel.loc[va].reset_index(drop=True)
    logger.info("train %d / val %d", int(tr.sum()), int(va.sum()))

    import lightgbm as lgb
    order, counts = daily_groups(dtr)
    rel = pd.Series(y_tr).groupby(pd.Series(dtr)).rank(pct=True).to_numpy()
    rel_int = np.minimum((rel * 5).astype(int), 4).clip(0)[order]
    ds = lgb.Dataset(Xtr[order], label=rel_int, group=counts)
    params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [5],
              "lambdarank_truncation_level": 30,
              "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 200,
              "feature_fraction": 0.6, "bagging_fraction": 0.8, "bagging_freq": 1,
              "lambda_l2": 1.0, "verbose": -1, "num_threads": 0}

    reports = {}
    for seed in args.seeds:
        t1 = time.time()
        # data_random_seed 属 Dataset 级参数，Dataset 复用后不可改；用 bagging/feature 种子区分即可
        p = dict(params, seed=seed, bagging_seed=seed + 1, feature_fraction_seed=seed + 2)
        booster = lgb.train(p, ds, num_boost_round=args.rounds)
        pred = booster.predict(Xva)
        ev = event_hold_metrics(va_df, pred)
        tmp = pd.DataFrame({"date": dva, "p": pred, "y": y_va})
        nd = float(np.mean([ndcg_at_k(g["p"].to_numpy(),
                                      np.exp2(relevance(torch.as_tensor(g["y"].to_numpy())).numpy()) - 1, 5)
                            for _, g in tmp.groupby("date") if len(g) >= 8]))
        reports[str(seed)] = {"ndcg@5": round(nd, 4), "rank_ic": round(rank_ic(pred, y_va), 4),
                              "event": {k: (round(v, 6) if isinstance(v, float) else v)
                                        for k, v in ev.items()},
                              "loss_last": None, "seconds": round(time.time() - t1, 1)}
        logger.info("seed=%d NDCG@5=%.4f IC=%.4f net=%+.5f excess=%+.5f hit=%.3f", seed,
                    reports[str(seed)]["ndcg@5"], reports[str(seed)]["rank_ic"],
                    ev["net_per_trade"], ev["excess_vs_universe"], ev["hit_rate"])
        if not args.smoke:
            save_lgbm(booster, MODEL, seed, feat_cols, norm, reports[str(seed)],
                      {"fingerprint": (fp or {}).get("fingerprint_sha256"),
                       "feature_set": args.feature_set, "label": args.label,
                       "ruler": "event_return", "rounds": args.rounds,
                       "rows": {"train": int(tr.sum()), "val": int(va.sum())}})

    write_report(f"{MODEL}_train" + ("_smoke" if args.smoke else ""), {
        "stage": "D", "features": feat_cols, "feature_set": args.feature_set, "label": args.label,
        "ruler": "event_return（Top5 等权、round-trip 成本、按持有期分层）",
        "monotonicity": mono, "seeds": reports,
        "params": {k: v for k, v in params.items() if k != "verbose"},
        "rounds": args.rounds, "rows": {"train": int(tr.sum()), "val": int(va.sum())}})
    logger.info("写出 %s", cfg.META_DIR / f"{MODEL}_train.json")


if __name__ == "__main__":
    main()
