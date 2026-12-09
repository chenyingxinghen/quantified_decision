"""rank head：个股截面特征 → 类 α 综合分数排序。

训练前硬约束（02 §2.2-14）：energy_label 与未来收益单调，不单调直接抛错。
双尺子：NDCG@5 + 成交层逐笔期望（成交层在阶段 E 组合回测里算）；2 seed Transformer。

特征：49 列 POOL 的 `_cs` 截面分位列，来自 `data/features/features_{year}.parquet`，
由 `core.data.panels.load_rank_panel` 与 `data/samples/rank_index_{year}.parquet` join。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch

from config import models as mcfg
from core.data.io import get_logger
from core.data.panels import (RANK_EXTRA_COLS, load_event_fields, load_rank_panel,
                              rank_pool_columns)
from core.labels.energy import monotonicity_check
from core.eval.metrics import ndcg_at_k, rank_ic
from core.eval.holding import event_hold_metrics, label_sufficiency
from core.models import build_model, NormStats
from core.models.losses import huber_ndcg, relevance
from core.models.trainer import fit_model, predict
from scripts.models.common import (DEV_YEARS, SMOKE_YEARS, add_feature_set_arg, base_parser,
                                   preflight, resolve_features, write_report,
                                   date_masks, train_spec, prepare, sample_days, smoke_window)

MODEL = "rank"
TOP_K = mcfg.TASKS["rank"]["top_k"]


def _daily_ndcg(df: pd.DataFrame, k: int = TOP_K) -> float:
    v = df.groupby("date", sort=False).apply(
        lambda g: ndcg_at_k(g["p"].to_numpy(), np.exp2(relevance(torch.as_tensor(g["y"].to_numpy())).numpy()) - 1, k)
        if len(g) >= k else np.nan,
        include_groups=False)
    return float(v.mean())


def main() -> None:
    ap = base_parser(MODEL)
    add_feature_set_arg(ap)
    ap.add_argument("--label-check", action="store_true", help="仅做标签单调性检查")
    ap.add_argument("--max-rows", type=int, default=0, help="每个集合最多抽多少行（0=不抽）")
    ap.add_argument("--label", choices=["energy_raw", "energy_label"], default="energy_raw",
                    help="训练目标：energy_raw=去 clip 的 (r/L)·path_eff；energy_label=旧口径")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    args.model_name = MODEL
    logger = get_logger(MODEL, f"{MODEL}.log")
    fp = preflight(args, logger)

    years = args.years or (SMOKE_YEARS if args.smoke else DEV_YEARS)
    base_cols = rank_pool_columns()
    feat_cols = resolve_features(args, MODEL, base_cols, RANK_EXTRA_COLS)
    panel = load_rank_panel(years, feature_cols=base_cols, only_events=True,
                            extra_cols=RANK_EXTRA_COLS)
    panel = panel.merge(load_event_fields(years), on=["date", "code"], how="left")
    if args.smoke:
        panel = smoke_window(panel)
    masks = date_masks(panel["date"])
    panel = panel[masks["train"] | masks["val"]]
    logger.info("事件样本 %d 行，特征 %d 列", len(panel), len(feat_cols))

    mono = {f"fwd{h}": monotonicity_check(panel, args.label, f"fwd{h}", q=5)
            for h in (5, 10)}
    suff = label_sufficiency(panel, label_col=args.label)
    logger.info("标签单调性: %s", {k: v["direction"] for k, v in mono.items()})
    write_report(f"{MODEL}_label_check" + ("_smoke" if args.smoke else ""), {
        "features": feat_cols, "monotonicity": mono, "sufficiency": suff,
        "rows": int(len(panel)), "ruler": "event_return（持有到退出，变窗口）"})
    if args.label_check:
        return

    df, stats = prepare(panel, feat_cols, args.label)
    masks = date_masks(df["date"])
    tr, va = masks["train"], masks["val"]
    if args.smoke:
        args.max_rows = args.max_rows or 20000
    tr_df = sample_days(df[tr], args.max_rows)
    va_df = sample_days(df[va], args.max_rows)
    logger.info("train %d / val %d（抽样后 %d / %d）",
                int(tr.sum()), int(va.sum()), len(tr_df), len(va_df))

    norm = NormStats.fit(tr_df[feat_cols].to_numpy(dtype=float))
    Xtr = norm.transform(tr_df[feat_cols].to_numpy(dtype=float))
    Xva = norm.transform(va_df[feat_cols].to_numpy(dtype=float))
    ytr = tr_df[args.label].to_numpy()
    yva = va_df[args.label].to_numpy()

    reports = {}
    for seed in args.seeds:
        model = build_model(len(feat_cols), seed=seed)
        hist = fit_model(model, Xtr, ytr, train_spec(args), loss_fn=huber_ndcg,
                         X_val=Xva, y_val=yva, dates=tr_df["date"].to_numpy(),
                         val_dates=va_df["date"].to_numpy(), device=args.device)
        p = predict(model, Xva)
        tmp = pd.DataFrame({"date": va_df["date"].to_numpy(), "p": p, "y": yva})
        ev = event_hold_metrics(va_df, p)
        reports[str(seed)] = {"ndcg@5": round(_daily_ndcg(tmp), 4),
                              "rank_ic": round(rank_ic(p, yva), 4),
                              "loss_last": hist[-1] if hist else None,
                              "event": {k: (round(v, 6) if isinstance(v, float) else v)
                                        for k, v in ev.items()}}
        logger.info("seed=%d NDCG@5=%.4f IC=%.4f", seed,
                    reports[str(seed)]["ndcg@5"], reports[str(seed)]["rank_ic"])
        if not args.smoke:
            from core.models.artifact import save_transformer
            save_transformer(model, MODEL, seed, feat_cols, norm, reports[str(seed)],
                             {"fingerprint": (fp or {}).get("fingerprint_sha256"),
                              "feature_set": args.feature_set,
                              "cut": {"train_cut": masks["train_cut"], "val_cut": masks["val_cut"]},
                              "rows": {"train": int(tr.sum()), "val": int(va.sum())}})
    write_report(f"{MODEL}_train" + ("_smoke" if args.smoke else ""), {
        "stage": "B-smoke" if args.smoke else "D", "seeds": reports, "features": feat_cols, "prep": stats,
        "norm": norm.to_dict(), "label_monotonicity": mono,
        "cut": {"train_cut": masks["train_cut"], "val_cut": masks["val_cut"]},
        "loss": mcfg.TASKS[MODEL]["loss"], "feature_set": args.feature_set,
        "ruler": "event_return（Top5 等权、round-trip 成本、按持有期分层）",
        "label_sufficiency": suff, "label": args.label})


if __name__ == "__main__":
    main()
