"""market head：市场级时序特征 → 有效日频赚钱效应。

阶段 C（--mode check）：Train 拟合 Ridge → Val 上 Spearman + 随机零假设；
未通过则不建该模型（退回固定中性仓位）。
阶段 D（--mode train）：2 seed Transformer，Val 早停。

标签口径（01 §3.1）：`upper_tail` = 全池有效事件 energy_label 的上尾（>80 分位）均值。
设计允许 positive_share / upper_tail 二选一并在 Val 定死；日志 39 的预注册对照显示
upper_tail 的分块置换 p=0.002、Top 五分位超额 +11.8pp，positive_share 卡在 0.05 边缘，
故定死 upper_tail。目标到 [0,1] 的仿射映射只用**训练期** min/max，不用全样本。
**不得用指数收益**（那是 beta 择时，H4b 已证伪）。
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import models as mcfg
from config import pipeline as cfg
from core.data.calendar import trading_calendar
from core.data.io import get_logger
from core.data.panels import load_market_panel, load_market_labels
from core.labels.market import market_playability, market_playability_stats
from core.eval.metrics import rank_ic
from core.eval.null import random_null, block_null
from core.models import build_model, NormStats
from core.models.trainer import fit_model, predict
from scripts.models.common import (DEV_YEARS, SMOKE_YEARS, add_feature_set_arg, base_parser,
                                   preflight, resolve_features, write_report,
                                   date_masks, train_spec, prepare, smoke_window, require_stage_c, stage_c_binding)

MODEL = "market"
NON_FEATURES = ("date", "is_macro_stale")
LABEL_MODE = mcfg.TASKS["market"]["label_mode"]


def build_dataset(years: list[int] | None,
                  feature_set: str = "extra") -> tuple[pd.DataFrame, list[str], dict]:
    panel = load_market_panel(cfg.SPLIT["val_end"])
    lab = load_market_labels(years or DEV_YEARS)
    lab = lab[lab["is_censored"] == 0]
    y = market_playability(lab[["date", "energy_label"]], mode=LABEL_MODE)
    all_cols = [c for c in panel.columns if c not in NON_FEATURES]
    feat_cols = resolve_features(SimpleNamespace(feature_set=feature_set), MODEL,
                                 mcfg.MARKET_BASE_FEATURES, mcfg.MARKET_EXTRA_FEATURES)
    feat_cols = [c for c in feat_cols if c in all_cols]
    df = panel.set_index("date")[feat_cols].reindex(y.index)
    df["playability"] = y
    df = df.reset_index().rename(columns={"index": "date"})
    df, stats = prepare(df, feat_cols, "playability")
    return df, feat_cols, stats


def main() -> None:
    ap = base_parser(MODEL)
    add_feature_set_arg(ap)
    ap.add_argument("--mode", choices=["check", "train"], default="check",
                    help="check=可预测性检验（阶段C）；train=训练模型（阶段D）")
    ap.add_argument("--null-reps", type=int, default=mcfg.GATES["null_reps"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    args.model_name = MODEL
    logger = get_logger(MODEL, f"{MODEL}.log")
    fp = preflight(args, logger)
    if not args.smoke and args.mode == "train":
        require_stage_c(MODEL, fp)
    if not args.smoke and (args.years or args.null_reps < mcfg.GATES["null_reps"]):
        ap.error("正式阶段 C/D 必须使用完整开发期和至少 10000 次置换")
    binding = stage_c_binding(fp) if fp and args.mode == "check" else None

    df, feat_cols, stats = build_dataset(
        args.years or (SMOKE_YEARS if args.smoke else None), args.feature_set)
    if args.smoke:
        df = smoke_window(df)
    masks = date_masks(df["date"])
    tr, va = masks["train"], masks["val"]
    logger.info("样本 %d 天（train %d / val %d），特征 %d 个",
                len(df), int(tr.sum()), int(va.sum()), len(feat_cols))

    # 目标映射到 [0,1]：只用训练期 min/max（避免把 Val/OOS 量纲带进训练）
    lo, hi = float(df.loc[tr, "playability"].min()), float(df.loc[tr, "playability"].max())
    if LABEL_MODE == "upper_tail":
        df["playability"] = ((df["playability"] - lo) / (hi - lo)).clip(0.0, 1.0)
        logger.info("upper_tail 映射区间 train=[%.5f, %.5f]", lo, hi)

    norm = NormStats.fit(df.loc[tr, feat_cols].to_numpy(dtype=float))
    Xtr = norm.transform(df.loc[tr, feat_cols].to_numpy(dtype=float))
    Xva = norm.transform(df.loc[va, feat_cols].to_numpy(dtype=float))
    ytr = df.loc[tr, "playability"].to_numpy()
    yva = df.loc[va, "playability"].to_numpy()

    if args.mode == "check":
        from sklearn.linear_model import Ridge
        p = Ridge().fit(Xtr, ytr).predict(Xva)
        real = rank_ic(p, yva)
        reps = 500 if args.smoke else args.null_reps
        null = random_null(rank_ic, real, yva, pred=p, reps=reps, seed=7)
        # 日级标签持续性极强（lag-1 自相关常 >0.9），逐点置换零假设过窄、p 值虚高；
        # 分块置换保持短程自相关，是这类序列的正确零假设。
        bnull = block_null(rank_ic, real, yva, p, block=20, reps=reps, seed=7)
        full = df.set_index("date")["playability"].reindex(trading_calendar())
        # 事后趋势段未必在 60 日内确认，不能把简单滞后标签当作可交易基线。
        stats_val = market_playability_stats(pd.Series(yva), pd.Series(p))
        alpha = mcfg.GATES["market_predictability_p"]
        pre_registered = null["p"] < alpha
        passed = pre_registered and bnull["p"] < alpha and stats_val["top_vs_all"] > 0
        verdict = "PASS" if passed else "FAIL"
        annual = pd.DataFrame({"year": df.loc[va, "date"].str[:4].to_numpy(), "p": p, "y": yva})
        yearly = {year: rank_ic(g["p"], g["y"]) for year, g in annual.groupby("year")}
        index_direction = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                                         columns=["date", "idx_sh_000300_ret"],
                                         filters=[("date", "<=", cfg.SPLIT["val_end"])])
        direction = index_direction.set_index("date")["idx_sh_000300_ret"].shift(-1)
        sign = np.sign(direction.reindex(df.loc[va, "date"]).to_numpy())
        idx_ic = rank_ic(yva, sign)
        logger.info("可预测性: IC=%.4f 逐点p=%.4f 分块p=%.4f Top20%%超额=%.4f -> %s",
                    real, null["p"], bnull["p"], stats_val["top_vs_all"], verdict)
        if binding is not None and stage_c_binding(fp) != binding:
            raise SystemExit("阶段 C 运行期间输入或代码发生变化，结果不保存。")
        write_report(f"{MODEL}_predictability" + ("_smoke" if args.smoke else ""), {
            "stage": "B-smoke" if args.smoke else "C", "binding": binding,
            "label_mode": LABEL_MODE, "label_bounds_train": [lo, hi],
            "real_ic": real, "null": null, "block_null": bnull, "yearly_ic": yearly,
            "label_vs_next_day_index_direction_ic": idx_ic,
            "label_autocorr": {str(k): float(full.autocorr(k)) for k in (1, 5, 20, 60)},
            "val_stats": stats_val,
            "n_train": int(tr.sum()), "n_val": int(va.sum()),
            "cut": {"train_cut": masks["train_cut"], "val_cut": masks["val_cut"]},
            "features": feat_cols, "prep": stats, "verdict": verdict,
            "pointwise_pass": pre_registered})
        return

    import torch
    reports = {}
    for seed in args.seeds:
        model = build_model(len(feat_cols), seed=seed)
        hist = fit_model(model, Xtr, ytr, train_spec(args),
                         loss_fn=torch.nn.MSELoss(), X_val=Xva, y_val=yva, device=args.device)
        p = predict(model, Xva)
        reports[str(seed)] = {"ic": rank_ic(p, yva), "loss_last": hist[-1] if hist else None}
        logger.info("seed=%d IC=%.4f", seed, reports[str(seed)]["ic"])
        if not args.smoke:
            from core.models.artifact import save_transformer
            save_transformer(model, MODEL, seed, feat_cols, norm, reports[str(seed)],
                             {"fingerprint": (fp or {}).get("fingerprint_sha256"),
                              "feature_set": args.feature_set, "label_mode": LABEL_MODE,
                              "cut": {"train_cut": masks["train_cut"], "val_cut": masks["val_cut"]},
                              "rows": {"train": int(tr.sum()), "val": int(va.sum())}})
    write_report(f"{MODEL}_train" + ("_smoke" if args.smoke else ""), {
        "stage": "B-smoke" if args.smoke else "D", "seeds": reports, "features": feat_cols,
        "norm": norm.to_dict(), "prep": stats})


if __name__ == "__main__":
    main()
