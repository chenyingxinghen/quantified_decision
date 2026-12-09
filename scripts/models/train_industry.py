"""industry head：行业级时序特征 → 板块收益排序。

阶段 C（--mode check）：三个探针（Ridge / GBDT / Transformer 2 seed）在 Train 拟合，
Val 只评一次；未通过则不建该模型（全行业等权候选）。
阶段 D（--mode train）：2 seed Transformer，Val 早停。

标签：未来 h 日大类收益相对全市场等权的超额（01 §3.2），h 在 Val 定死。

输入变换：特征逐日做**截面去均值**后再进模型。原始量 + 全局标准化会让模型学到行业固定效应，
而固定效应在超额收益上期望为零（日志 39）。

门禁（02 §3.2，2026-12-06 修订）：线性探针单独判死交互型特征是错的（日志 40：
同一批特征 Ridge IC 0.028 vs Transformer 0.072），改为三条同时成立：
  ① 至少一个探针的逐日 IC 在日内重排与 20 日分块两种置换下均 p < 0.05；
  ② 两个 seed 的头部（Top20%）超额同为正，或底部（Bottom20%）超额同为负；
  ③ ②中成立的那一侧，两个 seed 的幅度都超过单边成本（0.0008）。
输出口径：Top20% 加权 + 底部 20% 剔除（alpha 在空头端，日志 40）。
"""
from __future__ import annotations

import sys
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from config import models as mcfg
from config import pipeline as cfg
from core.data.io import get_logger
from core.data.panels import load_industry_panel
from core.eval.metrics import ndcg_at_k, rank_ic
from core.eval.null import industry_ic_null
from core.labels.industry import industry_excess_return
from core.models import NormStats, build_model
from core.models.trainer import fit_model, predict
from scripts.models.common import (add_feature_set_arg, base_parser, date_masks, preflight, prepare,
                                   require_stage_c, resolve_features,
                                   smoke_window, stage_c_binding, train_spec, write_report)

MODEL = "industry"
NON_FEATURES = ("date", "industry", "industry_return", "n_stocks", "label")
CROSS_SECTIONAL = True          # 逐日截面去均值；排序任务不拟合行业固定效应
COST_ONE_WAY = cfg.BUY_COST     # 行业倾斜只带来增量换手，按单边估


def cross_sectional_demean(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    g = df.groupby("date", sort=False)
    return df.assign(**{c: df[c] - g[c].transform("mean") for c in cols})


def build_dataset(horizon: int, years: list[int] | None = None,
                  feature_set: str = "extra") -> tuple[pd.DataFrame, list[str], dict]:
    panel = load_industry_panel(cfg.SPLIT["val_end"])
    market = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"],
                             filters=[("date", "<=", cfg.SPLIT["val_end"])])
    market = market.set_index("date")["mkt_ret_ew"].sort_index()
    labels = industry_excess_return(panel, market, horizon=horizon)
    if years:
        labels = labels[labels["date"].str[:4].astype(int).isin(years)]
    all_cols = [c for c in panel.columns if c not in NON_FEATURES]
    feat_cols = resolve_features(SimpleNamespace(feature_set=feature_set), MODEL,
                                 [c for c in all_cols if c not in mcfg.INDUSTRY_EXTRA_FEATURES],
                                 mcfg.INDUSTRY_EXTRA_FEATURES)
    feat_cols = [c for c in feat_cols if c in all_cols]
    df = panel.merge(labels, on=["date", "industry"], how="inner").sort_values(["date", "industry"])
    if CROSS_SECTIONAL:
        df = cross_sectional_demean(df, feat_cols)
    df, stats = prepare(df, feat_cols, "label")
    return df, feat_cols, stats


def _daily_ic(p: pd.DataFrame, y: pd.DataFrame) -> pd.Series:
    min_n = max(8, int(p.shape[1] * 0.8))
    out = {}
    for d in p.index:
        a, b = p.loc[d].to_numpy(float), y.loc[d].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= min_n and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
            out[d] = rank_ic(a[ok], b[ok])
    return pd.Series(out, dtype=float)


def evaluate(df: pd.DataFrame, prediction: np.ndarray, *, reps: int,
             top_k: int = 5, tail_frac: float = 0.2) -> dict:
    scored = df.assign(prediction=prediction)
    p = scored.pivot(index="date", columns="industry", values="prediction")
    y = scored.pivot(index="date", columns="industry", values="label").reindex_like(p)
    keep = (p.notna().sum(axis=1) >= p.shape[1] * 0.8) & (y.notna().sum(axis=1) >= p.shape[1] * 0.8)
    p = p[keep]
    y = y[keep]
    p = p.fillna(p.mean(axis=1), axis=0)
    if p.shape[1] < 40 or p.empty:
        raise ValueError(f"行业检验需要足够宽的截面，当前 {p.shape[1]} 类")
    pr, target = p.to_numpy(float), y.to_numpy(float)
    daily = _daily_ic(p, y)
    rel = rankdata(target, axis=1) - 1
    ndcg = float(np.mean([ndcg_at_k(a, b, top_k) for a, b in zip(pr, rel)]))
    sel5 = np.argsort(-pr, axis=1, kind="stable")[:, :top_k]
    kk = max(1, int(round(pr.shape[1] * tail_frac)))
    sel_top = np.argsort(-pr, axis=1, kind="stable")[:, :kk]
    sel_bot = np.argsort(pr, axis=1, kind="stable")[:, :kk]
    top5 = float(np.take_along_axis(target, sel5, axis=1).mean())
    top = float(np.take_along_axis(target, sel_top, axis=1).mean())
    bot = float(np.take_along_axis(target, sel_bot, axis=1).mean())
    point = industry_ic_null(pr, target, reps=reps, block_days=1)
    block = industry_ic_null(pr, target, reps=reps, block_days=20)
    yearly = pd.Series(daily, index=p.index).groupby(p.index.str[:4]).mean().to_dict()
    return {"real_ic": point["real"], "null": point, "block_null": block,
            "ndcg": ndcg, "top_k": top_k, "top5_excess": top5,
            "top_excess": top, "bottom_excess": bot, "tail_gain": -bot,
            "spread": top - bot, "tail_frac": tail_frac,
            "yearly_ic": {k: float(v) for k, v in yearly.items()},
            "days": int(len(p)), "n_industries": int(p.shape[1]),
            "incomplete_days": int((~keep).sum())}


def _fit_ridge(Xtr, ytr, Xva) -> np.ndarray:
    from sklearn.linear_model import Ridge
    return Ridge(alpha=10.0).fit(Xtr, ytr).predict(Xva)


def _fit_gbdt(Xtr, ytr, Xva) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=3,
                                         min_samples_leaf=40, l2_regularization=1.0,
                                         random_state=7).fit(Xtr, ytr).predict(Xva)


def probe_gate(probes: dict[str, dict], seeds: tuple[int, ...], alpha: float, cost: float) -> dict:
    """三条门禁（02 §3.2）。"""
    sig = {k: (v["null"]["p"] < alpha and v["block_null"]["p"] < alpha) for k, v in probes.items()}
    seed_keys = [f"transformer_s{s}" for s in seeds if f"transformer_s{s}" in probes]
    heads = [probes[k]["top_excess"] for k in seed_keys]
    tails = [probes[k]["tail_gain"] for k in seed_keys]
    head_same = bool(heads) and all(h > 0 for h in heads)
    tail_same = bool(tails) and all(t > 0 for t in tails)
    head_gain = min(heads) if head_same else None
    tail_gain = min(tails) if tail_same else None
    candidates = [g for g in (head_gain, tail_gain) if g is not None]
    margin = max(candidates) if candidates else None
    mag_ok = margin is not None and margin > cost
    passed = any(sig.values()) and (head_same or tail_same) and mag_ok
    side = ("both" if (head_same and tail_same) else
            "tail" if tail_same else "head" if head_same else None)
    return {"verdict": "PASS" if passed else "FAIL",
            "c1_any_probe_significant": any(sig.values()), "c1_by_probe": sig,
            "c2_seed_same_side": side, "c3_magnitude_over_cost": mag_ok,
            "margin_min_over_seeds": margin, "cost_one_way": cost,
            "seeds_used": seed_keys}


def main() -> None:
    ap = base_parser(MODEL)
    add_feature_set_arg(ap)
    ap.add_argument("--mode", choices=["check", "train"], default="check")
    ap.add_argument("--horizon", type=int, default=mcfg.TASKS[MODEL]["horizon"])
    ap.add_argument("--null-reps", type=int, default=mcfg.GATES["null_reps"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    args.model_name = MODEL
    logger = get_logger(MODEL, f"{MODEL}.log")
    fp = preflight(args, logger)
    if not args.smoke and args.mode == "train":
        require_stage_c(MODEL, fp)
    if not args.smoke and (args.years or args.horizon != mcfg.TASKS[MODEL]["horizon"]
                           or args.null_reps < mcfg.GATES["null_reps"]):
        ap.error("正式阶段 C/D 必须使用完整开发期、预注册期限及至少 10000 次置换")
    binding = stage_c_binding(fp) if fp and args.mode == "check" else None

    df, feat_cols, stats = build_dataset(args.horizon, args.years, args.feature_set)
    if args.smoke:
        df = smoke_window(df)
    masks = date_masks(df["date"])
    tr, va = masks["train"], masks["val"]
    logger.info("样本 %d 行（train %d / val %d），%d 类，特征 %d 个",
                len(df), int(tr.sum()), int(va.sum()), df["industry"].nunique(), len(feat_cols))

    norm = NormStats.fit(df.loc[tr, feat_cols].to_numpy(dtype=float))
    Xtr = norm.transform(df.loc[tr, feat_cols].to_numpy(dtype=float))
    Xva = norm.transform(df.loc[va, feat_cols].to_numpy(dtype=float))
    ytr = df.loc[tr, "label"].to_numpy()
    yva = df.loc[va, "label"].to_numpy()

    if args.mode == "check":
        reps = 500 if args.smoke else args.null_reps
        top_k = mcfg.TASKS[MODEL]["top_k"]
        probes = {}
        probes["ridge"] = evaluate(df.loc[va], _fit_ridge(Xtr, ytr, Xva), reps=reps, top_k=top_k)
        probes["gbdt"] = evaluate(df.loc[va], _fit_gbdt(Xtr, ytr, Xva), reps=reps, top_k=top_k)
        import torch
        for seed in args.seeds:
            model = build_model(len(feat_cols), seed=seed)
            fit_model(model, Xtr, ytr, train_spec(args), loss_fn=torch.nn.MSELoss(),
                      X_val=Xva, y_val=yva, device=args.device)
            probes[f"transformer_s{seed}"] = evaluate(df.loc[va], predict(model, Xva),
                                                      reps=reps, top_k=top_k)
        for k, v in probes.items():
            logger.info("%-16s IC=%.4f 逐日p=%.4f 分块p=%.4f Top5=%.5f Top20%%=%.5f 底20%%=%.5f NDCG=%.4f",
                        k, v["real_ic"], v["null"]["p"], v["block_null"]["p"],
                        v["top5_excess"], v["top_excess"], v["bottom_excess"], v["ndcg"])
        gate = probe_gate(probes, tuple(args.seeds),
                          mcfg.GATES["industry_predictability_p"], COST_ONE_WAY)
        logger.info("门禁: %s（①%s ②%s ③%s 幅度=%s）", gate["verdict"],
                    gate["c1_any_probe_significant"], gate["c2_seed_same_side"],
                    gate["c3_magnitude_over_cost"], gate["margin_min_over_seeds"])
        if binding is not None and stage_c_binding(fp) != binding:
            raise SystemExit("阶段 C 运行期间输入或代码发生变化，结果不保存。")
        write_report(f"{MODEL}_predictability" + ("_smoke" if args.smoke else ""), {
            "stage": "B-smoke" if args.smoke else "C", "binding": binding,
            "horizon": args.horizon, "cross_sectional_demean": CROSS_SECTIONAL,
            "scheme": cfg.INDUSTRY_SCHEME, "n_industries": int(df["industry"].nunique()),
            "probes": probes, "gate": gate, "verdict": gate["verdict"],
            "n_train": int(tr.sum()), "n_val": int(va.sum()),
            "cut": {"train_cut": masks["train_cut"], "val_cut": masks["val_cut"]},
            "features": feat_cols, "prep": stats})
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
                              "feature_set": args.feature_set, "scheme": cfg.INDUSTRY_SCHEME,
                              "horizon": args.horizon,
                              "cut": {"train_cut": masks["train_cut"], "val_cut": masks["val_cut"]},
                              "rows": {"train": int(tr.sum()), "val": int(va.sum())}})
    write_report(f"{MODEL}_train" + ("_smoke" if args.smoke else ""), {
        "stage": "B-smoke" if args.smoke else "D", "seeds": reports, "features": feat_cols,
        "norm": norm.to_dict(), "prep": stats})


if __name__ == "__main__":
    main()
