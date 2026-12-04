"""46：用当前最优模型（丙方案口径）重跑可执行出场回测。

背景：B1（`37_stage1_v2_exit_gap.py`）用的是旧 rank head（仅事件样本训练）
+ 乘性合成（rank × p_valid × survival）。M1 已证全池加权把 Top5 事件命中率
从 22.8% 提到 35.7%，加硬门槛到 45.9%，但**从未在可执行出场回测中检验**。

本脚本：同一 Board / 出场规则 / 成本 / 评估期（复制 37 号），只替换选股分数：
- score = rank 头预测（ridge，全池训练，非事件 y=0，w_neg=1.0）
- 门槛 = set_topk 内置的 p_valid ≥ P_ENTRY_MIN
- 单头（不乘 survival，三头消融已证 survival 无增量）

同时输出逐笔可执行收益与 score 的秩相关，检验「理想排序是否在执行口径下仍对齐」。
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
from scipy.stats import spearmanr

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ablation as ab  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("exit_gap_m1", "exit_gap_m1.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
W_NEG = 1.0
H_GRID = [3, 5, 7, 10]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rank_pooled(tr_all: pd.DataFrame, va: pd.DataFrame, cols: list[str],
                 m33) -> tuple[np.ndarray, np.ndarray]:
    """丙方案口径：ridge 全池加权训练，返回 (rank 分数, p_valid)。"""
    from sklearn.linear_model import Ridge

    Xtr = tr_all[cols].to_numpy(dtype="float32")
    Xe = va[cols].to_numpy(dtype="float32")
    Xtr, Xe = m33._prep(Xtr, Xe)
    y = tr_all["energy_label"].to_numpy(dtype="float32")
    y = np.where(np.isfinite(y), y, 0.0).astype("float32")
    is_ev = ((tr_all["event_observed"].to_numpy() == 1)
             & (tr_all["is_stuck"].to_numpy() == 0))
    w = np.where(is_ev, 1.0, W_NEG).astype("float32")
    m = Ridge(alpha=1.0)
    m.fit(Xtr, y, sample_weight=w)
    rank = m.predict(Xe).astype("float32")
    return rank, Xe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 17, 27, 37, 47])
    args = ap.parse_args()

    g37 = _load("g37", "scripts/pipeline/37_stage1_v2_exit_gap.py")
    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    gc = m33.group_columns()
    all_cols = sum((gc[g] for g in ab.GROUPS), [])

    exec_df = pd.concat([pd.read_parquet(g37.EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))
    cal = cal_all[(cal_all >= "2023-01-01") & (cal_all <= "2024-12-31")]
    LOG.info("执行面板：%d 交易日 × %d 只股票", len(cal), len(codes))
    board = g37.Board(exec_df, cal, codes)

    mkt = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"])
    mkt_map = dict(zip(mkt["date"], mkt["mkt_ret_ew"]))
    mkt_arr = np.array([mkt_map.get(d, 0.0) for d in cal], dtype=float)
    mkt_cum = float(np.prod(1 + mkt_arr) - 1)
    mkt_ann = float((1 + mkt_cum) ** (252 / max(len(mkt_arr), 1)) - 1)

    di = {d: i for i, d in enumerate(cal)}
    ci_map = {c: i for i, c in enumerate(codes)}
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"arm": "ridge", "train": "pooled_all", "w_neg": W_NEG,
                      "score": "rank_only", "gate": "p_valid>=P_ENTRY_MIN",
                      "p_entry_min": g37.P_ENTRY_MIN, "seeds": args.seeds},
           "market_benchmark": {"cum_return": mkt_cum, "ann_return": mkt_ann},
           "cells": []}
    t0 = time.time()

    for seed in args.seeds:
        LOG.info("seed=%d 加载面板…", seed)
        tr_all = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(EVAL_YEARS, all_cols, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        rank, _ = _rank_pooled(tr_all, va, all_cols, m33)
        aux = m33._aux_models(tr_all, all_cols, seed)
        p_valid, _ = m33.aux_predict(aux, va, all_cols)
        LOG.info("seed=%d 面板 %d 行，p_valid 均值 %.3f", seed, len(va), float(p_valid.mean()))

        sc = np.full((len(cal), len(codes)), np.nan)
        pv = np.zeros((len(cal), len(codes)))
        rows = va["date"].map(di).to_numpy()
        cols_ = va["code"].map(ci_map).to_numpy()
        ok = np.array([r in di and c in ci_map for r, c in zip(va["date"], va["code"])])
        sc[rows[ok], cols_[ok]] = rank[ok]
        pv[rows[ok], cols_[ok]] = p_valid[ok]
        board.set_topk(sc, pv, board.tradable & np.isfinite(sc), ab.MIN_GROUP_FOR_TOPK)

        cell = {"arm": "ridge", "seed": seed, "portfolio": {}, "per_trade": {}}
        for mode, hs in (("C", [0]), ("B", H_GRID)):
            for h in hs:
                sim = g37._simulate(board, ab.MIN_GROUP_FOR_TOPK, mode, h)
                met = g37._metrics(sim["equity"], mkt_arr, cal)
                met["turnover_annual"] = round(
                    sim["turnover"] / max(np.nanmean(sim["equity"]), 1e-9)
                    * 252 / max(met.get("n_days", 1), 1), 4)
                met["trades"] = sim["trades"]
                sim0 = g37._simulate(board, ab.MIN_GROUP_FOR_TOPK, mode, h, 0.0, 0.0)
                met0 = g37._metrics(sim0["equity"], mkt_arr, cal)
                met["gross_total_return"] = met0.get("total_return")
                met["gross_ann_return"] = met0.get("ann_return")
                met["cost_drag_ann"] = (round(met0.get("ann_return", 0) - met.get("ann_return", 0), 6)
                                         if met0.get("ann_return") is not None else None)
                met["ann_excess_vs_market"] = (round(met["ann_return"] - mkt_ann, 6)
                                              if met.get("ann_return") is not None else None)
                key = f"{mode}|H={h}"
                cell["portfolio"][key] = met
                LOG.info("seed=%d %s 净累计=%.4f 毛累计=%.4f 年化=%.4f 超额=%.4f mdd=%.4f trades=%d",
                         seed, key, met.get("total_return", 0), met0.get("total_return", 0),
                         met.get("ann_return", 0), met.get("ann_excess_vs_market", 0),
                         met.get("max_dd", 0), sim["trades"])

        # 逐笔：同一批 Top5 pick，记录 label 规则 / 执行层(H=5) / 纯排名收益与 score
        va = va.copy()
        va["_di"] = va["date"].map(di)
        va["_ci"] = va["code"].map(ci_map)
        va["_score"] = rank
        va["_pvalid"] = p_valid
        top_rows = []
        for i in range(len(cal)):
            picks = np.flatnonzero(board.in_topk[i])
            for ci in picks:
                top_rows.append((i, int(ci)))
        tdf = pd.DataFrame(top_rows, columns=["_di", "_ci"])
        sel = va.merge(tdf, on=["_di", "_ci"], how="inner")
        recs = []
        for _, r in sel.iterrows():
            ci = int(r["_ci"])
            i = int(r["_di"])
            entry = i + 1
            if entry >= len(cal) or not np.isfinite(board.nav[entry, ci]):
                continue
            if not bool(board.buyable[entry, ci]):
                continue
            px_entry = board.nav[entry, ci]
            is_event = int(r["event_observed"]) == 1 and int(r["is_stuck"]) == 0
            rec = {"seed": seed, "score": float(r["_score"]),
                   "p_valid": float(r["_pvalid"]), "is_event": is_event,
                   "event_return": float(r["event_return"]) if is_event and np.isfinite(r["event_return"]) else np.nan}
            for mode, h, key in (("C", 0, "C"), ("B", 5, "B5"), ("B", 7, "B7")):
                if mode == "C":
                    trg = board.exit_rank(ci, entry, 0)
                else:
                    tr_risk = board.exit_risk(ci, entry)
                    tr_rank = board.exit_rank(ci, entry, h)
                    cands = [t for t in (tr_risk, tr_rank) if t is not None]
                    trg = min(cands) if cands else None
                sd = board.sell_day(ci, trg)
                if sd is None or not np.isfinite(board.nav[sd, ci]):
                    rec[f"ret_{key}"] = np.nan
                    continue
                rec[f"ret_{key}"] = float(board.nav[sd, ci] / px_entry - 1.0)
            recs.append(rec)
        pf = pd.DataFrame(recs)
        cell["per_trade"] = {}
        for key in ("B5", "B7", "C"):
            for grp, sub in (("all", pf), ("event", pf[pf.is_event]), ("non_event", pf[~pf.is_event])):
                v = sub[f"ret_{key}"].dropna()
                cell["per_trade"][f"{key}|{grp}"] = {
                    "n": int(len(v)),
                    "mean": round(float(v.mean()), 6) if len(v) else None,
                    "median": round(float(np.median(v)), 6) if len(v) else None,
                    "positive_ratio": round(float((v > 0).mean()), 4) if len(v) else None,
                }
        cell["hit_rate"] = float(pf["is_event"].mean())
        # 对齐诊断：score 与执行口径逐笔收益的秩相关（全 pick 与 event 子集）
        cell["align"] = {}
        for key in ("B5", "B7", "C"):
            v = pf[f"ret_{key}"]
            ok2 = np.isfinite(v.to_numpy()) & np.isfinite(pf["score"].to_numpy())
            cell["align"][key] = {
                "spearman_all": float(spearmanr(pf["score"][ok2], v[ok2]).statistic) if ok2.sum() > 30 else None,
                "n": int(ok2.sum()),
            }
        ev = pf[pf.is_event]
        cell["align"]["B5|event"] = {
            "spearman": float(spearmanr(ev["score"], ev["ret_B5"]).statistic)
            if len(ev) > 30 else None, "n": int(len(ev))}
        # 高/低分半区的可执行收益
        med = pf["score"].median()
        cell["score_split"] = {}
        for nm, sub in (("high", pf[pf.score > med]), ("low", pf[pf.score <= med])):
            cell["score_split"][nm] = {
                "hit_rate": float(sub["is_event"].mean()),
                "ret_B5_mean": round(float(sub["ret_B5"].mean()), 6),
                "ret_event_mean": round(float(sub.loc[sub.is_event, "ret_B5"].mean()), 6)
                if sub["is_event"].any() else None,
            }
        LOG.info("seed=%d hit=%.3f align(B5)=%s split_high_B5=%.4f split_low_B5=%.4f",
                 seed, cell["hit_rate"], cell["align"]["B5"]["spearman_all"],
                 cell["score_split"]["high"]["ret_B5_mean"],
                 cell["score_split"]["low"]["ret_B5_mean"])
        out["cells"].append(cell)

    out["seconds"] = round(time.time() - t0, 1)
    p = cfg.META_DIR / "exit_gap_m1.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
