"""47：执行顺序诊断——补仓是否按分数、以及逐笔 edge 能否传导到组合。

B1/46 的组合模拟在有空位时用 `np.flatnonzero(in_topk & tradable)` 补仓，
返回的是**代码字典序**，不是分数顺序。若当日只空 1 个位，买到的不是当日最高分。

本脚本对比两种补仓顺序（代码序 vs 分数序），并记录每笔实际成交的净收益，
与「全部 TopK pick 的逐笔统计」对照，回答：
1. 逐笔 +0.35% 的 edge 为什么没有传导到组合；
2. 执行层的实现细节（补仓顺序）影响多大。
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

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ablation as ab  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("exec_order_diag", "exec_order_diag.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
W_NEG = 1.0


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fit_rank(tr_all, va, cols, m33):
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
    return m.predict(Xe).astype("float32")


def _simulate_trades(board, k, mode, h_protect, score, buy_cost, sell_cost,
                     score_order: bool):
    """复制 37 号 _simulate，增加：补仓排序方式 + 逐笔成交记录。"""
    n_d, n_c = board.nav.shape
    cash = 1.0
    pos = {}
    pending = []
    equity = np.full(n_d, np.nan)
    turnover = 0.0
    trades = []
    for i in range(n_d):
        for pb in pending:
            ci = pb["ci"]
            if not bool(board.buyable[i, ci]) or not np.isfinite(board.nav[i, ci]):
                continue
            px = board.nav[i, ci]
            if px <= 0 or cash <= 0:
                continue
            value = min(pb["value"], cash / (1 + buy_cost))
            if value <= 0:
                continue
            shares = value / px
            cash -= value * (1 + buy_cost)
            turnover += value
            pos[ci] = {"shares": shares, "entry_i": i, "cost": value * (1 + buy_cost),
                       "signal_i": pb["signal_i"], "exit_trigger": None,
                       "signal_score": pb["signal_score"]}
        pending = []
        for ci in list(pos.keys()):
            p = pos[ci]
            if p["exit_trigger"] is None:
                if mode == "C":
                    p["exit_trigger"] = board.exit_rank(ci, p["entry_i"], 0)
                else:
                    trg_risk = board.exit_risk(ci, p["entry_i"])
                    trg_rank = board.exit_rank(ci, p["entry_i"], h_protect)
                    cands = [t for t in (trg_risk, trg_rank) if t is not None]
                    p["exit_trigger"] = min(cands) if cands else None
            if p["exit_trigger"] is None or i < p["exit_trigger"]:
                continue
            if not bool(board.sellable[i, ci]) or not np.isfinite(board.nav[i, ci]):
                continue
            px = board.nav[i, ci]
            proceeds = p["shares"] * px * (1 - sell_cost)
            cash += proceeds
            turnover += p["shares"] * px
            trades.append({"ci": ci, "entry_i": p["entry_i"], "exit_i": i,
                           "ret_net": proceeds / p["cost"] - 1.0,
                           "signal_i": p["signal_i"], "signal_score": p["signal_score"],
                           "hold": i - p["entry_i"]})
            del pos[ci]
        eq = cash
        for ci, p in pos.items():
            px = board.nav[i, ci]
            if np.isfinite(px) and px > 0:
                eq += p["shares"] * px
        equity[i] = eq
        free = k - len(pos) - len(pending)
        if free > 0 and i + 1 < n_d:
            held = set(pos.keys())
            cand = np.flatnonzero(board.in_topk[i] & board.tradable[i])
            if score_order:
                fin = cand[np.isfinite(score[i][cand])]
                cand = fin[np.argsort(-score[i][fin])]
            n_added = 0
            for ci in cand:
                if n_added >= free:
                    break
                if ci in held:
                    continue
                val = equity[i] / k
                if val <= 0:
                    continue
                pending.append({"ci": int(ci), "value": val, "signal_i": i,
                                "signal_score": float(score[i][ci])})
                n_added += 1
    last = n_d - 1
    for ci, p in pos.items():
        px = board.nav[last, ci]
        if np.isfinite(px) and px > 0:
            proceeds = p["shares"] * px * (1 - sell_cost)
            cash += proceeds
            trades.append({"ci": ci, "entry_i": p["entry_i"], "exit_i": last,
                           "ret_net": proceeds / p["cost"] - 1.0,
                           "signal_i": p["signal_i"], "signal_score": p["signal_score"],
                           "hold": last - p["entry_i"]})
    equity[last] = cash
    return {"equity": equity, "trades": trades, "turnover": turnover}


def _signal_level_stats(board, va, di, ci_map, sc, h=5):
    """逐日 pick 口径 vs 持仓段起点（run start）口径的 B|H 收益。

    逐日 pick 会把「连续 5 天在 Top5」的同一只票计 5 次；真实执行只在首次
    进入时买一次。两者之差就是「信号层统计」与「成交层统计」的口径差。
    """
    n_d, n_c = board.nav.shape
    topk = board.in_topk

    def _ret(ci, i):
        entry = i + 1
        if entry >= n_d or not np.isfinite(board.nav[entry, ci]):
            return None
        if not bool(board.buyable[entry, ci]):
            return None
        tr_risk = board.exit_risk(ci, entry)
        tr_rank = board.exit_rank(ci, entry, h)
        cands = [t for t in (tr_risk, tr_rank) if t is not None]
        trg = min(cands) if cands else None
        sd = board.sell_day(ci, trg)
        if sd is None or not np.isfinite(board.nav[sd, ci]):
            return None
        return float(board.nav[sd, ci] / board.nav[entry, ci] - 1.0)

    pick_ret, run_ret = [], []
    for i in range(n_d):
        for ci in np.flatnonzero(topk[i]):
            r = _ret(ci, i)
            if r is not None:
                pick_ret.append(r)
            is_start = (i == 0) or not bool(topk[i - 1, ci])
            if is_start and r is not None:
                run_ret.append(r)
    pick_ret = np.asarray(pick_ret)
    run_ret = np.asarray(run_ret)
    return {
        "pick_level": {"n": int(len(pick_ret)), "mean": round(float(pick_ret.mean()), 5),
                       "median": round(float(np.median(pick_ret)), 5),
                       "pos_ratio": round(float((pick_ret > 0).mean()), 4)},
        "run_start_level": {"n": int(len(run_ret)), "mean": round(float(run_ret.mean()), 5),
                            "median": round(float(np.median(run_ret)), 5),
                            "pos_ratio": round(float((run_ret > 0).mean()), 4)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 17, 27, 37, 47])
    args = ap.parse_args()

    g37 = _load("g37", "scripts/pipeline/37_stage1_v2_exit_gap.py")
    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    gc = m33.group_columns()
    cols = sum((gc[g] for g in ab.GROUPS), [])

    exec_df = pd.concat([pd.read_parquet(g37.EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))
    cal = cal_all[(cal_all >= "2023-01-01") & (cal_all <= "2024-12-31")]
    board = g37.Board(exec_df, cal, codes)

    mkt = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"])
    mkt_map = dict(zip(mkt["date"], mkt["mkt_ret_ew"]))
    mkt_arr = np.array([mkt_map.get(d, 0.0) for d in cal], dtype=float)

    di = {d: i for i, d in enumerate(cal)}
    ci_map = {c: i for i, c in enumerate(codes)}
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"w_neg": W_NEG, "mode": "B|H=5", "seeds": args.seeds}, "cells": []}

    for seed in args.seeds:
        tr_all = m33.load_panel(TRAIN_YEARS, cols, sample=True, seed=seed,
                                split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(EVAL_YEARS, cols, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        rank = _fit_rank(tr_all, va, cols, m33)
        aux = m33._aux_models(tr_all, cols, seed)
        p_valid, _ = m33.aux_predict(aux, va, cols)

        sc = np.full((len(cal), len(codes)), np.nan)
        pv = np.zeros((len(cal), len(codes)))
        rows = va["date"].map(di).to_numpy()
        cols_ = va["code"].map(ci_map).to_numpy()
        ok = np.array([r in di and c in ci_map for r, c in zip(va["date"], va["code"])])
        sc[rows[ok], cols_[ok]] = rank[ok]
        pv[rows[ok], cols_[ok]] = p_valid[ok]
        board.set_topk(sc, pv, board.tradable & np.isfinite(sc), ab.MIN_GROUP_FOR_TOPK)

        cell = {"seed": seed, "modes": {},
                "signal_level": _signal_level_stats(board, va, di, ci_map, sc)}
        for order_name, score_order in (("code_order", False), ("score_order", True)):
            for mode, h in (("C", 0), ("B", 3), ("B", 5), ("B", 7)):
                sim = _simulate_trades(board, ab.MIN_GROUP_FOR_TOPK, mode, h, sc,
                                       g37.BUY_COST, g37.SELL_COST, score_order)
                met = g37._metrics(sim["equity"], mkt_arr, cal)
                tr = pd.DataFrame(sim["trades"])
                key = f"{order_name}|{mode}|H={h}"
                if len(tr):
                    cell["modes"][key] = {
                        "total_return": met.get("total_return"),
                        "ann_excess": round(met.get("ann_return", 0) - float((np.prod(1 + mkt_arr) - 1)
                                                                             ** (252 / len(mkt_arr)) - 1), 4),
                        "n_trades": int(len(tr)),
                        "trade_ret_mean": round(float(tr["ret_net"].mean()), 5),
                        "trade_ret_median": round(float(tr["ret_net"].median()), 5),
                        "trade_pos_ratio": round(float((tr["ret_net"] > 0).mean()), 4),
                        "trade_hold_mean": round(float(tr["hold"].mean()), 2),
                        "trade_ret_p10": round(float(tr["ret_net"].quantile(0.1)), 4),
                        "trade_ret_p90": round(float(tr["ret_net"].quantile(0.9)), 4),
                    }
                else:
                    cell["modes"][key] = {"total_return": met.get("total_return"),
                                          "n_trades": 0}
                LOG.info("seed=%d %s 净累计=%.4f 成交=%d 笔均=%.4f 笔中位=%.4f",
                         seed, key, met.get("total_return", 0), len(tr),
                         tr["ret_net"].mean() if len(tr) else 0,
                         tr["ret_net"].median() if len(tr) else 0)
        out["cells"].append(cell)

    p = cfg.META_DIR / "exec_order_diag.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
