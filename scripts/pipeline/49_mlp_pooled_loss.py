"""49：MLP 全池加权 × 排序损失叠加 —— 公平比较 MLP vs Ridge。

背景：27 号日志（M1 损失）证明排序损失让 MLP 的 NDCG/命中率/IC 同时上升，
但 MLP 臂仍用「仅事件样本训练」，而 Ridge 已用全池加权（M1 全池实验，w_neg=1.0）。
两者的比较至今不公平。本实验把两个改进叠加：

- 训练集：与丙方案完全相同（全池 12% 日抽样，非事件 y=0，w_neg=1.0）；
- 损失：L_mse / L_hybrid(α=0.7) / L_ndcg（复用 44 号实现，按天成块）；
- 评估：Val 2023–2024 全池，双尺子：
  ① 标签侧：NDCG@5、rank IC（eval_energy）、Top5 事件命中率（纯 rank）；
  ② 成交层：p_valid≥0.5 硬门槛（同一线性 stage 头，与 46 同口径）下
     B|H=5 可执行出场的逐笔期望、命中率、盈亏平衡线。

对照基线（46，ridge 全池 w_neg=1.0）：NDCG@5 0.5059、命中 45.9%、
成交层期望 +0.0014（4/5 种子为正）。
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

LOG = common.get_logger("mlp_pooled_loss", "mlp_pooled_loss.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
W_NEG = 1.0
GATE = 0.5
K = 5
COST = cfg.BUY_COST + cfg.SELL_COST
VARIANTS = [("L_mse", 0.5), ("L_hybrid", 0.7), ("L_ndcg", 0.5)]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _train_mlp_pooled(m44, tr, va, cols, variant: str, alpha: float,
                      seed: int) -> np.ndarray:
    """与 44 号同构的训练循环，但训练池为全池 + 非事件降权 w_neg。"""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    Xtr = tr[cols].to_numpy(dtype="float32")
    Xe = va[cols].to_numpy(dtype="float32")
    mu = np.nanmean(Xtr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")
    Xtr = np.where(np.isfinite(Xtr), Xtr, mu)
    sd = Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr = ((Xtr - mu) / sd).astype("float32")
    Xe = np.where(np.isfinite(Xe), Xe, mu)
    Xe = ((Xe - mu) / sd).astype("float32")

    y = tr["energy_label"].to_numpy(dtype="float32")
    y = np.where(np.isfinite(y), y, 0.0).astype("float32")
    is_ev = ((tr["event_observed"].to_numpy() == 1)
             & (tr["is_stuck"].to_numpy() == 0)).astype("float32")
    w = np.where(is_ev > 0, 1.0, W_NEG).astype("float32")

    dates_tr = tr["date"].astype(str).to_numpy()
    srt = np.argsort(dates_tr, kind="stable")
    Xtr, y, w = Xtr[srt], y[srt], w[srt]
    dates_tr = dates_tr[srt]
    uniq_dates, day_id = np.unique(dates_tr, return_inverse=True)
    day_id = day_id.astype(np.int64)

    rel_full = m44._relevance(dates_tr, y, 5)

    layers = []
    d = Xtr.shape[1]
    for h in m44.HIDDEN:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers += [nn.Linear(d, 1)]
    model = nn.Sequential(*layers)
    opt = torch.optim.Adam(model.parameters(), lr=m44.LR)
    mse = nn.MSELoss(reduction="none")
    huber = nn.HuberLoss(delta=m44.HUBER_DELTA, reduction="none")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)

    Xt = torch.from_numpy(np.ascontiguousarray(Xtr)).to(dev)
    yt = torch.from_numpy(y).view(-1, 1).to(dev)
    wt = torch.from_numpy(w).view(-1, 1).to(dev)
    rt = torch.from_numpy(rel_full.astype("float32")).to(dev)
    dt = torch.from_numpy(day_id).to(dev)

    bounds = np.searchsorted(day_id, np.arange(len(uniq_dates) + 1))

    def _day_blocks(day_order: np.ndarray):
        blocks, cur, n_rows = [], [], 0
        for d0 in day_order:
            n0 = bounds[d0 + 1] - bounds[d0]
            if cur and n_rows + n0 > m44.BATCH:
                blocks.append(np.concatenate(cur))
                cur, n_rows = [], 0
            cur.append(np.arange(bounds[d0], bounds[d0 + 1]))
            n_rows += n0
        if cur:
            blocks.append(np.concatenate(cur))
        return blocks

    n_days = len(uniq_dates)
    for ep in range(m44.EPOCHS):
        perm = np.random.default_rng(seed * 1000 + ep).permutation(n_days)
        model.train()
        for idx in _day_blocks(perm):
            idx_t = torch.from_numpy(idx).to(dev)
            opt.zero_grad()
            pred = model(Xt[idx_t])
            if variant == "L_mse":
                loss = (mse(pred, yt[idx_t]) * wt[idx_t]).sum() / wt[idx_t].sum()
            elif variant == "L_huber":
                loss = (huber(pred, yt[idx_t]) * wt[idx_t]).sum() / wt[idx_t].sum()
            elif variant == "L_ndcg":
                loss = m44._lambda_ndcg_loss(pred, rt[idx_t], dt[idx_t])
            elif variant == "L_hybrid":
                hb = (huber(pred, yt[idx_t]) * wt[idx_t]).sum() / wt[idx_t].sum()
                loss = (1 - alpha) * hb + alpha * m44._lambda_ndcg_loss(
                    pred, rt[idx_t], dt[idx_t])
            else:
                raise ValueError(variant)
            loss.backward()
            opt.step()

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xe), 200000):
            xb = torch.from_numpy(np.ascontiguousarray(Xe[i:i + 200000])).to(dev)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out).ravel()


def _exec_layer(g37, m33_board_args, va_sorted, score, p_valid, cal, codes,
                is_ev_by_dc, h=5) -> dict:
    """成交层口径：p_valid≥GATE 内按分数取 Top5，B|H 可执行出场逐笔统计。"""
    board = m33_board_args["board"]
    di = m33_board_args["di"]
    ci_map = m33_board_args["ci_map"]
    sc = np.full((len(cal), len(codes)), np.nan)
    rows = va_sorted["date"].map(di).to_numpy()
    cols_ = va_sorted["code"].map(ci_map).to_numpy()
    ok = np.array([r in di and c in ci_map for r, c in zip(va_sorted["date"],
                                                          va_sorted["code"])])
    sc[rows[ok], cols_[ok]] = score[ok]
    pv = np.zeros((len(cal), len(codes)))
    pv[rows[ok], cols_[ok]] = p_valid[ok]
    g37.P_ENTRY_MIN = GATE
    board.set_topk(sc, pv, board.tradable & np.isfinite(sc), K)
    topk = board.in_topk
    n_d = len(board.cal)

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

    rets, evs = [], []
    for i in range(n_d):
        dt = str(board.cal[i])
        for ci in np.flatnonzero(topk[i]):
            r = _ret(ci, i)
            if r is None:
                continue
            rets.append(r)
            evs.append(is_ev_by_dc.get((dt, str(board.codes[ci])), 0))
    if not rets:
        return {"n": 0}
    ret = np.asarray(rets)
    ev = np.asarray(evs)
    ev_r, ne_r = ret[ev == 1], ret[ev == 0]
    ev_m = float(ev_r.mean()) if len(ev_r) else 0.0
    ne_m = float(ne_r.mean()) if len(ne_r) else 0.0
    net = ret - COST
    return {
        "n": int(len(ret)),
        "hit_rate": float(ev.mean()),
        "event_ret": ev_m,
        "non_event_ret": ne_m,
        "breakeven": float(-ne_m / (ev_m - ne_m)) if (ev_m - ne_m) > 1e-9 else None,
        "expected_net": float(net.mean()),
        "pos_ratio": float((net > 0).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 17, 27, 37, 47])
    args = ap.parse_args()

    m44 = _load("a44", "scripts/pipeline/44_model_design_loss.py")
    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    g37 = _load("g37", "scripts/pipeline/37_stage1_v2_exit_gap.py")
    gc = m33.group_columns()
    cols = sum((gc[g] for g in ab.GROUPS), [])

    exec_df = pd.concat([pd.read_parquet(g37.EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))
    cal = cal_all[(cal_all >= "2023-01-01") & (cal_all <= "2024-12-31")]
    board = g37.Board(exec_df, cal, codes)
    bargs = {"board": board,
             "di": {d: i for i, d in enumerate(cal)},
             "ci_map": {c: i for i, c in enumerate(codes)}}

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"train": "pooled_all", "w_neg": W_NEG, "gate": GATE,
                      "fill_order": "score", "seeds": args.seeds,
                      "variants": [v for v, _ in VARIANTS],
                      "baseline_ridge": {"ndcg@5": 0.5059, "exec_expected_net": 0.0014}},
           "cells": []}
    t0 = time.time()

    for seed in args.seeds:
        LOG.info("seed=%d 加载面板…", seed)
        tr = m33.load_panel(TRAIN_YEARS, cols, sample=True, seed=seed,
                            split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(EVAL_YEARS, cols, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        aux = m33._aux_models(tr, cols, seed)
        p_valid, _ = m33.aux_predict(aux, va, cols)
        is_ev_va = ((va["can_enter"].to_numpy() == 1)
                    & (va["event_observed"].to_numpy() == 1)
                    & (va["is_stuck"].to_numpy() == 0)).astype(int)
        is_ev_by_dc = {(str(d), str(c)): int(e)
                       for d, c, e in zip(va["date"], va["code"], is_ev_va)}

        cell = {"seed": seed, "variants": {}}
        for variant, alpha in VARIANTS:
            key = variant if variant != "L_hybrid" else f"L_hybrid_a{alpha}"
            LOG.info("seed=%d 训练 %s …", seed, key)
            t1 = time.time()
            score = _train_mlp_pooled(m44, tr, va, cols, variant, alpha, seed)
            nd = m33.evaluate(pd.Series(score.astype("float32")),
                              va[ab.EVAL_TARGET], va["date"])
            ric = nd.get("rank_ic")
            ic_mean = float(ric.get("mean", 0)) if isinstance(ric, dict) else float(ric or 0)
            # 纯 rank Top5 命中率（不设门槛）
            d = va.copy()
            d["_s"] = score
            hits = []
            for _, g in d.groupby("date", sort=False):
                top = g.nlargest(K, "_s")
                hits.append(((top["can_enter"] == 1)
                             & (top["event_observed"] == 1)
                             & (top["is_stuck"] == 0)).mean())
            ex = _exec_layer(g37, bargs, va, score, p_valid, cal, codes, is_ev_by_dc)
            cell["variants"][key] = {
                "ndcg@5": nd["ndcg@5"]["mean"],
                "rank_ic": ic_mean,
                "hit_nogate": round(float(np.mean(hits)), 4),
                "exec": ex,
                "seconds": round(time.time() - t1, 1),
            }
            LOG.info("seed=%d %s NDCG=%.4f IC=%.4f hit=%.3f | exec n=%d hit=%.3f "
                     "exp=%+.4f be=%s (%.0fs)", seed, key, nd["ndcg@5"]["mean"],
                     ic_mean, cell["variants"][key]["hit_nogate"],
                     ex.get("n", 0), ex.get("hit_rate", 0), ex.get("expected_net", 0),
                     ex.get("breakeven"), time.time() - t1)
        out["cells"].append(cell)

    out["seconds"] = round(time.time() - t0, 1)
    p = cfg.META_DIR / "mlp_pooled_loss.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
