"""57：完整矩阵模型 49×20 —— 全部 POOL 特征的历史矩阵 + 特征间交互。

按用户设计：输入矩阵 X ∈ (F=49, L=20)，每列是各自特征的历史序列；
列间时序不交互（depthwise 时序卷积，权重跨特征共享）；交互在汇总之后：
- none：逐特征加性
- fm  ：低秩因子分解（8 维因子）稀疏交互
- dense：全交互稠密 MLP

对照：扁平 49 列单日快照 MLP（52/56 号口径：NDCG 0.5432 / 0.5325，成交期望 +0.0022 / +0.0021）。

存储：矩阵以 float16 保存（训练 ~1.1M 行 2.2GB，评估 ~2.4M 行 4.8GB），分批转 float32。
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

LOG = common.get_logger("matrix49", "matrix49.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
W_NEG = 1.0
GATE = 0.4
K = 5
COST = cfg.BUY_COST + cfg.SELL_COST
EPOCHS = 32
BATCH = 8192
LR = 1e-3
MAX_L = 20


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_COLS: list[str] = []


def _year_matrix49(y: int) -> tuple[pd.DataFrame, np.ndarray]:
    F = len(_COLS)
    parts = []
    for yy in (y - 1, y):
        p = cfg.FEATURES_DIR / f"features_{yy}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["code", "date"] + _COLS)
        d["date"] = d["date"].astype(str)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    n = len(d)
    out = np.full((n, F, MAX_L), np.nan, dtype=np.float16)
    out[:, :, MAX_L - 1] = d[_COLS].to_numpy(dtype="float32")
    g = d.groupby("code", sort=False)
    for lag in range(1, MAX_L):
        sh = g[_COLS].shift(lag).to_numpy(dtype="float32")
        out[:, :, MAX_L - 1 - lag] = sh
    keep = d["date"].str.slice(0, 4).astype(int).to_numpy() == y
    return d[keep].reset_index(drop=True), out[keep]


def _lookup(keys: pd.DataFrame) -> np.ndarray:
    out = np.zeros((len(keys), len(_COLS), MAX_L), dtype=np.float16)
    years = sorted({int(dt[:4]) for dt in keys["date"]})
    for y in years:
        sel = np.flatnonzero(keys["date"].str.slice(0, 4).astype(int).to_numpy() == y)
        if len(sel) == 0:
            continue
        LOG.info("构建 %d 年矩阵（%d 行）…", y, len(sel))
        rec, mat = _year_matrix49(y)
        idx = pd.MultiIndex.from_arrays([rec["code"], rec["date"]])
        pos = idx.get_indexer(pd.MultiIndex.from_arrays(
            [keys["code"].to_numpy()[sel], keys["date"].to_numpy()[sel]]))
        miss = int((pos < 0).sum())
        if miss:
            LOG.warning("年份 %d 缺矩阵行 %d", y, miss)
            pos = np.clip(pos, 0, len(mat) - 1)
        out[sel] = mat[pos]
        del mat
    return out


def _train(m44, m54, tr, va, mat_tr, mat_va, interaction, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    F = len(_COLS)
    # 逐特征统计量（float16 存储，float32 累计）
    mu = np.zeros(F, dtype="float32")
    sd = np.ones(F, dtype="float32")
    for fi in range(F):
        x = mat_tr[:, fi, :].astype("float32")
        mu[fi] = float(np.nanmean(x))
        s = float(np.nanstd(x))
        sd[fi] = s if np.isfinite(s) and s > 0 else 1.0
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")

    def _norm(Xh: np.ndarray) -> np.ndarray:
        X = Xh.astype("float32")
        X = np.where(np.isfinite(X), X, mu[None, :, None])
        return ((X - mu[None, :, None]) / sd[None, :, None]).astype("float32")

    y = tr["energy_label"].to_numpy(dtype="float32")
    y = np.where(np.isfinite(y), y, 0.0).astype("float32")
    is_ev = ((tr["event_observed"].to_numpy() == 1)
             & (tr["is_stuck"].to_numpy() == 0)).astype("float32")
    w = np.where(is_ev > 0, 1.0, W_NEG).astype("float32")
    dates_tr = tr["date"].astype(str).to_numpy()
    srt = np.argsort(dates_tr, kind="stable")
    y, w = y[srt], w[srt]
    mat_tr = mat_tr[srt]
    dates_tr = dates_tr[srt]
    uniq_dates, day_id = np.unique(dates_tr, return_inverse=True)
    day_id = day_id.astype(np.int64)
    rel_full = m44._relevance(dates_tr, y, 5)

    model = m54.MatrixNet.build(F, MAX_L, interaction)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    huber = nn.HuberLoss(delta=0.05, reduction="none")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    yt = torch.from_numpy(y).view(-1, 1).to(dev)
    wt = torch.from_numpy(w).view(-1, 1).to(dev)
    rt = torch.from_numpy(rel_full.astype("float32")).to(dev)
    dt = torch.from_numpy(day_id).to(dev)
    bounds = np.searchsorted(day_id, np.arange(len(uniq_dates) + 1))

    def _blocks(order):
        blocks, cur, n_rows = [], [], 0
        for d0_ in order:
            n0 = bounds[d0_ + 1] - bounds[d0_]
            if cur and n_rows + n0 > BATCH:
                blocks.append(np.concatenate(cur))
                cur, n_rows = [], 0
            cur.append(np.arange(bounds[d0_], bounds[d0_ + 1]))
            n_rows += n0
        if cur:
            blocks.append(np.concatenate(cur))
        return blocks

    n_days = len(uniq_dates)
    for ep in range(EPOCHS):
        perm = np.random.default_rng(seed * 1000 + ep).permutation(n_days)
        model.train()
        for idx in _blocks(perm):
            xb = torch.from_numpy(_norm(mat_tr[idx])).to(dev)
            idx_t = torch.from_numpy(idx).to(dev)
            opt.zero_grad()
            pred = model(xb)
            hb = (huber(pred, yt[idx_t]) * wt[idx_t]).sum() / wt[idx_t].sum()
            loss = 0.3 * hb + 0.7 * m44._lambda_ndcg_loss(pred, rt[idx_t], dt[idx_t])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(mat_va), 50_000):
            xb = torch.from_numpy(_norm(mat_va[i:i + 50_000])).to(dev)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out).ravel()


def _exec_eval(g37, board, va, score, pv, cal, codes, is_ev_by_dc, h=5) -> dict:
    di = {d: i for i, d in enumerate(cal)}
    ci_map = {c: i for i, c in enumerate(codes)}
    sc = np.full((len(cal), len(codes)), np.nan)
    pvm = np.zeros((len(cal), len(codes)))
    rows = va["date"].map(di).to_numpy()
    cols_ = va["code"].map(ci_map).to_numpy()
    ok = np.array([r in di and c in ci_map for r, c in zip(va["date"], va["code"])])
    sc[rows[ok], cols_[ok]] = score[ok]
    pvm[rows[ok], cols_[ok]] = pv[ok]
    g37.P_ENTRY_MIN = GATE
    board.set_topk(sc, pvm, board.tradable & np.isfinite(sc), K)
    topk = board.in_topk
    n_d = len(board.cal)

    def _ret(ci, i):
        entry = i + 1
        if entry >= n_d or not np.isfinite(board.nav[entry, ci]):
            return None
        if not bool(board.buyable[entry, ci]):
            return None
        c = [t for t in (board.exit_risk(ci, entry),
                         board.exit_rank(ci, entry, h)) if t is not None]
        sd = board.sell_day(ci, min(c) if c else None)
        if sd is None or not np.isfinite(board.nav[sd, ci]):
            return None
        return float(board.nav[sd, ci] / board.nav[entry, ci] - 1.0)

    rets, evs = [], []
    for i in range(n_d):
        dts = str(board.cal[i])
        for ci in np.flatnonzero(topk[i]):
            r = _ret(ci, i)
            if r is None:
                continue
            rets.append(r)
            evs.append(is_ev_by_dc.get((dts, str(board.codes[ci])), 0))
    if not rets:
        return {"n": 0}
    ret = np.asarray(rets)
    ev = np.asarray(evs)
    ev_r, ne_r = ret[ev == 1], ret[ev == 0]
    ev_m = float(ev_r.mean()) if len(ev_r) else 0.0
    ne_m = float(ne_r.mean()) if len(ne_r) else 0.0
    return {"n": int(len(ret)), "hit_rate": float(ev.mean()),
            "event_ret": ev_m, "non_event_ret": ne_m,
            "breakeven": float(-ne_m / (ev_m - ne_m)) if (ev_m - ne_m) > 1e-9 else None,
            "expected_net": float((ret - COST).mean())}


def main() -> int:
    global _COLS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 17, 27])
    ap.add_argument("--interactions", nargs="*", default=["none", "fm", "dense"],
                    choices=["none", "fm", "dense"])
    args = ap.parse_args()

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    m44 = _load("a44", "scripts/pipeline/44_model_design_loss.py")
    m54 = _load("a54", "scripts/pipeline/54_matrix_model.py")
    g37 = _load("g37", "scripts/pipeline/37_stage1_v2_exit_gap.py")
    gc = m33.group_columns()
    _COLS = sum((gc[g] for g in ab.GROUPS), [])
    LOG.info("49×20 矩阵：%d 特征 × %d 日", len(_COLS), MAX_L)

    exec_df = pd.concat([pd.read_parquet(g37.EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))
    cal_eval = cal_all[(cal_all >= "2023-01-01") & (cal_all <= "2024-12-31")]
    board = g37.Board(exec_df, cal_eval, codes)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"features": len(_COLS), "L": MAX_L,
                      "interactions": args.interactions, "seeds": args.seeds,
                      "gate": GATE,
                      "reference_flat49": {"ndcg@5": 0.5432, "exec_exp": 0.0022}},
           "cells": []}
    t0 = time.time()

    for seed in args.seeds:
        tr = m33.load_panel(TRAIN_YEARS, _COLS, sample=True, seed=seed,
                            split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(EVAL_YEARS, _COLS, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        LOG.info("seed=%d 训练/评估行：%d / %d", seed, len(tr), len(va))
        mat_tr = _lookup(tr[["code", "date"]])
        LOG.info("seed=%d 训练矩阵 %s（%.1f MB）", seed, mat_tr.shape,
                 mat_tr.nbytes / 1e6)
        mat_va = _lookup(va[["code", "date"]])
        LOG.info("seed=%d 评估矩阵 %s（%.1f MB）", seed, mat_va.shape,
                 mat_va.nbytes / 1e6)

        aux = m33._aux_models(tr, _COLS, seed)
        pv, _ = m33.aux_predict(aux, va, _COLS)
        is_ev_va = ((va["can_enter"].to_numpy() == 1)
                    & (va["event_observed"].to_numpy() == 1)
                    & (va["is_stuck"].to_numpy() == 0)).astype(int)
        is_ev_by_dc = {(str(d), str(c)): int(e)
                       for d, c, e in zip(va["date"], va["code"], is_ev_va)}

        for inter in args.interactions:
            t1 = time.time()
            LOG.info("seed=%d interaction=%s 训练…", seed, inter)
            score = _train(m44, m54, tr, va, mat_tr, mat_va, inter, seed)
            nd = m33.evaluate(pd.Series(score.astype("float32")),
                              va[ab.EVAL_TARGET], va["date"])
            ric = nd.get("rank_ic")
            ic = (float(ric.get("mean") or 0) if isinstance(ric, dict)
                  else float(ric or 0))
            dv = va.copy()
            dv["_s"] = score
            hits = []
            for _, g in dv.groupby("date", sort=False):
                top = g.nlargest(K, "_s")
                hits.append(((top["can_enter"] == 1) & (top["event_observed"] == 1)
                             & (top["is_stuck"] == 0)).mean())
            ex = _exec_eval(g37, board, va, score, pv, cal_eval, codes, is_ev_by_dc)
            cell = {"seed": seed, "interaction": inter,
                    "ndcg@5": nd["ndcg@5"]["mean"], "rank_ic": ic,
                    "hit_nogate": round(float(np.mean(hits)), 4),
                    "exec": ex, "seconds": round(time.time() - t1, 1)}
            out["cells"].append(cell)
            LOG.info("seed=%d %s NDCG=%.4f IC=%.4f hit=%.3f | exec hit=%.3f "
                     "exp=%+.4f (%.0fs)", seed, inter, nd["ndcg@5"]["mean"], ic,
                     cell["hit_nogate"], ex.get("hit_rate", 0),
                     ex.get("expected_net", 0), time.time() - t1)
        del mat_tr, mat_va

    out["seconds"] = round(time.time() - t0, 1)
    p = cfg.META_DIR / "matrix49.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
