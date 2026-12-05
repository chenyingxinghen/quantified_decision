"""56：序列化增量检验 —— 在同一 49 列输入上，叠加 12 特征×20 日序列是否有增量。

背景：54 号的矩阵模型只用了 12 个特征，与扁平 49 列不可比；「序列化截断长窗」的解释是错的
（ret_60/ts_pos_250 的每个日值本来就覆盖其完整窗口）。本实验做特征对齐的严格对照：

- flat   : 49 列 `_cs` 单日快照 → MLP(64,32)（= 52 号口径，梯度裁剪 5.0）
- hybrid : 49 列单日快照 + 12 核心特征的 20 日序列（depthwise 时序卷积 → 逐特征池化 36 维）
           → 拼成 85 维 → MLP(64,32)

同损失（全池加权 Huber + 0.7·LambdaNDCG2@5）、32 epoch、3 种子、同一评估口径。
若 hybrid ≈ flat，说明「在已有滚动摘要之上再给原始摘要序列」没有新增信息；
若 hybrid < flat，说明序列编码器在本数据上是噪声源。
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

LOG = common.get_logger("seq_increment", "seq_increment.log")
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


def _train(m44, tr, va, flat_cols, seq_tr, seq_va, mode, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    F_flat = len(flat_cols)
    Xf_tr = tr[flat_cols].to_numpy(dtype="float32")
    Xf_va = va[flat_cols].to_numpy(dtype="float32")
    mu = np.nanmean(Xf_tr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")
    sd = np.nanstd(Xf_tr, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0).astype("float32")
    Xf_tr = np.where(np.isfinite(Xf_tr), Xf_tr, mu)
    Xf_va = np.where(np.isfinite(Xf_va), Xf_va, mu)
    Xf_tr = ((Xf_tr - mu) / sd).astype("float32")
    Xf_va = ((Xf_va - mu) / sd).astype("float32")

    if mode == "hybrid":
        Fs = seq_tr.shape[1]
        smu = np.nanmean(seq_tr, axis=(0, 2))
        smu = np.where(np.isfinite(smu), smu, 0.0).astype("float32")
        ssd = np.nanstd(seq_tr, axis=(0, 2))
        ssd = np.where(np.isfinite(ssd) & (ssd > 0), ssd, 1.0).astype("float32")

    y = tr["energy_label"].to_numpy(dtype="float32")
    y = np.where(np.isfinite(y), y, 0.0).astype("float32")
    is_ev = ((tr["event_observed"].to_numpy() == 1)
             & (tr["is_stuck"].to_numpy() == 0)).astype("float32")
    w = np.where(is_ev > 0, 1.0, W_NEG).astype("float32")
    dates_tr = tr["date"].astype(str).to_numpy()
    srt = np.argsort(dates_tr, kind="stable")
    Xf_tr, y, w = Xf_tr[srt], y[srt], w[srt]
    seq_tr = seq_tr[srt]
    dates_tr = dates_tr[srt]
    uniq_dates, day_id = np.unique(dates_tr, return_inverse=True)
    day_id = day_id.astype(np.int64)
    rel_full = m44._relevance(dates_tr, y, 5)

    if mode == "flat":
        model = nn.Sequential(nn.Linear(F_flat, 64), nn.ReLU(),
                              nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    else:
        class Hybrid(nn.Module):
            def __init__(self):
                super().__init__()
                Fs_ = seq_tr.shape[1]
                self.chan = 4
                self.temporal = nn.Sequential(
                    nn.Conv1d(Fs_, Fs_ * self.chan, 5, padding=2, groups=Fs_), nn.ReLU(),
                    nn.Conv1d(Fs_ * self.chan, Fs_ * self.chan, 3, padding=1, groups=Fs_),
                    nn.ReLU())
                pool_dim = self.chan * 3
                self.seq_head = nn.Sequential(nn.Linear(Fs_ * pool_dim, 32), nn.ReLU())
                self.mlp = nn.Sequential(nn.Linear(F_flat + 32, 64), nn.ReLU(),
                                         nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

            def forward(self, xf, xs):
                B, Fs_, L_ = xs.shape
                h = self.temporal(xs).view(B, Fs_, self.chan, L_)
                emb = torch.cat([h.mean(-1), h.max(-1).values, h[..., -1]], dim=-1)
                z = self.seq_head(emb.reshape(B, -1))
                return self.mlp(torch.cat([xf, z], dim=1))
        model = Hybrid()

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
            idx_t = torch.from_numpy(idx).to(dev)
            xf = torch.from_numpy(np.ascontiguousarray(Xf_tr[idx])).to(dev)
            opt.zero_grad()
            if mode == "hybrid":
                xs_np = np.nan_to_num((seq_tr[idx] - smu[None, :, None]) /
                                      ssd[None, :, None], nan=0.0).astype("float32")
                pred = model(xf, torch.from_numpy(xs_np).to(dev))
            else:
                pred = model(xf)
            hb = (huber(pred, yt[idx_t]) * wt[idx_t]).sum() / wt[idx_t].sum()
            loss = 0.3 * hb + 0.7 * m44._lambda_ndcg_loss(pred, rt[idx_t], dt[idx_t])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xf_va), 100_000):
            xf = torch.from_numpy(np.ascontiguousarray(Xf_va[i:i + 100_000])).to(dev)
            if mode == "hybrid":
                if not hasattr(_train, "_cached_seq"):
                    _train._cached_seq = np.nan_to_num(
                        (seq_va - smu[None, :, None]) / ssd[None, :, None],
                        nan=0.0).astype("float32")
                xs = torch.from_numpy(_train._cached_seq[i:i + 100_000]).to(dev)
                out.append(model(xf, xs).cpu().numpy())
            else:
                out.append(model(xf).cpu().numpy())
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 17, 27])
    args = ap.parse_args()

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    m44 = _load("a44", "scripts/pipeline/44_model_design_loss.py")
    m54 = _load("a54", "scripts/pipeline/54_matrix_model.py")
    g37 = _load("g37", "scripts/pipeline/37_stage1_v2_exit_gap.py")
    gc = m33.group_columns()
    flat_cols = sum((gc[g] for g in ab.GROUPS), [])
    seq_cols = m54.CS_COLS
    LOG.info("扁平 %d 列；序列 %d 特征 × %d 日", len(flat_cols), len(seq_cols), m54.MAX_L)

    exec_df = pd.concat([pd.read_parquet(g37.EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))
    cal_eval = cal_all[(cal_all >= "2023-01-01") & (cal_all <= "2024-12-31")]
    board = g37.Board(exec_df, cal_eval, codes)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"flat_cols": len(flat_cols), "seq_features": len(seq_cols),
                      "seq_len": m54.MAX_L, "seeds": args.seeds, "gate": GATE,
                      "modes": ["flat", "hybrid"]},
           "cells": []}
    t0 = time.time()

    for seed in args.seeds:
        tr = m33.load_panel(TRAIN_YEARS, flat_cols, sample=True, seed=seed,
                            split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(EVAL_YEARS, flat_cols, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        LOG.info("seed=%d 构建序列（%d 行）…", seed, len(tr))
        seq_tr = m54._lookup_matrices(tr[["code", "date"]])
        seq_va = m54._lookup_matrices(va[["code", "date"]])

        aux = m33._aux_models(tr, flat_cols, seed)
        pv, _ = m33.aux_predict(aux, va, flat_cols)
        is_ev_va = ((va["can_enter"].to_numpy() == 1)
                    & (va["event_observed"].to_numpy() == 1)
                    & (va["is_stuck"].to_numpy() == 0)).astype(int)
        is_ev_by_dc = {(str(d), str(c)): int(e)
                       for d, c, e in zip(va["date"], va["code"], is_ev_va)}

        for mode in ("flat", "hybrid"):
            t1 = time.time()
            LOG.info("seed=%d mode=%s 训练…", seed, mode)
            score = _train(m44, tr, va, flat_cols, seq_tr, seq_va, mode, seed)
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
            cell = {"seed": seed, "mode": mode, "ndcg@5": nd["ndcg@5"]["mean"],
                    "rank_ic": ic, "hit_nogate": round(float(np.mean(hits)), 4),
                    "exec": ex, "seconds": round(time.time() - t1, 1)}
            out["cells"].append(cell)
            LOG.info("seed=%d mode=%s NDCG=%.4f IC=%.4f hit=%.3f | exec hit=%.3f "
                     "exp=%+.4f (%.0fs)", seed, mode, nd["ndcg@5"]["mean"], ic,
                     cell["hit_nogate"], ex.get("hit_rate", 0),
                     ex.get("expected_net", 0), time.time() - t1)

    out["seconds"] = round(time.time() - t0, 1)
    p = cfg.META_DIR / "seq_increment.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
