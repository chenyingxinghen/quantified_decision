"""53：时序信息探针 —— 单日快照 vs 近 5 日截面序列（GRU）。

背景：当前所有模型（MLP/NAM/Transformer/TabNet）的输入都是**单个交易日**的截面快照，
时序信息只存在于手工特征里（ret_20、r2_20、ts_pos_250 等），架构本身没有时间维度。

本实验直接检验「历史路径是否带来超出快照的增量」：
- 12 个核心特征的 `_cs` 截面分位（覆盖动量/波动/拥挤/位置/市场敏感度）；
- snapshot：只用 T 日的 12 个 _cs（= 对照基线）；
- temporal：T-4..T 共 5 日的 12 个 _cs → GRU(32) → 末状态 → 线性；
- 两者同损失（全池加权 Huber + 0.7·LambdaNDCG2@5）、同 epoch、同种子、同评估口径。

若 temporal 在 NDCG 与成交层均高于 snapshot，说明时序结构有价值、值得继续投入；
若持平/更低，说明现有手工特征已把路径信息榨干，架构层面的时序建模无增量。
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

LOG = common.get_logger("temporal_probe", "temporal_probe.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
SEQ_LEN = 5
BASE_FEATURES = ["ret_5", "ret_20", "ret_60", "r2_20", "dist_high20", "turn_rel20",
                 "vol20", "resid_vol20", "up_ratio_20", "ts_pos_250",
                 "breadth_sens60", "amp_expand"]
CS_COLS = [f + "_cs" for f in BASE_FEATURES]
W_NEG = 1.0
GATE = 0.4
K = 5
COST = cfg.BUY_COST + cfg.SELL_COST
EPOCHS = 32
BATCH = 8192
LR = 1e-3


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_sequences() -> dict[str, np.ndarray]:
    """为每个交易日构建 (code, SEQ_LEN, 12) 序列数组；跨年滞后用前一年接续。"""
    seq_by_year: dict[int, dict] = {}
    all_years = sorted(set(TRAIN_YEARS + EVAL_YEARS))
    for y in all_years:
        parts = []
        for yy in (y - 1, y):
            p = cfg.FEATURES_DIR / f"features_{yy}.parquet"
            if p.exists():
                d = pd.read_parquet(p, columns=["code", "date"] + CS_COLS)
                d["date"] = d["date"].astype(str)
                parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        d = d.sort_values(["code", "date"]).reset_index(drop=True)
        arr = d[CS_COLS].to_numpy(dtype="float32")
        n = len(d)
        out = np.full((n, SEQ_LEN, len(CS_COLS)), np.nan, dtype="float32")
        out[:, -1, :] = arr
        g = d.groupby("code", sort=False)
        for lag in range(1, SEQ_LEN):
            out[:, SEQ_LEN - 1 - lag, :] = g[CS_COLS].shift(lag).to_numpy(dtype="float32")
        keep = d["date"].str.slice(0, 4).astype(int) == y
        d = d[keep].reset_index(drop=True)
        out = out[keep.to_numpy()]
        seq_by_year[y] = {"date": d["date"].to_numpy(), "code": d["code"].to_numpy(),
                          "seq": out}
        LOG.info("年份 %d 序列构建完成：%d 行 × %d×%d", y, len(d), SEQ_LEN, len(CS_COLS))
    return seq_by_year


def _lookup(seq_by_year, keys: pd.DataFrame) -> np.ndarray:
    """按 (code,date) 从年度序列中取行。"""
    outs = []
    for y in sorted({int(d[:4]) for d in keys["date"]}):
        sub = keys[keys["date"].str.slice(0, 4).astype(int) == y]
        rec = seq_by_year[y]
        idx = pd.MultiIndex.from_arrays([rec["code"], rec["date"]])
        pos = idx.get_indexer(pd.MultiIndex.from_arrays([sub["code"].to_numpy(),
                                                         sub["date"].to_numpy()]))
        if (pos < 0).any():
            LOG.warning("年份 %d 有 %d 行缺序列", y, int((pos < 0).sum()))
            pos = np.clip(pos, 0, len(rec["seq"]) - 1)
        outs.append(rec["seq"][pos])
    return np.concatenate(outs) if outs else np.zeros((0, SEQ_LEN, len(CS_COLS)), "float32")


def _train(tr, va, seq_tr: np.ndarray, seq_va: np.ndarray, mode: str, seed: int,
           m44) -> np.ndarray:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    if mode == "snapshot":
        Xtr = seq_tr[:, -1, :]
        Xe = seq_va[:, -1, :]
    else:
        Xtr = seq_tr
        Xe = seq_va

    flat_tr = Xtr.reshape(-1, Xtr.shape[-1]) if mode == "temporal" else Xtr
    mu = np.nanmean(flat_tr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")
    # 必须用 nanstd：原始数组含 NaN，普通 std 会让整列变 NaN → 该列被清零
    sd = np.nanstd(flat_tr, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0).astype("float32")

    def _std(X):
        X = np.where(np.isfinite(X), X, mu) if X.ndim == 2 else \
            np.where(np.isfinite(X), X, mu[None, None, :])
        return ((X - mu) / sd).astype("float32")

    Xtr = _std(Xtr)
    Xe = _std(Xe)
    Xtr = np.nan_to_num(Xtr, nan=0.0)
    Xe = np.nan_to_num(Xe, nan=0.0)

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

    if mode == "snapshot":
        model = nn.Sequential(nn.Linear(len(CS_COLS), 64), nn.ReLU(),
                              nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    else:
        class GRUModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(input_size=len(CS_COLS), hidden_size=32,
                                  num_layers=1, batch_first=True)
                self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

            def forward(self, x):
                _, h = self.gru(x)
                return self.head(h[-1])
        model = GRUModel()

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    huber = nn.HuberLoss(delta=0.05, reduction="none")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    Xt = torch.from_numpy(np.ascontiguousarray(Xtr)).to(dev)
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
            opt.zero_grad()
            pred = model(Xt[idx_t])
            hb = (huber(pred, yt[idx_t]) * wt[idx_t]).sum() / wt[idx_t].sum()
            loss = 0.3 * hb + 0.7 * m44._lambda_ndcg_loss(pred, rt[idx_t], dt[idx_t])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Xe), 200_000):
            xb = torch.from_numpy(np.ascontiguousarray(Xe[i:i + 200_000])).to(dev)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 17, 27])
    args = ap.parse_args()

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    m44 = _load("a44", "scripts/pipeline/44_model_design_loss.py")
    g37 = _load("g37", "scripts/pipeline/37_stage1_v2_exit_gap.py")

    LOG.info("构建 %d 日截面序列（%d 特征）…", SEQ_LEN, len(CS_COLS))
    seq_by_year = _build_sequences()

    exec_df = pd.concat([pd.read_parquet(g37.EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))
    cal_eval = cal_all[(cal_all >= "2023-01-01") & (cal_all <= "2024-12-31")]
    board = g37.Board(exec_df, cal_eval, codes)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"seq_len": SEQ_LEN, "features": BASE_FEATURES,
                      "seeds": args.seeds, "gate": GATE, "epochs": EPOCHS},
           "cells": []}
    t0 = time.time()

    for seed in args.seeds:
        tr = m33.load_panel(TRAIN_YEARS, CS_COLS, sample=True, seed=seed,
                            split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(EVAL_YEARS, CS_COLS, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        seq_tr = _lookup(seq_by_year, tr[["code", "date"]])
        seq_va = _lookup(seq_by_year, va[["code", "date"]])
        LOG.info("seed=%d 序列就绪 train=%s eval=%s", seed, seq_tr.shape, seq_va.shape)

        aux = m33._aux_models(tr, CS_COLS, seed)
        pv, _ = m33.aux_predict(aux, va, CS_COLS)
        is_ev_va = ((va["can_enter"].to_numpy() == 1)
                    & (va["event_observed"].to_numpy() == 1)
                    & (va["is_stuck"].to_numpy() == 0)).astype(int)
        is_ev_by_dc = {(str(d), str(c)): int(e)
                       for d, c, e in zip(va["date"], va["code"], is_ev_va)}

        for mode in ("snapshot", "temporal"):
            t1 = time.time()
            LOG.info("seed=%d mode=%s 训练…", seed, mode)
            score = _train(tr, va, seq_tr, seq_va, mode, seed, m44)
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
    p = cfg.META_DIR / "temporal_probe.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
