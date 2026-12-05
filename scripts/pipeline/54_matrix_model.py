"""54：矩阵输入模型（特征×历史，列间时序不交互 + 稀疏交互）。

用户设计要点：
1. 输入是矩阵 X ∈ (F, L)：各特征自己的历史序列；
2. **不同列的特征时序不可交互**：时序编码器按特征通道独立（depthwise conv，
   权重跨特征共享），时间轴上不混合列；
3. 稀疏交互放在**汇总之后**：逐特征加性分数 + 低秩因子分解（FM）交互项。

对照（同 12 核心特征、同损失、同口径，来自 53 号）：
snapshot 单日快照 NDCG 0.5148 / 成交期望 +0.0011。
本实验 L=5 与 L=20 两档，检验「更长的逐列历史 + 稀疏交互」是否带来增量。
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

LOG = common.get_logger("matrix_model", "matrix_model.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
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
MAX_L = 20


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_YEAR_FEATS: dict[int, pd.DataFrame] = {}


def _year_feats(y: int) -> pd.DataFrame:
    if y in _YEAR_FEATS:
        return _YEAR_FEATS[y]
    p = cfg.FEATURES_DIR / f"features_{y}.parquet"
    if not p.exists():
        d = pd.DataFrame(columns=["code", "date"] + CS_COLS)
    else:
        d = pd.read_parquet(p, columns=["code", "date"] + CS_COLS)
        d["date"] = d["date"].astype(str)
    _YEAR_FEATS[y] = d
    return d


def _year_matrix(y: int) -> tuple[pd.DataFrame, np.ndarray]:
    """构建第 y 年的完整矩阵 (n, F, MAX_L)；用 y-1 年补历史。"""
    parts = []
    for yy in (y - 1, y):
        d = _year_feats(yy)
        if len(d):
            parts.append(d)
    d = pd.concat(parts, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    n, F = len(d), len(CS_COLS)
    out = np.full((n, F, MAX_L), np.nan, dtype="float32")
    g = d.groupby("code", sort=False)
    for fi, c in enumerate(CS_COLS):
        out[:, fi, MAX_L - 1] = d[c].to_numpy(dtype="float32")
        for lag in range(1, MAX_L):
            out[:, fi, MAX_L - 1 - lag] = g[c].shift(lag).to_numpy(dtype="float32")
    keep = d["date"].str.slice(0, 4).astype(int).to_numpy() == y
    return d[keep].reset_index(drop=True), out[keep]


def _lookup_matrices(keys: pd.DataFrame) -> np.ndarray:
    """按 keys 的 (code,date) 顺序返回 (N, F, MAX_L)。"""
    out = np.zeros((len(keys), len(CS_COLS), MAX_L), dtype="float32")
    years = sorted({int(dt[:4]) for dt in keys["date"]})
    for y in years:
        sel = np.flatnonzero(keys["date"].str.slice(0, 4).astype(int).to_numpy() == y)
        if len(sel) == 0:
            continue
        rec, mat = _year_matrix(y)
        idx = pd.MultiIndex.from_arrays([rec["code"], rec["date"]])
        pos = idx.get_indexer(pd.MultiIndex.from_arrays(
            [keys["code"].to_numpy()[sel], keys["date"].to_numpy()[sel]]))
        miss = int((pos < 0).sum())
        if miss:
            LOG.warning("年份 %d 缺矩阵行 %d", y, miss)
            pos = np.clip(pos, 0, len(mat) - 1)
        out[sel] = mat[pos]
    return out


class MatrixNet:
    @staticmethod
    def build(F: int, L: int, interaction: str = "fm"):
        import torch
        from torch import nn

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.F = F
                self.chan = 4
                self.interaction = interaction
                self.temporal = nn.Sequential(
                    nn.Conv1d(F, F * self.chan, 5, padding=2, groups=F), nn.ReLU(),
                    nn.Conv1d(F * self.chan, F * self.chan, 3, padding=1, groups=F), nn.ReLU())
                self.pool_dim = self.chan * 3
                self.s_mlp = nn.Sequential(nn.Linear(self.pool_dim, 16), nn.ReLU(),
                                           nn.Linear(16, 1))
                if interaction == "fm":
                    self.p_proj = nn.Linear(self.pool_dim, 8)
                elif interaction == "dense":
                    self.dense = nn.Sequential(
                        nn.Linear(F * self.pool_dim, 64), nn.ReLU(),
                        nn.Linear(64, 1))
                elif interaction != "none":
                    raise ValueError(f"未知 interaction: {interaction}")

            def forward(self, x):
                B, _, L_ = x.shape
                h = self.temporal(x).view(B, self.F, self.chan, L_)
                mean = h.mean(-1)
                mx = h.max(-1).values
                last = h[..., -1]
                emb = torch.cat([mean, mx, last], dim=-1)      # (B,F,pool)
                s = self.s_mlp(emb).squeeze(-1).sum(-1)        # 加性部分（逐特征，无交互）
                if self.interaction == "none":
                    return s.unsqueeze(-1)
                if self.interaction == "fm":
                    p = self.p_proj(emb)                           # (B,F,fm)
                    ps = p.sum(1)
                    fm = 0.5 * ((ps * ps) - (p * p).sum(1)).sum(-1)  # 低秩稀疏交互
                    return (s + fm).unsqueeze(-1)
                # dense：全交互
                flat = emb.reshape(B, -1)
                return (s + self.dense(flat).squeeze(-1)).unsqueeze(-1)

        return _Net()


def _train(m44, tr, va, mat_tr: np.ndarray, mat_va: np.ndarray, L: int,
           seed: int, interaction: str = "fm") -> np.ndarray:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    Xtr = mat_tr[:, :, MAX_L - L:].copy()
    Xe = mat_va[:, :, MAX_L - L:].copy()
    # 逐特征标准化（跨时间与样本），NaN 填 0
    flat = Xtr.reshape(-1, Xtr.shape[1])
    mu = np.nanmean(flat, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")
    sd = np.nanstd(flat, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0).astype("float32")

    def _std(X):
        X = np.where(np.isfinite(X), X, mu[None, :, None])
        return ((X - mu[None, :, None]) / sd[None, :, None]).astype("float32")

    Xtr, Xe = _std(Xtr), _std(Xe)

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

    model = MatrixNet.build(len(CS_COLS), L, interaction)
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
            xb = torch.from_numpy(np.ascontiguousarray(Xtr[idx])).to(dev)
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
        for i in range(0, len(Xe), 100_000):
            xb = torch.from_numpy(np.ascontiguousarray(Xe[i:i + 100_000])).to(dev)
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
    global EPOCHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[7, 17, 27])
    ap.add_argument("--lengths", nargs="*", type=int, default=[5, 20])
    ap.add_argument("--interactions", nargs="*", default=["none", "fm", "dense"],
                    choices=["none", "fm", "dense"])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    EPOCHS = args.epochs

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    m44 = _load("a44", "scripts/pipeline/44_model_design_loss.py")
    g37 = _load("g37", "scripts/pipeline/37_stage1_v2_exit_gap.py")

    exec_df = pd.concat([pd.read_parquet(g37.EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))
    cal_eval = cal_all[(cal_all >= "2023-01-01") & (cal_all <= "2024-12-31")]
    board = g37.Board(exec_df, cal_eval, codes)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"features": BASE_FEATURES, "lengths": args.lengths,
                      "seeds": args.seeds, "gate": GATE, "epochs": EPOCHS,
                      "reference_snapshot": {"ndcg@5": 0.5148, "exec_exp": 0.0011,
                                             "hit_nogate": 0.486}},
           "cells": []}
    t0 = time.time()

    for seed in args.seeds:
        tr = m33.load_panel(TRAIN_YEARS, CS_COLS, sample=True, seed=seed,
                            split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(EVAL_YEARS, CS_COLS, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        LOG.info("seed=%d 构建训练矩阵（%d 行）…", seed, len(tr))
        mat_tr = _lookup_matrices(tr[["code", "date"]])
        LOG.info("seed=%d 构建评估矩阵（%d 行）…", seed, len(va))
        mat_va = _lookup_matrices(va[["code", "date"]])

        aux = m33._aux_models(tr, CS_COLS, seed)
        pv, _ = m33.aux_predict(aux, va, CS_COLS)
        is_ev_va = ((va["can_enter"].to_numpy() == 1)
                    & (va["event_observed"].to_numpy() == 1)
                    & (va["is_stuck"].to_numpy() == 0)).astype(int)
        is_ev_by_dc = {(str(d), str(c)): int(e)
                       for d, c, e in zip(va["date"], va["code"], is_ev_va)}

        for L in args.lengths:
            for inter in args.interactions:
                t1 = time.time()
                LOG.info("seed=%d L=%d interaction=%s 训练…", seed, L, inter)
                score = _train(m44, tr, va, mat_tr, mat_va, L, seed, inter)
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
                cell = {"seed": seed, "L": L, "interaction": inter,
                        "ndcg@5": nd["ndcg@5"]["mean"],
                        "rank_ic": ic, "hit_nogate": round(float(np.mean(hits)), 4),
                        "exec": ex, "seconds": round(time.time() - t1, 1)}
                out["cells"].append(cell)
                LOG.info("seed=%d L=%d %s NDCG=%.4f IC=%.4f hit=%.3f | exec hit=%.3f "
                         "exp=%+.4f (%.0fs)", seed, L, inter, nd["ndcg@5"]["mean"], ic,
                         cell["hit_nogate"], ex.get("hit_rate", 0),
                         ex.get("expected_net", 0), time.time() - t1)

    out["seconds"] = round(time.time() - t0, 1)
    p = cfg.META_DIR / "matrix_model.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
