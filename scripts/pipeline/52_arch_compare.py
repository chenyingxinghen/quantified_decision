"""52：架构对照（同输入/同损失/同口径）+ 「加因子」可验性检验。

问题一：容量足够时，换架构（非全连接）是否有提升？
  四种架构，完全相同的 49 列 POOL 输入、全池加权 Huber+0.7NDCG 损失、32 epoch、静态 2009–2022 训练：
  - mlp        : 基线（49→64→32→1）
  - nam        : 神经加性模型（每特征一个浅子网 + 共享截距，无手工交互，交互由 2 层输出前的小 MLP 承担）
  - transformer: 日截面序列（每个样本的特征序列 → 1 层多头自注意力 → 池化 → 1）
  - tabnet     : 注意力特征选择（4 步 sequential attention 决策）

问题二：训练稳定后，加更多因子是否容易验证？
  在同一 mlp 架构下比较三组输入：
  - 49 POOL（当前）
  - 49 + RG 4（被列级冗余剔除的重复列）
  - 49 + RG 4 + 全部已证伪族（A/A′/B/C/D/E/K 的非冗余列，约 +30 列）
  若「加因子」的 Δ 在成交层仍测不出来（与历史结论一致），说明瓶颈在信噪比而不是验证流程；
  若某组显著，则说明此前证伪的因子族中有被错误排除的信息。

评估：NDCG@5 + 成交层逐笔期望（p_valid≥0.4 独立 LR 门控，B|H=5）。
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

LOG = common.get_logger("arch_compare", "arch_compare.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
W_NEG = 1.0
GATE = 0.4
K = 5
COST = cfg.BUY_COST + cfg.SELL_COST
EPOCHS = 32
BATCH = 8192
LR = 1e-3
HUBER_DELTA = 0.05
ARCHS = ["mlp", "nam", "transformer", "tabnet"]
FEATURE_SETS = ["pool", "pool_rg", "pool_rg_all"]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _all_feature_sets() -> dict[str, list[str]]:
    fg = json.loads((cfg.META_DIR / "feature_groups.json").read_text(encoding="utf-8"))
    pool = [c["column"] + "_cs" for c in fg["columns"] if c["status"] == "POOL"]
    rg = [c["column"] + "_cs" for c in fg["columns"] if c["status"] == "REDUNDANT"]
    # 全部已证伪族的非冗余列：直接取特征面板里所有 _cs 列减去 POOL/RG
    import pyarrow.parquet as pq
    cols = pq.read_schema(cfg.FEATURES_DIR / "features_2023.parquet").names
    seen = set(pool) | set(rg)
    extra = [c for c in cols if c.endswith("_cs") and c not in seen]
    return {"pool": pool, "pool_rg": pool + rg, "pool_rg_all": pool + rg + extra}


def _train_arch(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str], arch: str,
                seed: int) -> np.ndarray:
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
    # relevance 用 44 号的实现
    m44 = _load("a44", "scripts/pipeline/44_model_design_loss.py")
    rel_full = m44._relevance(dates_tr, y, 5)

    d_in = Xtr.shape[1]
    if arch == "mlp":
        model = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(),
                              nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
    elif arch == "nam":
        # 每个特征一个子网（8 隐元），输出相加；再加一个 2 层小 MLP 处理交互
        class NAM(nn.Module):
            def __init__(self):
                super().__init__()
                self.subnets = nn.ModuleList([nn.Sequential(
                    nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 1)) for _ in range(d_in)])
                self.bias = nn.Parameter(torch.zeros(1))
                self.inter = nn.Sequential(nn.Linear(d_in, 32), nn.ReLU(),
                                           nn.Linear(32, 1))

            def forward(self, x):
                z = sum(s(x[:, i:i + 1]) for i, s in enumerate(self.subnets))
                return z + self.bias + 0.1 * self.inter(x)
        model = NAM()
    elif arch == "transformer":
        class Trans(nn.Module):
            def __init__(self):
                super().__init__()
                self.inp = nn.Linear(1, 16)          # 每个特征投影成 token
                layer = nn.TransformerEncoderLayer(d_model=16, nhead=4, dim_feedforward=32,
                                                   dropout=0.0, batch_first=True)
                self.enc = nn.TransformerEncoder(layer, num_layers=1)
                self.out = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1))

            def forward(self, x):
                h = self.inp(x.unsqueeze(-1))         # (B, d_in, 16)
                h = self.enc(h)
                return self.out(h.mean(dim=1))
        model = Trans()
    elif arch == "tabnet":
        class TabNetLite(nn.Module):
            """简化 TabNet：4 步 sequential attention 选特征，每步经共享 MLP 再累加。"""
            def __init__(self):
                super().__init__()
                self.att = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, d_in))
                self.fc = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(),
                                        nn.Linear(64, 32), nn.ReLU())
                self.head = nn.Linear(32, 1)

            def forward(self, x):
                h = torch.zeros(x.shape[0], 32, device=x.device)
                for _ in range(4):
                    m = torch.softmax(self.att(h), dim=1) * x
                    h = h + self.fc(m)
                return self.head(h)
        model = TabNetLite()
    else:
        raise ValueError(arch)

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    huber = nn.HuberLoss(delta=HUBER_DELTA, reduction="none")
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


def _exec_eval(m33, g37, board, va, score, pv, cal, codes, is_ev_by_dc, h=5) -> dict:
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
    ap.add_argument("--archs", nargs="*", default=ARCHS)
    ap.add_argument("--feature-sets", nargs="*", default=["pool"])
    args = ap.parse_args()

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    g37 = _load("g37", "scripts/pipeline/37_stage1_v2_exit_gap.py")
    fsets = _all_feature_sets()
    for k, v in fsets.items():
        LOG.info("特征集 %s: %d 列", k, len(v))

    exec_df = pd.concat([pd.read_parquet(g37.EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))
    cal_eval = cal_all[(cal_all >= "2023-01-01") & (cal_all <= "2024-12-31")]
    board = g37.Board(exec_df, cal_eval, codes)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"archs": args.archs, "feature_sets": args.feature_sets,
                      "seeds": args.seeds, "gate": GATE, "epochs": EPOCHS,
                      "fill_order": "score",
                      "baselines": {"mlp_49_loss30": {"ndcg@5": 0.5233, "exec_exp": 0.0004}}},
           "cells": []}
    t0 = time.time()

    for fset in args.feature_sets:
        cols = fsets[fset]
        for seed in args.seeds:
            tr = m33.load_panel(TRAIN_YEARS, cols, sample=True, seed=seed,
                                split_end=ab.SPLIT["train_end"], pool="all")
            va = m33.load_panel(EVAL_YEARS, cols, sample=False, seed=seed,
                                split_end=ab.SPLIT["val_end"], pool="all")
            aux = m33._aux_models(tr, cols, seed)
            pv, _ = m33.aux_predict(aux, va, cols)
            is_ev_va = ((va["can_enter"].to_numpy() == 1)
                        & (va["event_observed"].to_numpy() == 1)
                        & (va["is_stuck"].to_numpy() == 0)).astype(int)
            is_ev_by_dc = {(str(d), str(c)): int(e)
                           for d, c, e in zip(va["date"], va["code"], is_ev_va)}
            for arch in args.archs:
                t1 = time.time()
                LOG.info("fset=%s seed=%d arch=%s 训练…", fset, seed, arch)
                score = _train_arch(tr, va, cols, arch, seed)
                nd = m33.evaluate(pd.Series(score.astype("float32")),
                                  va[ab.EVAL_TARGET], va["date"])
                ric = nd.get("rank_ic")
                ic = float(ric.get("mean", 0)) if isinstance(ric, dict) else float(ric or 0)
                dv = va.copy()
                dv["_s"] = score
                hits = []
                for _, g in dv.groupby("date", sort=False):
                    top = g.nlargest(K, "_s")
                    hits.append(((top["can_enter"] == 1) & (top["event_observed"] == 1)
                                 & (top["is_stuck"] == 0)).mean())
                ex = _exec_eval(m33, g37, board, va, score, pv, cal_eval, codes, is_ev_by_dc)
                cell = {"feature_set": fset, "n_cols": len(cols), "seed": seed,
                        "arch": arch, "ndcg@5": nd["ndcg@5"]["mean"], "rank_ic": ic,
                        "hit_nogate": round(float(np.mean(hits)), 4), "exec": ex,
                        "seconds": round(time.time() - t1, 1)}
                out["cells"].append(cell)
                LOG.info("fset=%s seed=%d arch=%s NDCG=%.4f IC=%.4f hit=%.3f | "
                         "exec hit=%.3f exp=%+.4f (%.0fs)", fset, seed, arch,
                         nd["ndcg@5"]["mean"], ic, cell["hit_nogate"],
                         ex.get("hit_rate", 0), ex.get("expected_net", 0),
                         time.time() - t1)

    out["seconds"] = round(time.time() - t0, 1)
    tag = f"{'-'.join(args.archs)}_{'-'.join(args.feature_sets)}"
    p = cfg.META_DIR / f"arch_compare_{tag}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
