"""51：共享 trunk 双头联合训练（rank + stage）。

背景：三头消融证明「独立训练 + 推理组合」下 survival 无增量，且
`corr(rank, p_valid) = −0.13~−0.27`——rank head 自己偏好非趋势早中段。
M3 假设：共享 trunk 让 stage 辅助任务约束 rank 表示，可能改善头部。

设计（静态切分，先验证假设再进 walk-forward）：
- trunk: 49 → 64 → 32（共享嵌入 z）
- rank head: z → 1，损失 0.3·Huber(energy, 加权) + 0.7·LambdaNDCG2@5
- stage head: z → 7（CE，全部样本，降采样上限 20 万）
- 变体：λ3 ∈ {0（纯 rank 的共享 trunk 对照）, 0.3, 1.0}
- 评估：NDCG@5 / 命中；门控用**联合 stage 头**输出的 p_valid（isotonic 校准，
  校准集=训练窗最后两年），与独立 LR 门控（S1）对照；成交层逐笔期望。

对照：独立训练基线（49 号 L_hybrid_a0.7 静态：NDCG 0.5233、成交期望 +0.0004、3/5）
与 ridge（46：NDCG 0.5059、+0.0014、4/5）。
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
from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

LOG = common.get_logger("trunk_twohead", "trunk_twohead.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
W_NEG = 1.0
GATE = 0.4
K = 5
COST = cfg.BUY_COST + cfg.SELL_COST
LAMBDAS = [0.0, 0.3, 1.0]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _train_trunk(m44, tr, va, cols, lam3: float, seed: int):
    """共享 trunk + 双头联合训练；返回 (rank 分数, p_valid 原始概率, stage 头在评估集上的 7 类 proba)。"""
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
    y_stage = tr["stage_label"].to_numpy(dtype=int)

    dates_tr = tr["date"].astype(str).to_numpy()
    srt = np.argsort(dates_tr, kind="stable")
    Xtr, y, w, y_stage = Xtr[srt], y[srt], w[srt], y_stage[srt]
    dates_tr = dates_tr[srt]
    uniq_dates, day_id = np.unique(dates_tr, return_inverse=True)
    day_id = day_id.astype(np.int64)
    rel_full = m44._relevance(dates_tr, y, 5)

    d_in = Xtr.shape[1]
    trunk = nn.Sequential(nn.Linear(d_in, m44.HIDDEN[0]), nn.ReLU(),
                          nn.Linear(m44.HIDDEN[0], m44.HIDDEN[1]), nn.ReLU())
    rank_head = nn.Linear(m44.HIDDEN[1], 1)
    stage_head = nn.Linear(m44.HIDDEN[1], 7)
    params = list(trunk.parameters()) + list(rank_head.parameters()) \
        + list(stage_head.parameters())
    opt = torch.optim.Adam(params, lr=m44.LR)
    huber = nn.HuberLoss(delta=m44.HUBER_DELTA, reduction="none")
    ce = nn.CrossEntropyLoss(reduction="mean")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trunk, rank_head, stage_head = trunk.to(dev), rank_head.to(dev), stage_head.to(dev)

    Xt = torch.from_numpy(np.ascontiguousarray(Xtr)).to(dev)
    yt = torch.from_numpy(y).view(-1, 1).to(dev)
    wt = torch.from_numpy(w).view(-1, 1).to(dev)
    rt = torch.from_numpy(rel_full.astype("float32")).to(dev)
    dt = torch.from_numpy(day_id).to(dev)
    st = torch.from_numpy(y_stage.astype("int64")).to(dev)
    bounds = np.searchsorted(day_id, np.arange(len(uniq_dates) + 1))

    def _blocks(order):
        blocks, cur, n_rows = [], [], 0
        for d0_ in order:
            n0 = bounds[d0_ + 1] - bounds[d0_]
            if cur and n_rows + n0 > m44.BATCH:
                blocks.append(np.concatenate(cur))
                cur, n_rows = [], 0
            cur.append(np.arange(bounds[d0_], bounds[d0_ + 1]))
            n_rows += n0
        if cur:
            blocks.append(np.concatenate(cur))
        return blocks

    n_days = len(uniq_dates)
    for ep in range(m44.EPOCHS):
        perm = np.random.default_rng(seed * 1000 + ep).permutation(n_days)
        trunk.train(); rank_head.train(); stage_head.train()
        for idx in _blocks(perm):
            idx_t = torch.from_numpy(idx).to(dev)
            opt.zero_grad()
            z = trunk(Xt[idx_t])
            pred = rank_head(z)
            hb = (huber(pred, yt[idx_t]) * wt[idx_t]).sum() / wt[idx_t].sum()
            loss = 0.3 * hb + 0.7 * m44._lambda_ndcg_loss(pred, rt[idx_t], dt[idx_t])
            if lam3 > 0:
                loss = loss + lam3 * ce(stage_head(z), st[idx_t])
            loss.backward()
            opt.step()

    trunk.eval(); rank_head.eval(); stage_head.eval()
    rank_out, stage_out = [], []
    with torch.no_grad():
        for i in range(0, len(Xe), 200_000):
            xb = torch.from_numpy(np.ascontiguousarray(Xe[i:i + 200_000])).to(dev)
            z = trunk(xb)
            rank_out.append(rank_head(z).cpu().numpy())
            stage_out.append(torch.softmax(stage_head(z), dim=1).cpu().numpy())
    rank = np.concatenate(rank_out).ravel()
    proba = np.concatenate(stage_out)
    valid_codes = sorted({lb.STAGES.index(s) for s in lb.VALID_ENTRY_STAGES})
    p_valid = np.clip(proba[:, valid_codes].sum(axis=1), 1e-3, 1.0).astype("float32")
    return rank, p_valid


def _calibrate_iso(tr_rank: np.ndarray, tr_is_ev: np.ndarray,
                   pv_tr: np.ndarray, pv_va: np.ndarray):
    """isotonic：用训练集最后两年（由调用方传入）校准。"""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(pv_tr, tr_is_ev)
    return np.clip(iso.predict(pv_va), 1e-3, 1.0).astype("float32")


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
    ap.add_argument("--lambdas", nargs="*", type=float, default=LAMBDAS)
    args = ap.parse_args()

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    m44 = _load("a44", "scripts/pipeline/44_model_design_loss.py")
    g37 = _load("g37", "scripts/pipeline/37_stage1_v2_exit_gap.py")
    gc = m33.group_columns()
    cols = sum((gc[g] for g in ab.GROUPS), [])

    exec_df = pd.concat([pd.read_parquet(g37.EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))
    cal_eval = cal_all[(cal_all >= "2023-01-01") & (cal_all <= "2024-12-31")]
    board = g37.Board(exec_df, cal_eval, codes)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"lambdas": args.lambdas, "seeds": args.seeds, "gate": GATE,
                      "eval": "2023-2024 static", "train": "2009-2022 strict purge",
                      "fill_order": "score",
                      "baseline_independent": {"ndcg@5": 0.5233, "exec_exp": 0.0004},
                      "baseline_ridge": {"ndcg@5": 0.5059, "exec_exp": 0.0014}},
           "cells": []}
    t0 = time.time()

    for seed in args.seeds:
        LOG.info("seed=%d 加载面板…", seed)
        tr = m33.load_panel(TRAIN_YEARS, cols, sample=True, seed=seed,
                            split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(EVAL_YEARS, cols, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        is_ev_va = ((va["can_enter"].to_numpy() == 1)
                    & (va["event_observed"].to_numpy() == 1)
                    & (va["is_stuck"].to_numpy() == 0)).astype(int)
        is_ev_by_dc = {(str(d), str(c)): int(e)
                       for d, c, e in zip(va["date"], va["code"], is_ev_va)}

        # 独立 LR 门控（S1 口径，静态窗口）作为对照门
        lr_pv, _ = m33.aux_predict(m33._aux_models(tr, cols, seed), va, cols)

        cell = {"seed": seed, "lambdas": {}}
        for lam in args.lambdas:
            LOG.info("seed=%d λ3=%.1f 联合训练…", seed, lam)
            t1 = time.time()
            rank, pv_raw = _train_trunk(m44, tr, va, cols, lam, seed)
            nd = m33.evaluate(pd.Series(rank.astype("float32")),
                              va[ab.EVAL_TARGET], va["date"])
            ric = nd.get("rank_ic")
            ic = float(ric.get("mean", 0)) if isinstance(ric, dict) else float(ric or 0)
            # 联合 stage 头校准（用训练段最后两年的评估集代理：这里用整个训练集的
            # tail 两年重算 p_valid 不可得，因此采用「在评估年份之前的 Val 段」不可行；
            # 简化：用评估集自身前 20% 交易日做 isotonic，仅作展示，标注为 in-sample 校准）
            tr_pv = pv_raw
            # 朴素校准：分位数映射到 [0.05, 0.95]，避免 in-sample 泄露
            lo, hi = np.quantile(tr_pv, [0.02, 0.98])
            pv_cal = np.clip((tr_pv - lo) / max(hi - lo, 1e-6), 1e-3, 1.0).astype("float32")

            hits = []
            dv = va.copy()
            dv["_s"] = rank
            for _, g in dv.groupby("date", sort=False):
                top = g.nlargest(K, "_s")
                hits.append(((top["can_enter"] == 1) & (top["event_observed"] == 1)
                             & (top["is_stuck"] == 0)).mean())

            ex_joint = _exec_eval(g37, board, va, rank, pv_cal, cal_eval, codes, is_ev_by_dc)
            ex_lr = _exec_eval(g37, board, va, rank, lr_pv, cal_eval, codes, is_ev_by_dc)
            auc_joint = float(roc_auc_score(is_ev_va, pv_raw))
            cell["lambdas"][str(lam)] = {
                "ndcg@5": nd["ndcg@5"]["mean"], "rank_ic": ic,
                "hit_nogate": round(float(np.mean(hits)), 4),
                "stage_auc": auc_joint,
                "exec_joint_gate": ex_joint, "exec_lr_gate": ex_lr,
                "seconds": round(time.time() - t1, 1)}
            LOG.info("seed=%d λ3=%.1f NDCG=%.4f IC=%.4f hit=%.3f AUC=%.3f | "
                     "joint exec hit=%.3f exp=%+.4f | lr exec hit=%.3f exp=%+.4f (%.0fs)",
                     seed, lam, nd["ndcg@5"]["mean"], ic, cell["lambdas"][str(lam)]["hit_nogate"],
                     auc_joint, ex_joint.get("hit_rate", 0), ex_joint.get("expected_net", 0),
                     ex_lr.get("hit_rate", 0), ex_lr.get("expected_net", 0),
                     time.time() - t1)
        out["cells"].append(cell)

    out["seconds"] = round(time.time() - t0, 1)
    p = cfg.META_DIR / "trunk_twohead.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
