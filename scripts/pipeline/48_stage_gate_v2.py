"""48：stage 门控升级——非线性化 + 概率校准 + 直接事件分类器。

背景（28 号日志 §7）：可执行回测下，命中率 46% > 盈亏平衡 41% 时逐笔期望转正，
但组合仍薄。门控（p_valid ≥ 0.5）是当前第二大增益来源，却是未校准的线性 7 类
LogisticRegression，且 p≥0.7 退化。本实验直接升级门控本身。

门控变体（同一 rank 头：ridge 全池 w_neg=1.0，49 列）：
- S0_lr_raw    : 现行 7 类 LR，原始 p_valid（= P(UP_START∪UP_CONT)）
- S1_lr_iso    : 7 类 LR（2009–2020 拟合）+ isotonic 校准（2021–2022 内部留出，
                 目标=事件指示）→ p_valid 成为校准后的事件概率
- S2_lgb_raw   : LightGBM 7 类，原始 p_valid
- S3_lgb_iso   : LightGBM 7 类（2009–2020）+ isotonic（2021–2022）
- S4_ev_lgb_iso: LightGBM 二分类直接预测「是否事件」（2009–2020）+ isotonic（2021–2022）

校准所用的 2021–2022 与评估段 2023–2024 不重叠，评估段仍属 Val。
门槛网格 {0.4, 0.5, 0.6, 0.7}；评估一律用**成交层口径**（B|H=5 可执行出场）：
命中率、事件/非事件收益、盈亏平衡命中率、逐笔期望、持仓段起点命中率。
组合模拟用修正补仓顺序后的 37 号 `_simulate`（按分数补仓）。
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

LOG = common.get_logger("stage_gate_v2", "stage_gate_v2.log")
TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
W_NEG = 1.0
GATES = [0.4, 0.5, 0.6, 0.7]
CALIB_START = "2021-01-01"
MAX_ROWS = 200_000
K = 5
COST = cfg.BUY_COST + cfg.SELL_COST
VARIANTS = ["S0_lr_raw", "S1_lr_iso", "S2_lgb_raw", "S3_lgb_iso", "S4_ev_lgb_iso"]
# 组合模拟只跑这些（变体, 门槛）
PORTFOLIO_CFG = [("S0_lr_raw", 0.5), ("S2_lgb_raw", 0.5), ("S3_lgb_iso", 0.5),
                 ("S3_lgb_iso", 0.6), ("S4_ev_lgb_iso", 0.5), ("S4_ev_lgb_iso", 0.6)]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _standardize(tr_all: pd.DataFrame, va: pd.DataFrame, cols: list[str]):
    X = tr_all[cols].to_numpy(dtype="float32")
    mu = np.nanmean(X, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype("float32")
    X = np.where(np.isfinite(X), X, mu)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Xs = ((X - mu) / sd).astype("float32")
    Xe = va[cols].to_numpy(dtype="float32")
    Xe = np.where(np.isfinite(Xe), Xe, mu)
    Xe = ((Xe - mu) / sd).astype("float32")
    return Xs, Xe


def _sample_idx(n: int, seed: int) -> np.ndarray:
    if n <= MAX_ROWS:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=MAX_ROWS, replace=False)


def _pvalid_multi(clf, X: np.ndarray, valid_codes: list[int]) -> np.ndarray:
    proba = clf.predict_proba(X)
    keep = np.isin(clf.classes_.astype(int), valid_codes)
    return np.clip(proba[:, keep].sum(axis=1), 1e-3, 1.0).astype("float32")


def _fit_variants(tr_all, va, cols, seed) -> tuple[dict, np.ndarray]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression
    import lightgbm as lgb

    Xs, Xe = _standardize(tr_all, va, cols)
    y_stage = tr_all["stage_label"].to_numpy(dtype=int)
    is_ev = ((tr_all["can_enter"].to_numpy() == 1)
             & (tr_all["event_observed"].to_numpy() == 1)
             & (tr_all["is_stuck"].to_numpy() == 0)).astype(int)
    dates = pd.to_datetime(tr_all["date"]).to_numpy()
    pre = dates < np.datetime64(CALIB_START)
    calib = ~pre
    valid_codes = [lb.STAGES.index(s) for s in lb.VALID_ENTRY_STAGES] \
        if hasattr(lb, "STAGES") else []
    valid_codes = sorted({int(cl) for cl in valid_codes})

    idx_all = _sample_idx(len(Xs), seed)
    idx_pre = _sample_idx(int(pre.sum()), seed)
    pre_rows = np.flatnonzero(pre)

    def _lr_fit(idx):
        m = LogisticRegression(max_iter=500, C=1.0, random_state=seed)
        m.fit(Xs[idx], y_stage[idx])
        return m

    def _lgb_multi(idx):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                               subsample=0.8, colsample_bytree=0.8, verbose=-1,
                               random_state=seed, n_jobs=4,
                               deterministic=True, force_row_wise=True)
        m.fit(Xs[idx], y_stage[idx])
        return m

    def _lgb_binary(idx):
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                               subsample=0.8, colsample_bytree=0.8, verbose=-1,
                               random_state=seed, n_jobs=4,
                               deterministic=True, force_row_wise=True)
        m.fit(Xs[idx], is_ev[idx])
        return m

    def _iso(base_predict):
        """isotonic：用 2021–2022 内部留出把原始分数校准成事件概率。"""
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(base_predict(Xs[calib]), is_ev[calib])
        return iso

    out: dict[str, np.ndarray] = {}
    t0 = time.time()

    # S0/S1 共用同一个 7 类 LR（S0 用全量训练，S1 用 2009–2020 + 校准）
    lr_all = _lr_fit(idx_all)
    out["S0_lr_raw"] = _pvalid_multi(lr_all, Xe, valid_codes)
    LOG.info("S0 拟合 %.0fs", time.time() - t0)

    t0 = time.time()
    lr_pre = _lr_fit(pre_rows[idx_pre])
    iso1 = _iso(lambda X: _pvalid_multi(lr_pre, X, valid_codes))
    raw_val = _pvalid_multi(lr_pre, Xe, valid_codes)
    out["S1_lr_iso"] = np.clip(iso1.predict(raw_val), 1e-3, 1.0).astype("float32")
    LOG.info("S1 拟合 %.0fs", time.time() - t0)

    t0 = time.time()
    m2 = _lgb_multi(idx_all)
    out["S2_lgb_raw"] = _pvalid_multi(m2, Xe, valid_codes)
    LOG.info("S2 拟合 %.0fs", time.time() - t0)

    t0 = time.time()
    m3 = _lgb_multi(pre_rows[idx_pre])
    iso3 = _iso(lambda X: _pvalid_multi(m3, X, valid_codes))
    out["S3_lgb_iso"] = np.clip(iso3.predict(_pvalid_multi(m3, Xe, valid_codes)),
                                1e-3, 1.0).astype("float32")
    LOG.info("S3 拟合 %.0fs", time.time() - t0)

    t0 = time.time()
    m4 = _lgb_binary(pre_rows[idx_pre])
    iso4 = _iso(lambda X: m4.predict_proba(X)[:, 1])
    out["S4_ev_lgb_iso"] = np.clip(iso4.predict(m4.predict_proba(Xe)[:, 1]),
                                   1e-3, 1.0).astype("float32")
    LOG.info("S4 拟合 %.0fs", time.time() - t0)

    is_ev_va = ((va["can_enter"].to_numpy() == 1)
                & (va["event_observed"].to_numpy() == 1)
                & (va["is_stuck"].to_numpy() == 0)).astype(int)
    return out, is_ev_va


def _eval_gate(g37, board, sc, pv, gate, va, di, ci_map, is_ev_map, h=5) -> dict:
    """在给定门控下取每日 Top5，按 B|H 可执行出场逐笔评估。"""
    g37.P_ENTRY_MIN = gate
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

    recs = []
    for i in range(n_d):
        dt = str(board.cal[i])
        for ci in np.flatnonzero(topk[i]):
            r = _ret(ci, i)
            if r is None:
                continue
            code = str(board.codes[ci])
            ev = is_ev_map.get((dt, code), 0)
            run_start = (i == 0) or not bool(topk[i - 1, ci])
            recs.append((r, ev, run_start))
    if not recs:
        return {"n": 0}
    arr = np.array(recs, dtype="float64")
    ret, ev, rs = arr[:, 0], arr[:, 1], arr[:, 2]
    ev_r = ret[ev == 1]
    ne_r = ret[ev == 0]
    hit = float(ev.mean())
    ev_m = float(ev_r.mean()) if len(ev_r) else 0.0
    ne_m = float(ne_r.mean()) if len(ne_r) else 0.0
    breakeven = float(-ne_m / (ev_m - ne_m)) if (ev_m - ne_m) > 1e-9 else None
    net = ret - COST
    rs_mask = rs == 1
    return {
        "n": int(len(ret)),
        "hit_rate": hit,
        "event_ret": ev_m,
        "non_event_ret": ne_m,
        "breakeven": breakeven,
        "expected_net": float(net.mean()),
        "pos_ratio": float((net > 0).mean()),
        "run_start_hit": float(ev[rs_mask].mean()) if rs_mask.any() else None,
        "run_start_n": int(rs_mask.sum()),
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
    di = {str(d): i for i, d in enumerate(cal)}
    ci_map = {str(c): i for i, c in enumerate(codes)}

    mkt = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"])
    mkt_map = dict(zip(mkt["date"], mkt["mkt_ret_ew"]))
    mkt_arr = np.array([mkt_map.get(d, 0.0) for d in cal], dtype=float)
    mkt_ann = float(np.prod(1 + mkt_arr) ** (252 / len(mkt_arr)) - 1)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"w_neg": W_NEG, "gates": GATES, "variants": VARIANTS,
                      "calib": "2021-2022 internal holdout", "eval": "2023-2024",
                      "seeds": args.seeds, "cost": COST,
                      "fill_order": "score"},
           "cells": []}
    t0 = time.time()

    for seed in args.seeds:
        LOG.info("seed=%d 加载面板…", seed)
        tr_all = m33.load_panel(TRAIN_YEARS, cols, sample=True, seed=seed,
                                split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(EVAL_YEARS, cols, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        # rank 头：与 46 完全相同的丙方案口径（ridge 全池 w_neg=1.0）
        from sklearn.linear_model import Ridge
        Xtr = tr_all[cols].to_numpy(dtype="float32")
        Xe = va[cols].to_numpy(dtype="float32")
        Xtr, Xe = m33._prep(Xtr, Xe)
        y = tr_all["energy_label"].to_numpy(dtype="float32")
        y = np.where(np.isfinite(y), y, 0.0).astype("float32")
        is_ev_tr = ((tr_all["event_observed"].to_numpy() == 1)
                    & (tr_all["is_stuck"].to_numpy() == 0))
        w = np.where(is_ev_tr, 1.0, W_NEG).astype("float32")
        rmod = Ridge(alpha=1.0)
        rmod.fit(Xtr, y, sample_weight=w)
        rank = rmod.predict(Xe).astype("float32")

        LOG.info("seed=%d 拟合门控变体…", seed)
        pvs, is_ev_va = _fit_variants(tr_all, va, cols, seed)

        sc = np.full((len(cal), len(codes)), np.nan)
        rows = va["date"].map(di).to_numpy()
        cols_ = va["code"].map(ci_map).to_numpy()
        ok = np.array([d in di and c in ci_map for d, c in zip(va["date"], va["code"])])
        sc[rows[ok], cols_[ok]] = rank[ok]

        is_ev_map = {(str(d), str(c)): int(ev)
                     for d, c, ev in zip(va["date"], va["code"], is_ev_va)}

        cell = {"seed": seed, "variants": {}, "auc": {}, "portfolio": {}}
        for name in VARIANTS:
            pv = pvs[name]
            val_pv = pv[ok]
            cell["auc"][name] = float(roc_auc_score(is_ev_va[ok], val_pv))
            pvm = np.zeros((len(cal), len(codes)))
            pvm[rows[ok], cols_[ok]] = pv[ok]
            cell["variants"][name] = {}
            for g in GATES:
                st = _eval_gate(g37, board, sc, pvm, g, va, di, ci_map, is_ev_map)
                st["pool_above"] = float((val_pv >= g).mean())
                cell["variants"][name][str(g)] = st
            LOG.info("seed=%d %s AUC=%.3f | " + " ".join(
                f"g{g}:hit={cell['variants'][name][str(g)].get('hit_rate', 0):.3f},"
                f"exp={cell['variants'][name][str(g)].get('expected_net', 0):+.4f}"
                for g in GATES), seed, name, cell["auc"][name])

        # 组合模拟（修正补仓顺序后）：只跑预选配置
        for name, g in PORTFOLIO_CFG:
            pv = pvs[name]
            pvm = np.zeros((len(cal), len(codes)))
            pvm[rows[ok], cols_[ok]] = pv[ok]
            g37.P_ENTRY_MIN = g
            board.set_topk(sc, pvm, board.tradable & np.isfinite(sc), K)
            for mode, h in (("C", 0), ("B", 5)):
                sim = g37._simulate(board, K, mode, h)
                met = g37._metrics(sim["equity"], mkt_arr, cal)
                key = f"{name}|g{g}|{mode}|H={h}"
                cell["portfolio"][key] = {
                    "total_return": met.get("total_return"),
                    "ann_return": met.get("ann_return"),
                    "ann_excess": (round(met.get("ann_return") - mkt_ann, 4)
                                   if met.get("ann_return") is not None else None),
                    "max_dd": met.get("max_dd"),
                    "n_days": met.get("n_days"),
                    "trades": sim["trades"],
                }
                LOG.info("seed=%d %s 净累计=%.4f 超额=%.4f", seed, key,
                         met.get("total_return", 0), cell["portfolio"][key]["ann_excess"] or 0)
        out["cells"].append(cell)

    out["seconds"] = round(time.time() - t0, 1)
    p = cfg.META_DIR / "stage_gate_v2.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    LOG.info("产物：%s（%.1fs）", p, out["seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
