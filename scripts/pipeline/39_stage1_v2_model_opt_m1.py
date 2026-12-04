"""M1：rank head 全池训练 + 样本权重（对照现状「只用事件样本」）。

口径见 `docs/工作日志/19_模型侧优化方案与M1M2预注册.md` §3。

变体：
- A（现状）：rank head 只用事件样本（event_observed=1 & is_stuck=0），目标 energy_label；
- B（对齐）：rank head 用全池样本，非事件行 y=0，权重 w_pos=1 / w_neg ∈ {0.1,0.3,1.0}。

评估（标签侧）：Top5 事件命中率、选中事件均收益、平均持有日、NDCG@5。
产物：data/_meta/model_opt_m1.json、logs/model_opt_m1.md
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

LOG = common.get_logger("model_opt_m1", "model_opt_m1.log")
EVAL_YEARS = [2023, 2024]
TRAIN_YEARS = list(range(2009, 2023))
W_NEG_GRID = [0.1, 0.3, 1.0]
GATE_GRID = [0.3, 0.5, 0.7]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _daily_topk_rows(dates: np.ndarray, score: np.ndarray, k: int) -> np.ndarray:
    order = np.lexsort((-score, dates))
    ds = dates[order]
    sc = score[order]
    rows = []
    start = 0
    for i in range(1, len(ds) + 1):
        if i == len(ds) or ds[i] != ds[start]:
            rows.append(order[start:start + k])
            start = i
    return np.concatenate(rows) if rows else np.array([], dtype=int)


def _diag_rows(va: pd.DataFrame, rows: np.ndarray) -> dict:
    """给定选中的行索引，统计标签侧指标。"""
    sel = va.iloc[rows]
    is_event = sel["can_enter"].to_numpy() == 1
    er = sel["event_return"].to_numpy(float)
    er = er[np.isfinite(er)]
    hd = sel["hold_days"].to_numpy(float)
    hd = hd[np.isfinite(hd)]
    return {
        "event_hit_rate": round(float(is_event.mean()), 4) if len(sel) else None,
        "mean_event_return": round(float(er.mean()), 5) if len(er) else None,
        "mean_hold_days": round(float(hd.mean()), 3) if len(hd) else None,
        "n_picks": int(len(sel)),
    }


def _diag(va: pd.DataFrame, score: np.ndarray) -> dict:
    rows = _daily_topk_rows(va["date"].to_numpy(dtype=object), score, 5)
    sel = va.iloc[rows]
    is_event = sel["can_enter"].to_numpy() == 1
    er = sel["event_return"].to_numpy(float)
    er = er[np.isfinite(er)]
    hd = sel["hold_days"].to_numpy(float)
    hd = hd[np.isfinite(hd)]
    ndcg = m33_eval(score, va)
    return {
        "event_hit_rate": round(float(is_event.mean()), 4),
        "mean_event_return": round(float(er.mean()), 5) if len(er) else None,
        "mean_hold_days": round(float(hd.mean()), 3) if len(hd) else None,
        "n_picks": int(len(sel)),
        "ndcg@5": ndcg,
    }


def m33_eval(score: np.ndarray, va: pd.DataFrame) -> float:
    d = va.copy()
    d["_p"] = score
    vals = []
    for _, g in d.groupby("date", sort=False):
        if len(g) < ab.MIN_GROUP_FOR_TOPK:
            continue
        y = g["eval_energy"].to_numpy()
        p = g["_p"].to_numpy()
        order = np.argsort(-p)[:ab.MIN_GROUP_FOR_TOPK]
        rel = pd.Series(y).rank(pct=True).to_numpy()[order]
        gains = 2 ** rel - 1
        disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
        dcg = float((gains * disc).sum())
        ideal = np.sort(2 ** pd.Series(y).rank(pct=True).to_numpy() - 1)[::-1][:ab.MIN_GROUP_FOR_TOPK]
        idcg = float((ideal * disc[:len(ideal)]).sum())
        vals.append(dcg / idcg if idcg > 0 else np.nan)
    a = np.asarray([v for v in vals if np.isfinite(v)])
    return round(float(a.mean()), 6) if len(a) else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="ridge,lightgbm")
    ap.add_argument("--seeds", nargs="*", type=int, default=[ab.SEEDS[0]])
    ap.add_argument("--report-only", action="store_true", help="不重算，只从已有 JSON 重出报告")
    args = ap.parse_args()

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    gc = m33.group_columns()
    all_cols = sum((gc[g] for g in ab.GROUPS), [])
    out_path = cfg.META_DIR / "model_opt_m1.json"
    if args.report_only:
        out = json.loads(out_path.read_text(encoding="utf-8"))
        _write_report(out)
        print("report-only：已从 JSON 重出报告")
        return 0
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "w_neg_grid": W_NEG_GRID, "cells": []}
    t0 = time.time()
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        for seed in args.seeds:
            tr_rank = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                     split_end=ab.SPLIT["train_end"], pool="rank")
            tr_all = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                    split_end=ab.SPLIT["train_end"], pool="all")
            va = m33.load_panel(EVAL_YEARS, all_cols, sample=False, seed=seed,
                                split_end=ab.SPLIT["val_end"], pool="all")
            cell = {"arm": arm, "seed": seed, "variants": {}}

            # A 现状：只用事件样本
            parts = m33.fit_predict_parts(tr_rank, tr_all, va, all_cols, arm, seed=seed)
            cell["variants"]["A_current"] = _diag(va, parts["rank"])
            LOG.info("%s seed=%d A 命中=%.3f 收益=%s ndcg=%s", arm, seed,
                     cell["variants"]["A_current"]["event_hit_rate"],
                     cell["variants"]["A_current"]["mean_event_return"],
                     cell["variants"]["A_current"]["ndcg@5"])

            # B 对齐：全池 + 权重
            Xtr = tr_all[all_cols].to_numpy(dtype="float32")
            Xe = va[all_cols].to_numpy(dtype="float32")
            Xtr, Xe = m33._prep(Xtr, Xe)
            y = tr_all["energy_label"].to_numpy(dtype="float32")
            is_ev = ((tr_all["event_observed"].to_numpy() == 1)
                     & (tr_all["is_stuck"].to_numpy() == 0)).astype(float)
            y = np.where(np.isfinite(y), y, 0.0).astype("float32")
            for w_neg in W_NEG_GRID:
                w = np.where(is_ev > 0, 1.0, w_neg).astype("float32")
                pred = _fit_weighted(m33, Xtr, y, w, Xe, arm, seed)
                key = f"B_aligned_wneg{w_neg}"
                cell["variants"][key] = _diag(va, pred)
                LOG.info("%s seed=%d %s 命中=%.3f 收益=%s ndcg=%s 持有=%.2f", arm, seed, key,
                         cell["variants"][key]["event_hit_rate"],
                         cell["variants"][key]["mean_event_return"],
                         cell["variants"][key]["ndcg@5"],
                         cell["variants"][key]["mean_hold_days"] or 0)
                # 决策层门槛：先按 p_valid 硬过滤，池内再按 rank 分排序
                for th in GATE_GRID:
                    if th <= 0:
                        continue
                    gate_sel = _daily_topk_rows(va["date"].to_numpy(dtype=object),
                                                parts["p_valid"], 10**9)
                    gate_mask = parts["p_valid"] >= th
                    sub = va.reset_index(drop=True)
                    sc = pred.copy()
                    sc[~gate_mask] = -np.inf
                    rows = _daily_topk_rows(sub["date"].to_numpy(dtype=object), sc, 5)
                    rows = rows[np.isfinite(sc[rows])]
                    cell["variants"][f"{key}|gate{th}"] = _diag_rows(sub, rows)
            out["cells"].append(cell)
    out["seconds"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(out)
    print(json.dumps({"cells": len(out["cells"]), "seconds": out["seconds"]}, ensure_ascii=False))
    return 0


def _write_report(out: dict) -> None:
    L = ["# M1：rank head 全池训练 + 样本权重", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s", "",
         "| 臂 | 种子 | 变体 | Top5 事件命中率 | 选中事件均收益 | 平均持有日 | NDCG@5 | 选股数 |",
         "|---|---:|---|---:|---:|---:|---:|---:|"]
    for c in out["cells"]:
        for name, v in c["variants"].items():
            L.append(f"| {c['arm']} | {c['seed']} | {name} | {v.get('event_hit_rate')} | "
                     f"{v.get('mean_event_return')} | {v.get('mean_hold_days')} | "
                     f"{v.get('ndcg@5')} | {v.get('n_picks')} |")
    (cfg.LOGS_DIR / "model_opt_m1.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


def _fit_weighted(m33, Xtr: np.ndarray, y: np.ndarray, w: np.ndarray,
                  Xe: np.ndarray, arm: str, seed: int) -> np.ndarray:
    if arm == "ridge":
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=1.0)
        m.fit(Xtr, y, sample_weight=w)
        return m.predict(Xe)
    if arm == "lightgbm":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                              subsample=0.8, colsample_bytree=0.8, verbose=-1,
                              random_state=seed, n_jobs=4,
                              deterministic=True, force_row_wise=True)
        m.fit(Xtr, y, sample_weight=w)
        return m.predict(Xe)
    raise ValueError(f"未实现的臂：{arm}")


if __name__ == "__main__":
    sys.exit(main())
