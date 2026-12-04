"""M0：模型侧诊断——stage 头的判别力与入场门槛的效果。

目的（B1 暴露的问题）：模型 Top5 里只有约 37% 是事后事件 pick（基线 19.7%），
且 `p_valid_entry ≥ 0.5` 的乘性门槛完全没起到筛选作用。本脚本量化：
1. stage 头对「是否事件」的判别力（AUC / precision@k）；
2. 不同准入门槛（乘性 vs 硬过滤）下的 Top5 事件命中率、选中事件的收益与持有期；
3. 与「用分数直接排」和「先按 p 过滤再排」的对比。

只做诊断，不改标签、不改训练口径、不开 OOS。
产物：data/_meta/model_diag_v2.json、logs/model_diag_v2.md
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

LOG = common.get_logger("model_diag", "model_diag_v2.log")
EVAL_YEARS = [2023, 2024]
TRAIN_YEARS = list(range(2009, 2023))
THETA_GRID = [0.0, 0.3, 0.5, 0.7, 0.9]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    try:
        return float(roc_auc_score(y, s))
    except Exception:  # noqa: BLE001
        return float("nan")


def _daily_topk(df: pd.DataFrame, score: np.ndarray, gate: np.ndarray | None,
                 k: int) -> pd.DataFrame:
    """每日取 TopK：gate 非空时先按门槛过滤（池为空则退回全体）。"""
    rows = []
    d = df.reset_index(drop=True)
    for day, g in d.groupby("date", sort=False):
        idx = g.index.to_numpy()
        sc = score[idx]
        pool = idx
        if gate is not None:
            m = gate[idx]
            if m.sum() >= k:
                pool = idx[m]
        order = pool[np.argsort(-score[pool])[:k]]
        rows.append(pd.DataFrame({"row": order}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["row"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="ridge,lightgbm")
    ap.add_argument("--seeds", nargs="*", type=int, default=[ab.SEEDS[0]])
    args = ap.parse_args()

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    gc = m33.group_columns()
    all_cols = sum((gc[g] for g in ab.GROUPS), [])
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "cells": []}
    t0 = time.time()
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        for seed in args.seeds:
            tr_rank = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                     split_end=ab.SPLIT["train_end"], pool="rank")
            tr_all = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                    split_end=ab.SPLIT["train_end"], pool="all")
            va = m33.load_panel(EVAL_YEARS, all_cols, sample=False, seed=seed,
                                split_end=ab.SPLIT["val_end"], pool="all")
            parts = m33.fit_predict_parts(tr_rank, tr_all, va, all_cols, arm, seed=seed)
            rank_s, p_valid = parts["rank"], parts["p_valid"]
            is_event = (va["can_enter"].to_numpy() == 1)
            ev_ret = va["event_return"].to_numpy(float)
            hold = va["hold_days"].to_numpy(float)
            cell = {"arm": arm, "seed": seed,
                    "pool_event_rate": round(float(is_event.mean()), 4),
                    "auc_p_valid_vs_event": round(_auc(is_event.astype(int), p_valid), 4),
                    "variants": {}}

            def stat(name: str, sel: np.ndarray):
                n = len(sel)
                if n == 0:
                    cell["variants"][name] = {"n_picks": 0}
                    return
                er = ev_ret[sel]
                er = er[np.isfinite(er)]
                hd = hold[sel]
                hd = hd[np.isfinite(hd)]
                cell["variants"][name] = {
                    "n_picks": int(n),
                    "event_hit_rate": round(float(is_event[sel].mean()), 4),
                    "mean_event_return": round(float(er.mean()), 5) if len(er) else None,
                    "mean_hold_days": round(float(hd.mean()), 3) if len(hd) else None,
                    "picks_with_event_ret": int(len(er)),
                }

            # V1 现状：分数排序（乘性 p 已含在 parts['score'] 里，但此处用纯 rank 分以隔离）
            stat("rank_only_top5", _daily_topk(va, rank_s, None, 5)["row"].to_numpy())
            stat("score_current_top5", _daily_topk(va, parts["score"], None, 5)["row"].to_numpy())
            for th in THETA_GRID:
                if th > 0:
                    sel = _daily_topk(va, rank_s, p_valid >= th, 5)["row"].to_numpy()
                    stat(f"hard_gate_p>={th}_top5", sel)
            # 门控后池内按分数选 top1/top3 看集中度
            for th in (0.5, 0.7):
                sel = _daily_topk(va, rank_s, p_valid >= th, 1)["row"].to_numpy()
                stat(f"hard_gate_p>={th}_top1", sel)
            out["cells"].append(cell)
            LOG.info("%s seed=%d 池事件率=%.3f AUC=%.4f | V1 命中=%s | 门槛0.5 命中=%s",
                     arm, seed, cell["pool_event_rate"], cell["auc_p_valid_vs_event"],
                     cell["variants"]["rank_only_top5"]["event_hit_rate"],
                     cell["variants"].get("hard_gate_p>=0.5_top5", {}).get("event_hit_rate"))
    out["seconds"] = round(time.time() - t0, 1)
    (cfg.META_DIR / "model_diag_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# M0 模型侧诊断：stage 判别力与入场门槛", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s", "",
         "| 臂 | 种子 | 池事件率 | AUC(p_valid→事件) | 变体 | Top5 事件命中率 | 选中事件均收益 | 平均持有日 |",
         "|---|---:|---:|---:|---|---:|---:|---:|"]
    for c in out["cells"]:
        for name, v in c["variants"].items():
            L.append(f"| {c['arm']} | {c['seed']} | {c['pool_event_rate']} | {c['auc_p_valid_vs_event']} | "
                     f"{name} | {v.get('event_hit_rate')} | {v.get('mean_event_return')} | "
                     f"{v.get('mean_hold_days')} |")
    (cfg.LOGS_DIR / "model_diag_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
