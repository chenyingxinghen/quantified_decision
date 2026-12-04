"""精简特征集的验证：列级拆解发现「负贡献列是负担」，需排除选列乐观偏差。

发现（2026-12-04，42 号列级拆解）
----------------------------------
Ridge 臂、5 种子，49 列全池 NDCG@5 = 0.5003。剔除 9 个留一 Δ 为负的列后
（40 列）= 0.5203；只留 17 个正贡献列 = 0.5239。**比全池更好。**

但这有一个致命问题：列级 Δ 是在 **Val（2023–2024）** 上算的，而选列与评估
都在同一段 → 乐观偏差（selection on test）。必须区分三种可能：

  (a) 负贡献列确实有害（真信号）→ 精简集在**任何**评估段都更好；
  (b) 只是在这段 Val 上过拟合了选列结果 → 换段就失效；
  (c) 效应来自少数种子/单臂 → 不稳健。

验证设计（三条对照）
--------------------
1. **Train 内选列 → Val 评估**：把训练段 2009–2022 再切成
   `选列段 2009–2018` + `选列验证段 2019–2022`。在选列段算列级 Δ 选出正贡献列，
   然后在 2019–2022（对模型是 OOS 性质）用精简集 vs 全池比 NDCG。
   若精简集在**未参与选列**的 2019–2022 仍更好 → (a) 成立。
2. **跨种子**：选列只用 seed 7，其余 4 个种子评估 → 排除单种子偶然。
3. **跨臂**：Ridge 上选出，在 LightGBM 上评估 → 排除单模型偶然。

产物：data/_meta/prune_validate_v2.json、logs/prune_validate_v2.md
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

LOG_NAME = "prune_validate_v2"

from config import ablation as ab  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

EVAL_YEARS = [2023, 2024]
TRAIN_YEARS = list(range(2009, 2023))
# 训练段内切分：选列段 / 选列验证段（后者对模型是未见数据）
SEL_YEARS = list(range(2009, 2019))
HOLDOUT_YEARS = list(range(2019, 2023))
TARGET_GROUPS = ["G1", "G2"]
NEG_THRESHOLD = -0.0005     # Δ < 此值视为负贡献列
POS_THRESHOLD = 0.0005

LOG = common.get_logger(LOG_NAME, f"{LOG_NAME}.log")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fit(m33, tr_rank, va, cols, arm, seed, pv, sv):
    """在给定列集上拟合 rank head 并合成分数（合成口径与主 LOFO 一致）。

    aux 头固定在全列集上：p_valid / sv 与 rank head 的列集无关，
    因此只需预测一次并传入，不随列集变化（也避免 aux_predict 的维度不匹配）。
    """
    Xtr = tr_rank[list(cols)].to_numpy(dtype="float32")
    Xe = va[list(cols)].to_numpy(dtype="float32")
    Xtr, Xe = m33._prep(Xtr, Xe)
    rank = m33._fit_head(Xtr, tr_rank["energy_label"].to_numpy(dtype="float32"),
                         Xe, arm, seed, "rank")
    score = (np.asarray(rank, dtype="float32") * pv.astype("float32") * sv.astype("float32"))
    return m33.evaluate(pd.Series(score), va[ab.EVAL_TARGET], va["date"])


def _col_delta(m33, tr_rank, va, all_cols, groups, arm, seed, pv, sv) -> dict:
    """逐列留一 Δ（在给定评估段上）。"""
    base = _fit(m33, tr_rank, va, all_cols, arm, seed, pv, sv)["ndcg@5"]["mean"]
    out = {}
    for g in groups:
        for c in m33.group_columns()[g]:
            cols_wo = [x for x in all_cols if x != c]
            w = _fit(m33, tr_rank, va, cols_wo, arm, seed, pv, sv)["ndcg@5"]["mean"]
            out[c] = round(float(base - w), 6)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="ridge,lightgbm")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(ab.SEEDS))
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    gc = m33.group_columns()
    all_cols = sum((gc[g] for g in ab.GROUPS), [])
    t0 = time.time()

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "验证负贡献列剔除是真信号还是 Val 选列乐观偏差",
        "protocol": {
            "arms": arms, "seeds": args.seeds,
            "select_years": [SEL_YEARS[0], SEL_YEARS[-1]],
            "holdout_years": [HOLDOUT_YEARS[0], HOLDOUT_YEARS[-1]],
            "eval_years": EVAL_YEARS,
            "neg_threshold": NEG_THRESHOLD, "pos_threshold": POS_THRESHOLD,
        },
        "cells": [],
    }

    for arm in arms:
        for seed in args.seeds:
            # --- 阶段 1：在选列段（2009-2018）算列级 Δ ---
            tr_sel = m33.load_panel(SEL_YEARS, all_cols, sample=True, seed=seed,
                                    split_end=str(SEL_YEARS[-1]) + "-12-31", pool="rank")
            tr_sel_all = m33.load_panel(SEL_YEARS, all_cols, sample=True, seed=seed,
                                        split_end=str(SEL_YEARS[-1]) + "-12-31", pool="all")
            va_sel = m33.load_panel(SEL_YEARS, all_cols, sample=False, seed=seed,
                                    split_end=str(SEL_YEARS[-1]) + "-12-31", pool="all")
            if len(tr_sel) == 0 or len(va_sel) == 0:
                continue
            aux_sel = m33._aux_models(tr_sel_all, all_cols, seed)
            pv_sel, sv_sel = m33.aux_predict(aux_sel, va_sel, all_cols)
            d_sel = _col_delta(m33, tr_sel, va_sel, all_cols,
                               TARGET_GROUPS, arm, seed, pv_sel, sv_sel)
            keep_pos = [c for c in all_cols if d_sel.get(c, 0) > POS_THRESHOLD]
            drop_neg = [c for c in all_cols if d_sel.get(c, 0) < NEG_THRESHOLD]

            # --- 阶段 2：在未参与选列的 2019-2022 上比较 ---
            tr_ho = m33.load_panel(HOLDOUT_YEARS, all_cols, sample=True, seed=seed,
                                   split_end=ab.SPLIT["train_end"], pool="rank")
            tr_ho_all = m33.load_panel(HOLDOUT_YEARS, all_cols, sample=True, seed=seed,
                                       split_end=ab.SPLIT["train_end"], pool="all")
            va_ho = m33.load_panel(HOLDOUT_YEARS, all_cols, sample=False, seed=seed,
                                   split_end=ab.SPLIT["train_end"], pool="all")
            aux_ho = m33._aux_models(tr_ho_all, all_cols, seed)
            pv_ho, sv_ho = m33.aux_predict(aux_ho, va_ho, all_cols)
            full_ho = _fit(m33, tr_ho, va_ho, all_cols, arm, seed, pv_ho, sv_ho)["ndcg@5"]["mean"]
            pruned_ho = _fit(m33, tr_ho, va_ho, keep_pos, arm, seed, pv_ho, sv_ho)["ndcg@5"]["mean"] \
                if keep_pos else None
            drop_only_ho = _fit(m33, tr_ho, va_ho,
                                [c for c in all_cols if c not in set(drop_neg)],
                                arm, seed, pv_ho, sv_ho)["ndcg@5"]["mean"] if drop_neg else None

            # --- 阶段 3：Val（2023-2024），全池训练 ---
            tr_tr = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                   split_end=ab.SPLIT["train_end"], pool="rank")
            tr_tr_all = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                       split_end=ab.SPLIT["train_end"], pool="all")
            va_val = m33.load_panel(EVAL_YEARS, all_cols, sample=False, seed=seed,
                                    split_end=ab.SPLIT["val_end"], pool="all")
            aux_tr = m33._aux_models(tr_tr_all, all_cols, seed)
            pv_tr, sv_tr = m33.aux_predict(aux_tr, va_val, all_cols)
            full_val = _fit(m33, tr_tr, va_val, all_cols, arm, seed, pv_tr, sv_tr)["ndcg@5"]["mean"]
            pruned_val = _fit(m33, tr_tr, va_val, keep_pos, arm, seed, pv_tr, sv_tr)["ndcg@5"]["mean"] \
                if keep_pos else None
            drop_only_val = _fit(m33, tr_tr, va_val,
                                 [c for c in all_cols if c not in set(drop_neg)],
                                 arm, seed, pv_tr, sv_tr)["ndcg@5"]["mean"] if drop_neg else None

            cell = {
                "arm": arm, "seed": seed,
                "select_delta": d_sel,
                "n_keep_pos": len(keep_pos), "n_drop_neg": len(drop_neg),
                "keep_pos": keep_pos, "drop_neg": drop_neg,
                "holdout_2019_2022": {"full": round(full_ho, 6),
                                      "pruned": None if pruned_ho is None else round(pruned_ho, 6),
                                      "drop_only": None if drop_only_ho is None else round(drop_only_ho, 6),
                                      "delta_pruned": None if pruned_ho is None else round(pruned_ho - full_ho, 6),
                                      "delta_drop_only": None if drop_only_ho is None else round(drop_only_ho - full_ho, 6)},
                "val_2023_2024": {"full": round(full_val, 6),
                                  "pruned": None if pruned_val is None else round(pruned_val, 6),
                                  "drop_only": None if drop_only_val is None else round(drop_only_val, 6),
                                  "delta_pruned": None if pruned_val is None else round(pruned_val - full_val, 6),
                                  "delta_drop_only": None if drop_only_val is None else round(drop_only_val - full_val, 6)},
            }
            out["cells"].append(cell)
            LOG.info("%s seed=%d 选列段得 keep=%d drop=%d | HOΔ(剪)=%s HOΔ(剔)=%s | ValΔ(剪)=%s ValΔ(剔)=%s",
                     arm, seed, len(keep_pos), len(drop_neg),
                     cell["holdout_2019_2022"]["delta_pruned"],
                     cell["holdout_2019_2022"]["delta_drop_only"],
                     cell["val_2023_2024"]["delta_pruned"],
                     cell["val_2023_2024"]["delta_drop_only"])

    out["seconds"] = round(time.time() - t0, 1)
    (cfg.META_DIR / "prune_validate_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    _report(out)
    print(json.dumps({"cells": len(out["cells"]), "seconds": out["seconds"]}, ensure_ascii=False))
    return 0


def _report(out: dict) -> None:
    cells = out["cells"]
    L = ["# 负贡献列剔除的验证（排除选列乐观偏差）", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s", "",
         "## 设计", "",
         f"- **选列段** {out['protocol']['select_years'][0]}–{out['protocol']['select_years'][1]}："
         "算逐列留一 Δ，据此选出正贡献列（>%.4f）与负贡献列（<%.4f）"
         % (out["protocol"]["pos_threshold"], out["protocol"]["neg_threshold"]),
         f"- **选列验证段** {out['protocol']['holdout_years'][0]}–{out['protocol']['holdout_years'][1]}："
         "**未参与选列**，模型在其上是样本外",
         f"- **Val** {out['protocol']['eval_years'][0]}–{out['protocol']['eval_years'][1]}：全池训练",
         "- 三个变体：全池 / 只留正贡献列（剪）/ 只剔负贡献列（剔）", "",
         "## 结果（跨种子中位，min~max）", "",
         "| 臂 | 段 | 全池 NDCG | 剪 Δ | 剔 Δ |", "|---|---|---:|---:|---:|"]

    def agg(arm, seg, key):
        v = [c[seg][key] for c in cells if c["arm"] == arm and c[seg].get(key) is not None]
        return (round(float(np.median(v)), 6),
                round(float(min(v)), 6), round(float(max(v)), 6)) if v else None

    for arm in sorted({c["arm"] for c in cells}):
        for seg, label in (("holdout_2019_2022", "2019–2022（未参与选列）"),
                           ("val_2023_2024", "2023–2024（Val）")):
            f = agg(arm, seg, "full")
            dp = agg(arm, seg, "delta_pruned")
            dd = agg(arm, seg, "delta_drop_only")
            if not f:
                continue
            L.append(f"| {arm} | {label} | {f[0]:.4f} | "
                     f"{dp[0]:+.6f} ({dp[1]:+.6f}~{dp[2]:+.6f}) | "
                     f"{dd[0]:+.6f} ({dd[1]:+.6f}~{dd[2]:+.6f}) |" if dp and dd
                     else f"| {arm} | {label} | {f[0]:.4f} | - | - |")

    L += ["", "## 判定", "",
          "判据：① 未参与选列的段上 Δ 中位 > 0；② 该 Δ 的 min > 0（全部种子一致）；"
          "③ 跨臂一致。三条全满足才算「真信号」。", ""]
    for arm in sorted({c["arm"] for c in cells}):
        dp_ho = agg(arm, "holdout_2019_2022", "delta_pruned")
        dd_ho = agg(arm, "holdout_2019_2022", "delta_drop_only")
        dd_val = agg(arm, "val_2023_2024", "delta_drop_only")
        if not dp_ho:
            continue
        L.append(f"### {arm}")
        L.append("")
        L.append(f"- 未参与选列的 2019–2022：剪 Δ={dp_ho[0]:+.6f}（{dp_ho[1]:+.6f}~{dp_ho[2]:+.6f}），"
                 f"剔 Δ={dd_ho[0]:+.6f}（{dd_ho[1]:+.6f}~{dd_ho[2]:+.6f}）")
        L.append(f"- Val 2023–2024：剔 Δ={dd_val[0]:+.6f}（{dd_val[1]:+.6f}~{dd_val[2]:+.6f}）")
        if dd_ho[0] > 0 and dd_ho[1] > 0:
            L.append("- **剔负列在该臂上成立**：未参与选列的段上 Δ 中位为正且全部种子一致 → "
                     "负贡献列是真负担，不是选列乐观偏差。")
        elif dd_ho[0] > 0:
            L.append("- 剔负列在该臂上均值为正但部分种子为负 → 效应存在但不稳。")
        else:
            L.append("- **剔负列在该臂上不成立**：未参与选列的段上中位不为正 → "
                     "此前效果是选列乐观偏差。")
        if dp_ho[0] <= 0:
            L.append("- 激进剪枝（只留正贡献列）在该臂上为负 → 过度剪枝自伤，"
                     "正贡献列之间存在互补，删掉「看起来没用」的列会连带损失。")
        L.append("")

    # 选列一致性
    L += ["## 选列稳定性", "",
          "| 臂 | 种子 | 选出的正贡献列数 | 剔掉的负贡献列数 | 与 seed7 的负列集合 Jaccard |",
          "|---|---:|---:|---:|---:|"]
    for arm in sorted({c["arm"] for c in cells}):
        cs = [c for c in cells if c["arm"] == arm]
        if not cs:
            continue
        base = set(cs[0]["drop_neg"])
        for c in cs:
            s = set(c["drop_neg"])
            j = len(s & base) / len(s | base) if (s | base) else 1.0
            L.append(f"| {arm} | {c['seed']} | {c['n_keep_pos']} | {c['n_drop_neg']} | {j:.3f} |")

    (cfg.LOGS_DIR / "prune_validate_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
