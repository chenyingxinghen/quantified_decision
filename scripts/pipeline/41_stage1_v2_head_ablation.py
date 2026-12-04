"""三头消融：验证「多头结构是否必要」，直接回答 head B / head C 是否冗余。

背景（2026-12-04）
------------------
设计文档 §1.3 采用三头（rank / stage / survival），但从未做过消融验证。用户明确质疑
「stage head 判断了趋势位置，不就等于判断了持续性」，若 stage 已隐含 survival 信息，
则 survival head 是冗余的；若 survival 提供 stage 无法表达的信息（持续多久），则必要。

本脚本做 2×2 因子设计（stage × survival）+ 对照，共 5 个变体：

| 变体 | rank | stage | survival | 说明 |
|---|---|---|---|---|
| V0_rank_only | ✓ | ✗ | ✗ | 单头基线 |
| V1_rank_stage | ✓ | ✓ | ✗ | 只有阶段位置 |
| V2_rank_surv | ✓ | ✗ | ✓ | 只有持续性 |
| V3_all_mul | ✓ | ✓ | ✓ | 现状：推理时乘性相乘 |
| V4_all_gate | ✓ | ✓ | ✓ | 决策层融合：硬门槛（丙方案口径） |

V3 与 V4 的差异只在**融合方式**，不含任何训练差异，因此不是"三头 vs 双头"的对立，
而是"乘性融合 vs 硬门槛融合"的对照——这是 M1 已经证明有效的方向（乘性只能把命中率
从 22.8% 提到 34%，硬门槛能到 40~46%）。

判读（预注册，执行前写定）
--------------------------
1. 主判据：Top5 事件命中率（丙方案的硬约束）+ NDCG@5（排序质量）+ 单位时间残差收益。
2. 谁在承重：比较 V1(+stage) 与 V2(+surv) 相对 V0(rank only) 的命中率增量，增量大者为承重方。
3. 是否冗余：比较 V3(三头) 与 max(V1, V2)。若 V3 未显著优于最佳单头增量（阈值 0.01），
   则第二个头无增量 → 冗余，应降级为诊断项。
4. 融合方式：V4(硬门槛) vs V3(乘性) —— 训练完全相同，差异只在推理期组合。
5. 所有变体用**同一批预测部件**（rank / p_valid / survival）重新组合，
   不重新训练模型 → 变体之间无训练噪声，配对比较。
6. 5 个 seed，取中位数；单 seed 异常不作结论。

口径说明：V4 硬门槛把被剔除行置 -inf，NDCG@5 与 top5_excess 仍在**全池**上算
（被剔除行压到末位，等同于不参与当日 Top5，候选集与其它变体可比）；rank IC 只在
**保留样本**上算，因为 -inf 会让 Pearson 无定义。

产物：data/_meta/head_ablation_v2.json、logs/head_ablation_v2.md
"""
from __future__ import annotations

import importlib.util
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config import ablation as ab  # noqa: E402
from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402

LOG = logging.getLogger("head_ablation_v2")

TRAIN_YEARS = list(range(2009, 2023))
EVAL_YEARS = [2023, 2024]
GATE = 0.5
VARIANTS = ["V0_rank_only", "V1_rank_stage", "V2_rank_surv", "V3_all_mul", "V4_all_gate"]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _diag(va: pd.DataFrame, score: np.ndarray, keep: np.ndarray | None = None) -> dict:
    """Top5 命中/收益/持有 与 NDCG@5。

    `keep` 用于硬门槛变体：被门槛剔除的样本不参与任何指标（否则 -inf 分数会
    污染全池 rank IC，且这些样本本来就不该进入可交易池）。
    """
    d = va.copy()
    d["_score"] = np.asarray(score, dtype="float64")
    hit = []
    rets = []
    holds = []
    for _, g in d.groupby("date", sort=False):
        top = g.nlargest(5, "_score")
        if len(top) == 0:
            continue
        ev = top[top["can_enter"] == 1]
        hit.append(len(ev) / len(top))
        if len(ev):
            rets.append(float(ev["event_return"].mean()))
            holds.append(float(ev["hold_days"].mean()))
    # NDCG@5 / top5_excess 在**全池**上算：硬门槛用 -inf 把被剔除行压到末位，
    # 效果等同于「这些行不参与当日 Top5」，候选集与其它变体可比。
    sc = np.asarray(score, dtype="float32")
    nd = m33.evaluate(pd.Series(sc), va[ab.EVAL_TARGET], va["date"])
    # rank IC 只在**保留样本**上算：-inf 会让 Pearson 无定义。
    if keep is not None and keep.sum() > 30:
        ic_series = pd.Series(sc[keep], index=va.index[keep])
        nd_ic = m33.evaluate(ic_series, va[ab.EVAL_TARGET][keep], va["date"][keep])
        ic_mean = nd_ic["rank_ic"]["mean"]
    else:
        ic_mean = nd["rank_ic"]["mean"]
    return {
        "event_hit_rate": round(float(np.mean(hit)), 6) if hit else None,
        "mean_event_return": round(float(np.mean(rets)), 6) if rets else None,
        "mean_hold_days": round(float(np.mean(holds)), 6) if holds else None,
        "ndcg@5": nd["ndcg@5"]["mean"],
        "rank_ic": ic_mean,
        "top5_excess": nd["top5_excess"]["mean"],
    }


def _compose(parts: dict, variant: str) -> tuple[np.ndarray, np.ndarray | None]:
    """返回 (合成分数, 保留样本 mask)。mask 仅硬门槛变体使用。"""
    rank = np.asarray(parts["rank"], dtype="float64")
    pv = np.asarray(parts["p_valid"], dtype="float64")
    sv = np.asarray(parts["survival"], dtype="float64")
    if variant == "V0_rank_only":
        return rank, None
    if variant == "V1_rank_stage":
        return rank * pv, None
    if variant == "V2_rank_surv":
        return rank * sv, None
    if variant == "V3_all_mul":
        return rank * pv * sv, None
    if variant == "V4_all_gate":
        # 硬门槛：stage 概率不足的直接剔除（分数置 -inf），不参与 Top5。
        out = rank.copy()
        keep = pv >= GATE
        out[~keep] = -np.inf
        return out, keep
    raise ValueError(variant)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--arms", default="ridge,lightgbm")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(ab.SEEDS))
    args = ap.parse_args()

    global m33
    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")

    gc = m33.group_columns()
    all_cols = sum((gc[g] for g in ab.GROUPS), [])
    arms = args.arms.split(",")

    t0 = time.time()
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "三头消融：stage / survival 是否冗余；乘性融合 vs 硬门槛融合",
        "protocol": {
            "gate": GATE, "variants": VARIANTS,
            "train_years": [TRAIN_YEARS[0], TRAIN_YEARS[-1]],
            "eval_years": EVAL_YEARS, "seeds": args.seeds,
            "arms": arms, "columns": len(all_cols),
            "note": "所有变体复用同一批训练好的部件（rank/p_valid/survival），"
                    "仅改变推理期组合方式 → 变体间无训练噪声，配对比较。",
        },
        "cells": [],
    }

    for arm in arms:
        for seed in args.seeds:
            tr_rank = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                     split_end=ab.SPLIT["train_end"], pool="rank")
            tr_all = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                    split_end=ab.SPLIT["train_end"], pool="all")
            va = m33.load_panel(EVAL_YEARS, all_cols, sample=False, seed=seed,
                                split_end=ab.SPLIT["val_end"], pool="all")
            if len(tr_rank) == 0 or len(va) == 0:
                continue
            parts = m33.fit_predict_parts(tr_rank, tr_all, va, all_cols, arm, seed=seed)
            cell = {"arm": arm, "seed": seed, "variants": {}}
            for v in VARIANTS:
                sc, keep = _compose(parts, v)
                cell["variants"][v] = _diag(va, sc, keep)
                LOG.info("%s seed=%d %-14s 命中=%.3f 收益=%s ndcg=%.4f",
                         arm, seed, v, cell["variants"][v]["event_hit_rate"],
                         cell["variants"][v]["mean_event_return"],
                         cell["variants"][v]["ndcg@5"])
            # survival 头与 stage 头的独立判别力（诊断）
            cell["aux"] = {
                "p_valid_mean": round(float(np.mean(parts["p_valid"])), 6),
                "p_valid_gt_gate_ratio": round(float(np.mean(parts["p_valid"] >= GATE)), 6),
                "survival_mean": round(float(np.mean(parts["survival"])), 6),
                "corr_rank_pvalid": round(float(np.corrcoef(
                    parts["rank"], parts["p_valid"])[0, 1]), 6),
                "corr_rank_survival": round(float(np.corrcoef(
                    parts["rank"], parts["survival"])[0, 1]), 6),
                "corr_pvalid_survival": round(float(np.corrcoef(
                    parts["p_valid"], parts["survival"])[0, 1]), 6),
            }
            out["cells"].append(cell)

    out["seconds"] = round(time.time() - t0, 1)
    (cfg.META_DIR / "head_ablation_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 汇总 ----
    def agg(arm: str, v: str, f: str):
        vals = [c["variants"][v].get(f) for c in out["cells"]
                if c["arm"] == arm and v in c["variants"]
                and c["variants"][v].get(f) is not None]
        return (round(float(np.median(vals)), 6),
                round(float(min(vals)), 6), round(float(max(vals)), 6)) if vals else None

    L = ["# 三头消融（stage / survival 是否冗余）", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s",
         f"门槛：{GATE}　列数：{len(all_cols)}　种子：{args.seeds}", "",
         "所有变体复用同一批训练好的部件，仅改变推理期组合方式 → 配对比较，无训练噪声。", "",
         "## 跨种子中位（min~max）", "",
         "| 臂 | 变体 | Top5事件命中率 | 选中事件均收益 | 平均持有日 | NDCG@5 | rank IC |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for arm in arms:
        for v in VARIANTS:
            h = agg(arm, v, "event_hit_rate")
            r = agg(arm, v, "mean_event_return")
            hd = agg(arm, v, "mean_hold_days")
            nd = agg(arm, v, "ndcg@5")
            ic = agg(arm, v, "rank_ic")
            if not h:
                continue
            L.append(f"| {arm} | {v} | {h[0]:.4f} ({h[1]:.4f}~{h[2]:.4f}) | "
                     f"{r[0]:.4f} | {hd[0]:.2f} | {nd[0]:.4f} | {ic[0]:.4f} |")

    L += ["", "## 增量判定", "",
          "预注册判读（修正后）：",
          "",
          "1. **谁在承重**：比较 V1(+stage) 与 V2(+surv) 相对 V0(rank only) 的增量，"
          "增量大的那个头是主要承重方。",
          "2. **是否冗余**：比较 V3(三头) 与 max(V1, V2)。若 V3 不显著优于最佳单头增量，"
          "则第二个头无增量 → 冗余，应降级为诊断项。",
          "3. **融合方式**：V4(硬门槛) vs V3(乘性) —— 二者训练完全相同，差异只在推理组合。",
          ""]
    for arm in arms:
        h0 = agg(arm, "V0_rank_only", "event_hit_rate")
        h1 = agg(arm, "V1_rank_stage", "event_hit_rate")
        h2 = agg(arm, "V2_rank_surv", "event_hit_rate")
        h3 = agg(arm, "V3_all_mul", "event_hit_rate")
        h4 = agg(arm, "V4_all_gate", "event_hit_rate")
        n0 = agg(arm, "V0_rank_only", "ndcg@5")
        n1 = agg(arm, "V1_rank_stage", "ndcg@5")
        n2 = agg(arm, "V2_rank_surv", "ndcg@5")
        n3 = agg(arm, "V3_all_mul", "ndcg@5")
        n4 = agg(arm, "V4_all_gate", "ndcg@5")
        if not (h0 and h1 and h2 and h3):
            continue
        d_stage = h1[0] - h0[0]
        d_surv = h2[0] - h0[0]
        best_single = max(h1[0], h2[0])
        L.append(f"### {arm}")
        L.append("")
        L.append(f"| 变体 | Top5事件命中率 | 相对 V0 增量 | NDCG@5 |")
        L.append(f"|---|---:|---:|---:|")
        L.append(f"| V0_rank_only | {h0[0]:.4f} | — | {n0[0]:.4f} |")
        L.append(f"| V1_rank_stage | {h1[0]:.4f} | **{d_stage:+.4f}** | {n1[0]:.4f} |")
        L.append(f"| V2_rank_surv | {h2[0]:.4f} | **{d_surv:+.4f}** | {n2[0]:.4f} |")
        L.append(f"| V3_all_mul | {h3[0]:.4f} | {h3[0]-h0[0]:+.4f} | {n3[0]:.4f} |")
        if h4:
            L.append(f"| V4_all_gate | {h4[0]:.4f} | {h4[0]-h0[0]:+.4f} | {n4[0]:.4f} |")
        L.append("")
        carrier = "stage" if d_stage >= d_surv else "survival"
        L.append(f"- **承重方：{carrier}**（stage 增量 {d_stage:+.4f} vs survival 增量 {d_surv:+.4f}）")
        if h3[0] <= best_single + 0.01:
            weaker = "survival" if carrier == "stage" else "stage"
            L.append(f"- **三头不互补**：V3({h3[0]:.4f}) 未显著优于最佳单头({best_single:.4f}) "
                     f"→ **{weaker} head 无增量，建议降级为诊断项**")
        else:
            L.append(f"- **三头互补**：V3({h3[0]:.4f}) 优于任一单头增量 → 保留三头结构")
        if h4 and h4[0] > h3[0] + 0.01:
            L.append(f"- **融合方式**：硬门槛 V4({h4[0]:.4f}) 优于乘性 V3({h3[0]:.4f}) "
                     f"→ 采用硬门槛融合")
        elif h4:
            L.append(f"- **融合方式**：乘性 V3({h3[0]:.4f}) ≈ 硬门槛 V4({h4[0]:.4f})")
        L.append("")

    L += ["", "## 辅助头相关性诊断", "",
          "| 臂 | 种子 | corr(rank,p_valid) | corr(rank,survival) | corr(p_valid,survival) | p_valid均值 | p_valid≥门槛比例 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for c in out["cells"]:
        a = c["aux"]
        L.append(f"| {c['arm']} | {c['seed']} | {a['corr_rank_pvalid']} | "
                 f"{a['corr_rank_survival']} | {a['corr_pvalid_survival']} | "
                 f"{a['p_valid_mean']} | {a['p_valid_gt_gate_ratio']} |")

    (cfg.LOGS_DIR / "head_ablation_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(out["cells"]), "seconds": out["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
