"""G1/G2 列级拆解：哪些具体列承重、为何组内单因子 IC 为负却共存承重。

背景（2026-12-04）
------------------
规范列序 LOFO 重算后，Ridge 臂的 G1（动量/趋势/相对位置，17 列）与 G2（波动/拥挤/量能，
20 列）显著承重。但二者的**组内平均单因子 IC 为负**——单独看每个列都无效，拿掉整组却损失
0.028 / 0.019 NDCG。这两个事实必须对齐才能解释「因子构建是否有效」。

三种可能：
  (a) 组内某些列单独有效、某些单独反向，净值被掩盖；
  (b) 承重来自**列间组合/交互**（单列 IC 测不出）；
  (c) LOFO Δ 是容量/共线性artifact（但 A2 已用列数匹配替换排除）。

本脚本做列级留一（leave-one-column-out）：对 G1/G2 每一列，单独拿掉它，量 Δ。
单列拿掉的 Δ 远小于整组拿掉 → 说明承重是**分布式**的（组合效应），不是某一列独占。
同时报告每列的**单因子 IC**（复用 active_column_verification 的口径：与 eval_energy 的
截面 Spearman），以及「留一 Δ」与「单因子 IC」的相关性。

产物：data/_meta/col_decompose_v2.json、logs/col_decompose_v2.md
"""
from __future__ import annotations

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

LOG_NAME = "col_decompose_v2"

from config import ablation as ab  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

EVAL_YEARS = [2023, 2024]
TRAIN_YEARS = list(range(2009, 2023))
TARGET_GROUPS = ["G1", "G2"]
ARMS = ["ridge"]          # Ridge 对列序不变，是最干净的读数臂
SEEDS = list(ab.SEEDS)

LOG = common.get_logger(LOG_NAME, f"{LOG_NAME}.log")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    gc = m33.group_columns()
    all_cols = sum((gc[g] for g in ab.GROUPS), [])

    t0 = time.time()
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "G1/G2 列级留一：定位承重列，解释「组内 IC 为负却共存承重」",
        "protocol": {
            "arms": arms, "seeds": args.seeds, "target_groups": TARGET_GROUPS,
            "train_years": [TRAIN_YEARS[0], TRAIN_YEARS[-1]], "eval_years": EVAL_YEARS,
            "note": "列级留一：all_cols 去单列，保持相对顺序（与主 LOFO 同一列序口径）。",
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
            cache: dict[tuple, float] = {}

            # aux（stage/survival）头固定在 49 列上拟合一次：列级拆解要问的是
            # 「哪些列在 rank head 里承重」，aux 不是被拆解的对象；固定 aux 还保证
            # 本表的 Δ 与主 LOFO 的合成口径一致（rank × p_valid × survival）。
            aux = m33._aux_models(tr_all, all_cols, seed)
            p_valid, survival = m33.aux_predict(aux, va, all_cols)

            def perf(cols: tuple[str, ...]) -> float | None:
                if cols in cache:
                    return cache[cols]
                Xtr = tr_rank[list(cols)].to_numpy(dtype="float32")
                Xe = va[list(cols)].to_numpy(dtype="float32")
                Xtr, Xe = m33._prep(Xtr, Xe)
                rank_pred = m33._fit_head(Xtr, tr_rank["energy_label"].to_numpy(dtype="float32"),
                                          Xe, arm, seed, "rank")
                score = (np.asarray(rank_pred, dtype="float32")
                         * p_valid.astype("float32") * survival.astype("float32"))
                r = m33.evaluate(pd.Series(score), va[ab.EVAL_TARGET], va["date"])["ndcg@5"]["mean"]
                cache[cols] = r
                return r

            base = perf(tuple(all_cols))
            cell = {"arm": arm, "seed": seed, "base_ndcg": base, "cols": {}}
            for g in TARGET_GROUPS:
                for c in gc[g]:
                    cols_wo = tuple(x for x in all_cols if x != c)
                    w = perf(cols_wo)
                    if base is None or w is None:
                        continue
                    cell["cols"][c] = {"group": g, "ndcg_without": round(w, 6),
                                       "delta": round(base - w, 6)}
            out["cells"].append(cell)
            LOG.info("%s seed=%d base=%.6f 完成 %d 列",
                     arm, seed, base or 0, len(cell["cols"]))

    out["seconds"] = round(time.time() - t0, 1)

    # ---- 单因子 IC：每日截面 Spearman(feature, eval_energy) ----
    ic = _single_factor_ic(m33, all_cols, EVAL_YEARS)
    out["single_factor_ic"] = ic

    (cfg.META_DIR / "col_decompose_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    _report(out)
    print(json.dumps({"cells": len(out["cells"]), "seconds": out["seconds"]},
                     ensure_ascii=False))
    return 0


def _single_factor_ic(m33, cols: list[str], eval_years: list[int]) -> dict:
    """每列与 eval_energy 的每日截面 Spearman IC（均值）。"""
    va = m33.load_panel(eval_years, cols, sample=False, seed=SEEDS[0],
                        split_end=ab.SPLIT["val_end"], pool="all")
    y = va["eval_energy"].to_numpy(dtype=float)
    res = {}
    for c in cols:
        x = va[c].to_numpy(dtype=float)
        ics = []
        for _, idx in va.groupby("date", sort=False).groups.items():
            xi, yi = x[idx], y[idx]
            ok = np.isfinite(xi) & np.isfinite(yi)
            if ok.sum() < 20:
                continue
            if np.std(xi[ok]) == 0 or np.std(yi[ok]) == 0:
                continue
            ics.append(pd.Series(xi[ok]).corr(pd.Series(yi[ok]), method="spearman"))
        a = np.asarray([v for v in ics if v is not None and np.isfinite(v)])
        res[c] = round(float(a.mean()), 5) if len(a) else None
    return res


def _report(out: dict) -> None:
    cells = out["cells"]
    ic = out.get("single_factor_ic", {})
    groups = out["protocol"]["target_groups"]
    gc = None

    rows = {}
    for c in cells:
        for col, d in c["cols"].items():
            rows.setdefault(col, {"group": d["group"], "deltas": []})["deltas"].append(d["delta"])

    L = ["# G1/G2 列级留一拆解", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s",
         f"臂：{out['protocol']['arms']}　种子：{out['protocol']['seeds']}", "",
         "## 逐列结果（Δ = 拿掉该列后的 NDCG@5 损失，跨种子中位）", "",
         "| 组 | 列 | 单因子 IC | 留一 Δ 中位 | 留一 Δ 逐种子 | 判读 |",
         "|---|---|---:|---:|---|---|"]
    order = []
    for g in groups:
        cols_g = [c for c, v in rows.items() if v["group"] == g]
        cols_g.sort(key=lambda c: -float(np.median(rows[c]["deltas"])))
        order += cols_g
    for c in order:
        v = rows[c]
        d = float(np.median(v["deltas"]))
        icv = ic.get(c)
        sign = "正向" if d > 0 else ("反向" if d < 0 else "零")
        L.append(f"| {v['group']} | {c} | {icv} | {d:+.6f} | "
                 f"{[round(x,6) for x in v['deltas']]} | {sign} |")

    L += ["", "## 组级汇总", "",
          "| 组 | 列数 | 留一 Δ 合计 | 单列 Δ 中位 | 单列 Δ 最大 | 单因子 IC 中位 | IC 为负列数 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        cols_g = [c for c in order if rows[c]["group"] == g]
        if not cols_g:
            continue
        ds = np.array([float(np.median(rows[c]["deltas"])) for c in cols_g])
        ics = np.array([ic.get(c) if ic.get(c) is not None else np.nan for c in cols_g])
        ics = ics[np.isfinite(ics)]
        L.append(f"| {g} | {len(cols_g)} | {ds.sum():+.6f} | {np.median(ds):+.6f} | "
                 f"{ds.max():+.6f} | {np.median(ics):+.5f} | "
                 f"{int((ics < 0).sum())}/{len(ics)} |")

    # 相关性：留一 Δ vs 单因子 IC
    pairs = [(c, float(np.median(rows[c]["deltas"])), ic.get(c))
             for c in order if ic.get(c) is not None]
    if pairs:
        from scipy import stats
        xs = [p[2] for p in pairs]
        ys = [p[1] for p in pairs]
        rho, pv = stats.spearmanr(xs, ys)
        pr, pp = stats.pearsonr(xs, ys)
        L += ["", "## 留一 Δ 与单因子 IC 的相关性", "",
              f"- n={len(pairs)}　Spearman ρ={rho:+.3f} (p={pv:.4f})　Pearson r={pr:+.3f} (p={pp:.4f})"]
        L.append("")
        if abs(rho) < 0.3:
            L.append("→ **两者几乎无关**：单因子 IC 无法预测该列在多变量模型中的承重，"
                     "承重是分布式/交互式的 → 因子筛选不能靠单因子 IC 做。")
        elif rho > 0:
            L.append("→ 正相关：单因子 IC 与承重一致，单因子筛选可用作预筛。")
        else:
            L.append("→ 负相关：单因子 IC 越负的列在模型中越承重（典型冗余/纠错结构）。")

    L += ["", "## 承重集中度", ""]
    for g in groups:
        cols_g = [c for c in order if rows[c]["group"] == g]
        if not cols_g:
            continue
        ds = np.array([float(np.median(rows[c]["deltas"])) for c in cols_g])
        tot = ds.sum()
        if abs(tot) < 1e-9:
            continue
        share = np.sort(ds)[::-1] / tot
        L.append(f"- {g}：合计 {tot:+.6f}，Top1 列占 {share[0]:.1%}，Top3 占 {share[:3].sum():.1%}，"
                 f"正贡献列 {int((ds>0).sum())}/{len(ds)}")

    (cfg.LOGS_DIR / "col_decompose_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
