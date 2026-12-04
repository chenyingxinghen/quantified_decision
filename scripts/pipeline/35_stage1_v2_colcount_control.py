"""A2：Stage 1 v2 列数匹配替换对照（判定 Δ 是信息贡献还是维度效应）。

对照设计（口径见 `docs/工作日志/15_Stage1_v2后续验证预注册.md` §3）：
    Δ_real    = Perf(49 真实列) − Perf(49 − n，拿掉 Gj 真实列)
    Δ_replace = Perf(49 真实列) − Perf(49 列，Gj 的 n 列换成逐列独立置乱版本)

置乱控制保留每列的分布、列数与方差，破坏其与目标的关系。

产物：data/_meta/colcount_control_v2.json、logs/colcount_control_v2.md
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

LOG = common.get_logger("colcount_control", "colcount_control_v2.log")
TARGET_GROUPS = ["G1", "G2"]
SIMILAR_TOL = 0.5  # |Δr-Δrep|/|Δr| < 0.5 记为「≈」


def _load33():
    spec = importlib.util.spec_from_file_location(
        "a33", ROOT / "scripts/pipeline/33_stage1_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PANEL_CACHE: dict[tuple, tuple] = {}


def _panels(m33, cols: list[str], seed: int, train_years: list[int], eval_years: list[int]):
    """按 (cols, seed) 缓存面板，避免三臂重复读盘。"""
    key = (tuple(sorted(cols)), seed)
    if key not in _PANEL_CACHE:
        tr_rank = m33.load_panel(train_years, cols, sample=True, seed=seed,
                                 split_end=ab.SPLIT["train_end"], pool="rank")
        tr_all = m33.load_panel(train_years, cols, sample=True, seed=seed,
                                split_end=ab.SPLIT["train_end"], pool="all")
        va = m33.load_panel(eval_years, cols, sample=False, seed=seed,
                            split_end=ab.SPLIT["val_end"], pool="all")
        _PANEL_CACHE[key] = (tr_rank, tr_all, va)
    return _PANEL_CACHE[key]


def _shuffle_columns(df: pd.DataFrame, cols: list[str], seed: int, tag: int) -> pd.DataFrame:
    out = df.copy()
    for ci, c in enumerate(cols):
        if c not in out.columns:
            continue
        v = out[c].to_numpy(dtype="float64", copy=True)
        rng = np.random.default_rng([seed, tag, ci])
        rng.shuffle(v)
        out[c] = v
    return out


def _perf(m33, tr_rank, tr_all, va, cols, arm, seed) -> float:
    pred = m33.fit_predict(tr_rank, tr_all, va, cols, arm, seed=seed)
    v = m33.evaluate(pd.Series(pred), va[ab.EVAL_TARGET], va["date"])
    return float(v["ndcg@5"]["mean"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="ridge,lightgbm,mlp3")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--groups", nargs="*", default=TARGET_GROUPS)
    args = ap.parse_args()
    seeds = args.seeds or list(ab.SEEDS)
    groups = [g for g in args.groups if g in ab.GROUPS]

    m33 = _load33()
    gc = m33.group_columns()
    all_cols = sum((gc[g] for g in ab.GROUPS), [])
    train_years = list(range(2009, 2023))
    eval_years = [2023, 2024]

    main_res = json.loads((cfg.META_DIR / "ablation_v2.json").read_text(encoding="utf-8"))
    main_with = {(r["arm"], r["group"]): r["perf_with_median"] for r in main_res["results"]}

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "label_version": "v2", "groups": groups, "similar_tol": SIMILAR_TOL,
           "cells": []}
    t0 = time.time()
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        for seed in seeds:
            tr_rank, tr_all, va = _panels(m33, all_cols, seed, train_years, eval_years)
            p_with = _perf(m33, tr_rank, tr_all, va, all_cols, arm, seed)
            LOG.info("%s seed=%d with=%.6f", arm, seed, p_with)
            for gi, g in enumerate(groups):
                gcols = gc[g]
                cols_without = [c for c in all_cols if c not in set(gcols)]
                # 真列删除
                p_real = _perf(m33, tr_rank, tr_all, va, cols_without, arm, seed)
                # 置乱替换：同一组列换成逐列独立置乱版本，列数与分布不变
                tr_rank_s = _shuffle_columns(tr_rank, gcols, seed, 100 + gi)
                tr_all_s = _shuffle_columns(tr_all, gcols, seed, 100 + gi)
                va_s = _shuffle_columns(va, gcols, seed, 100 + gi)
                p_rep = _perf(m33, tr_rank_s, tr_all_s, va_s, all_cols, arm, seed)
                d_real = p_with - p_real
                d_rep = p_with - p_rep
                # 分解：B(49列，Gj=惰性) = C(29列真) + n 列惰性列，
                # 故 Δ_replace − Δ_real = 惰性列注入惩罚。
                # 该惩罚≈0 → 惰性列无害 → Δ_real 的缺口来自 Gj 真列的信息，
                # 而不是模型维度收缩或噪声方差惩罚。
                d_inject = d_rep - d_real
                denom = abs(d_real) if abs(d_real) > 1e-12 else np.nan
                ratio = abs(d_real - d_rep) / denom if denom == denom else None
                if ratio is None:
                    verdict = "无法判定（Δ_real≈0）"
                elif abs(d_inject) < 0.25 * abs(d_real):
                    verdict = "真信息：惰性列注入惩罚可忽略，Δ_real 主要来自信息损失"
                elif d_inject > 0:
                    verdict = "维度/噪声效应主导：惰性列注入惩罚与信息损失同量级"
                else:
                    verdict = "反常：惰性列优于真列，需复核机制"
                out["cells"].append({
                    "arm": arm, "seed": seed, "group": g, "n_cols": len(gcols),
                    "perf_with": round(p_with, 6), "perf_real_without": round(p_real, 6),
                    "perf_shuffled_replace": round(p_rep, 6),
                    "delta_real": round(d_real, 6), "delta_replace": round(d_rep, 6),
                    "delta_inject_penalty": round(d_inject, 6),
                    "ratio": round(float(ratio), 4) if ratio == ratio else None,
                    "verdict": verdict,
                })
                LOG.info("  %s %s Δ_real=%+.6f Δ_replace=%+.6f 注入惩罚=%+.6f → %s",
                         arm, g, d_real, d_rep, d_inject, verdict)

    # 与主实验的 with 水平核对（同一实现应完全一致）
    checks = []
    for arm in sorted({c["arm"] for c in out["cells"]}):
        for g in groups:
            vals = [c["perf_with"] for c in out["cells"] if c["arm"] == arm and c["group"] == g]
            if vals:
                checks.append({"arm": arm, "group": g, "median_with": round(float(np.median(vals)), 6),
                               "main_run_median": main_with.get((arm, g)),
                               "match": abs(float(np.median(vals)) - main_with.get((arm, g), 0)) < 1e-6})
    out["with_consistency"] = checks
    out["seconds"] = round(time.time() - t0, 1)
    (cfg.META_DIR / "colcount_control_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# Stage 1 v2 列数匹配替换对照（A2）", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s", "",
         "分解：B(49列，Gj=置乱列) = C(29列真) + n 列惰性列，",
         "故 **Δ_replace − Δ_real = 惰性列注入惩罚**；该惩罚≈0 说明惰性列本身无害，",
         "Δ_real 的缺口来自 Gj 真列的信息，而不是维度收缩。", "",
         "| 臂 | 组 | 列数 | Δ_real | Δ_replace | 注入惩罚 | 判定 |",
         "|---|---|---:|---:|---:|---:|---|"]
    for arm in sorted({c["arm"] for c in out["cells"]}):
        for g in groups:
            cs = [c for c in out["cells"] if c["arm"] == arm and c["group"] == g]
            if not cs:
                continue
            dr = float(np.median([c["delta_real"] for c in cs]))
            dp = float(np.median([c["delta_replace"] for c in cs]))
            inj = dp - dr
            if abs(dr) < 1e-12:
                v = "无法判定"
            elif abs(inj) < 0.25 * abs(dr):
                v = "真信息"
            elif inj > 0:
                v = "维度/噪声主导"
            else:
                v = "反常"
            L.append(f"| {arm} | {g} | {cs[0]['n_cols']} | {dr:+.6f} | {dp:+.6f} | "
                     f"{inj:+.6f} | {v} |")
    L += ["", "## 与主实验 with 水平核对", "", "| 臂 | 组 | 本次中位 | 主实验 | 一致 |", "|---|---|---:|---:|---|"]
    for c in checks:
        L.append(f"| {c['arm']} | {c['group']} | {c['median_with']} | {c['main_run_median']} | "
                 f"{'是' if c['match'] else '否'} |")
    (cfg.LOGS_DIR / "colcount_control_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
