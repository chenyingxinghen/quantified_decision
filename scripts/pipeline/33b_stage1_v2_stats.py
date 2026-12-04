"""Stage 1 v2 统计判定层（P0）。

读取 33_stage1_v2.py 的 `ablation_v2.json`，输出：
- 同种子配对 t；
- Holm step-down（N=5）；
- 列数匹配噪声零假设；
- LOFO Δ × 组内单因子 IC 定性判读。

判定：p_holm < 0.05 且 |t| > 3 且 Δ > 同列数噪声 p95。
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

LOG = common.get_logger("stage1_v2_stats", "stage1_v2_stats.log")


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def paired_t(deltas: list[float]) -> dict:
    b = _load("s29b", "scripts/pipeline/29b_ablation_stats.py")
    return b.paired_t(deltas)


def holm(pvals: dict[str, float | None]) -> dict[str, dict]:
    b = _load("s29b", "scripts/pipeline/29b_ablation_stats.py")
    return b.holm(pvals)


def group_mean_ic() -> dict[str, float | None]:
    b = _load("s29b", "scripts/pipeline/29b_ablation_stats.py")
    return b.group_mean_ic()


def ic_state(ic: float | None) -> str:
    b = _load("s29b", "scripts/pipeline/29b_ablation_stats.py")
    return b.ic_state(ic)


def qualitative_verdict(significant: bool, delta: float | None, ic: float | None) -> str:
    if delta is None:
        return "无数据"
    high = bool(significant) and delta > 0
    return ab.QUALITATIVE_MAP.get(
        ("high_delta" if high else "low_delta", ic_state(ic)), "未定")


def noise_null(sizes: list[int], reps: int, seed: int) -> dict[int, dict]:
    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    years_train = list(range(2009, 2023))
    years_eval = [2023, 2024]
    tr = m33.load_panel(years_train, [], sample=True, seed=seed,
                        split_end=ab.SPLIT["train_end"], pool="rank")
    va = m33.load_panel(years_eval, [], sample=False, seed=seed,
                        split_end=ab.SPLIT["val_end"], pool="all")
    if tr.empty or va.empty:
        raise RuntimeError("v2 噪声零假设：面板为空")
    ytr = tr[ab.TRAIN_TARGET].to_numpy(dtype="float32")
    yva = va[ab.EVAL_TARGET]
    dva = va["date"]

    from sklearn.linear_model import Ridge
    out: dict[int, dict] = {}
    for n_cols in sizes:
        deltas = []
        for r in range(reps):
            rng = np.random.default_rng(seed * 1000 + r)
            Xtr = rng.random((len(tr), n_cols), dtype=np.float32)
            Xva = rng.random((len(va), n_cols), dtype=np.float32)
            base_pred = rng.random(len(va), dtype=np.float32)
            base = m33.evaluate(pd.Series(base_pred), yva, dva)["ndcg@5"]["mean"]
            m = Ridge(alpha=1.0)
            m.fit(Xtr, ytr)
            perf = m33.evaluate(pd.Series(m.predict(Xva)), yva, dva)["ndcg@5"]["mean"]
            if perf is not None and base is not None:
                deltas.append(float(perf - base))
        if not deltas:
            continue
        arr = np.asarray(deltas)
        out[n_cols] = {
            "n_cols": n_cols, "reps": len(arr),
            "mean": round(float(arr.mean()), 6),
            "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 6),
            "p95": round(float(np.percentile(arr, ab.NOISE_PERCENTILE)), 6),
            "max": round(float(arr.max()), 6),
            "all": [round(float(x), 6) for x in arr],
        }
        LOG.info("噪声列 %d | mean=%s p95=%s", n_cols,
                 out[n_cols]["mean"], out[n_cols]["p95"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="ablation_v2.json")
    ap.add_argument("--skip-noise", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    src = cfg.META_DIR / args.input
    payload = json.loads(src.read_text(encoding="utf-8"))
    if payload.get("label_version") != "v2":
        raise RuntimeError("统计输入不是 v2 标签结果")

    cells: dict[str, dict] = {}
    pvals: dict[str, float | None] = {}
    for r in payload["results"]:
        key = f"{r['arm']}|{r['group']}|k={r['k']}"
        t = paired_t(r["per_seed_delta"])
        cells[key] = {
            "arm": r["arm"], "group": r["group"], "k": r["k"],
            "delta_median": r["delta_median"], "mean": t.get("mean"),
            "sd": t.get("sd"), "t": t.get("t"), "p": t.get("p"), "df": t.get("df"),
            "n": r["n_seeds"], "n_cols_with": r["n_cols_with"],
            "n_cols_without": r["n_cols_without"],
            "group_n_cols": r["n_cols_with"] - r["n_cols_without"],
        }
        pvals[key] = t.get("p")

    hm = holm(pvals)
    ic = group_mean_ic()
    sizes = sorted({c["group_n_cols"] for c in cells.values()})
    nn = {} if args.skip_noise else noise_null(sizes, ab.NOISE_REPLICATES, ab.SEEDS[0])

    for key, c in cells.items():
        c["p_holm"] = hm[key]["p_holm"]
        thr = (nn.get(c["group_n_cols"]) or {}).get("p95")
        c["noise_p95"] = thr
        gate_t = c["t"] is not None and abs(c["t"]) > ab.T_ABS_MIN
        gate_h = c["p_holm"] is not None and c["p_holm"] < ab.HOLM_ALPHA
        gate_n = thr is not None and c["delta_median"] > thr
        c["significant"] = bool(gate_t and gate_h and (args.skip_noise or gate_n))
        c["ic"] = ic.get(c["group"])
        c["verdict"] = qualitative_verdict(c["significant"], c["delta_median"], c["ic"])

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": args.input, "label_version": "v2",
        "protocol": payload.get("protocol", {}),
        "criteria": {
            "holm_alpha": ab.HOLM_ALPHA, "t_abs_min": ab.T_ABS_MIN,
            "noise_percentile": ab.NOISE_PERCENTILE,
            "n_comparisons": ab.N_COMPARISONS,
        },
        "noise_null": nn, "group_mean_ic": ic, "cells": cells,
        "n_significant": int(sum(c["significant"] for c in cells.values())),
        "seconds": round(time.time() - t0, 1),
    }
    (cfg.META_DIR / "ablation_stats_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# Stage 1 v2 留一消融统计判定", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s", "",
         f"显著细胞：{out['n_significant']} / {len(cells)}", "",
         "| 细胞 | Δ | t | p_holm | 噪声p95 | 判定 |", "|---|---:|---:|---:|---:|---|"]
    for key in sorted(cells):
        c = cells[key]
        L.append(f"| {key} | {c['delta_median']} | {c['t']} | {c['p_holm']} | "
                 f"{c['noise_p95']} | {'显著' if c['significant'] else '不显著'} |")
    (cfg.LOGS_DIR / "ablation_stats_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
