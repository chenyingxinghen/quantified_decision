"""Stage 1 Δ(k) 统计判定层（P0）。

读取 `29_ablation_delta_k.py` 产出的 Δ 结果，输出**显著性判定**。本脚本不训练
主模型（唯一例外是噪声列零假设，见下），只做统计后处理。

三件工具（参数预注册于 `config/ablation.py`）
------------------------------------------------
1. **配对 t**：每个细胞有 5 个 `per_seed_delta`（同种子 with/without 差分，天然配对）。
   对 0 做单样本 t 检验，df = n_seeds − 1。少种子时功效低，这是预注册的严格性，
   不因结果不好而增加种子。
2. **Holm step-down**：对 N = `N_COMPARISONS`（19）个 p 值做族错误率校正。
   19 个细胞里挑最大的那个，不做校正必然挑出假的。
3. **列数匹配的噪声列零假设**：Δ 天然包含"多几列就多几分散度"的成分。用与目标组
   **列数相同**的均匀噪声列替代真实特征，同模型、同种子、同评估池重训，得到 Δ_noise
   的分布。它的 95 分位即"纯噪声列能换来的 Δ"上界。只在空背景（k=0）测：空背景时
   容量红利最大，故对 k>0 的细胞构成**严格上界**（偏保守，不会放宽判据）。

判定（三条同时满足才算显著，缺一不可）
------------------------------------------------
    p_holm < HOLM_ALPHA  且  |t| > T_ABS_MIN  且  Δ_med > 同列数噪声 95 分位

用法
----
    python scripts/pipeline/29b_ablation_stats.py                  # 读正式结果
    python scripts/pipeline/29b_ablation_stats.py --input ablation_smoke.json
    python scripts/pipeline/29b_ablation_stats.py --skip-noise      # 只做 t + Holm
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

from config import pipeline as cfg  # noqa: E402
from config import ablation as ab  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("ablation_stats", "ablation_stats.log")
ALPHA_RIDGE = 1.0


def _load_module29():
    """按路径导入 29 号脚本（文件名以数字开头，不能直接 import）。"""
    spec = importlib.util.spec_from_file_location(
        "ablation29", ROOT / "scripts/pipeline/29_ablation_delta_k.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 1. 配对 t
def paired_t(deltas: list[float]) -> dict:
    """对配对差分序列做单样本 t 检验（H0: 均值 = 0）。"""
    a = np.asarray([x for x in deltas if np.isfinite(x)], dtype=float)
    n = len(a)
    if n < 2:
        return {"n": n, "mean": None if n == 0 else float(a.mean()), "sd": None,
                "t": None, "p": None, "df": max(n - 1, 0)}
    sd = float(a.std(ddof=1))
    mean = float(a.mean())
    if sd == 0:
        # 差分完全一致：方差为 0，t 无定义；用符号表示方向，p 记为 0（无限证据）
        return {"n": n, "mean": round(mean, 6), "sd": 0.0,
                "t": None if mean == 0 else float(np.sign(mean) * np.inf),
                "p": None if mean == 0 else 0.0, "df": n - 1}
    t = mean / (sd / np.sqrt(n))
    from scipy import stats
    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    return {"n": n, "mean": round(mean, 6), "sd": round(sd, 6),
            "t": round(float(t), 3), "p": round(p, 6), "df": n - 1}


# ---------------------------------------------------------------- 2. Holm
def holm(pvals: dict[str, float | None]) -> dict[str, dict]:
    """Holm step-down 校正。返回 {key: {p, p_holm, rank, reject}}。

    adjusted p_i = max_{j<=i} ( (N - j + 1) * p_(j) )，沿排序单调不减。
    缺失 p（样本不足）不参与校正，但计入 N：预注册的 N 是固定比较数，不能因为
    某些细胞没跑出来就缩小分母。
    """
    keys = [k for k, v in pvals.items() if v is not None]
    n_declared = ab.N_COMPARISONS
    out: dict[str, dict] = {}
    for k, v in pvals.items():
        out[k] = {"p": v, "p_holm": None, "rank": None, "reject": False}
    if not keys:
        return out
    order = sorted(keys, key=lambda k: pvals[k])
    m = max(n_declared, len(order))
    running = 0.0
    for i, k in enumerate(order, start=1):
        adj = (m - i + 1) * float(pvals[k])
        running = max(running, adj)
        out[k]["p_holm"] = round(min(1.0, running), 6)
        out[k]["rank"] = i
        out[k]["reject"] = out[k]["p_holm"] < ab.HOLM_ALPHA
    out["_meta"] = {"n_declared": n_declared, "n_tested": len(order)}
    return out


# ---------------------------------------------------------------- 3. 噪声零假设
def noise_null(sizes: list[int], reps: int, seed: int) -> dict[int, dict]:
    """列数匹配的噪声列零假设：同模型、同种子、同评估池。

    只测空背景（k=0）：此时 with 从 0 列加到 n 列，容量红利最大，对 k>0 细胞构成
    严格上界。噪声取 U(0,1)，量纲贴近 `_cs` 的截面分位。
    """
    mod29 = _load_module29()
    years_train = list(range(2009, 2023))
    years_val = [2023, 2024]
    LOG.info("噪声零假设：加载面板（train 抽样 frac=%.2f / val 全池）", ab.SAMPLE_FRAC)
    # 只取 code/date/标签，特征列由噪声生成
    tr_meta = mod29.load_panel(years_train, [], sample=True, seed=seed,
                               split_end=ab.SPLIT["train_end"])
    va_meta = mod29.load_panel(years_val, [], sample=False, seed=seed,
                               split_end=ab.SPLIT["val_end"], eval_pool=True)
    if len(tr_meta) == 0 or len(va_meta) == 0:
        raise RuntimeError("噪声零假设：面板为空")
    ytr = tr_meta["event_return_resid"].to_numpy(dtype="float32")
    yva = va_meta["event_return_resid"]
    dva = va_meta["date"]
    LOG.info("  train %d 行 / val %d 行", len(tr_meta), len(va_meta))

    # 基准 = 随机排序（与 29 的空背景口径一致）。用全零会让 argsort 按行序取前 5 只
    # （面板按 code 排序 = 低代码大盘股），基准偏低约 0.015，Δ_noise 会被抬成正值。
    from sklearn.linear_model import Ridge
    out: dict[int, dict] = {}
    for n_cols in sizes:
        deltas = []
        for r in range(reps):
            rng = np.random.default_rng(seed * 1000 + r)
            Xtr = rng.random((len(tr_meta), n_cols), dtype=np.float32)
            Xva = rng.random((len(va_meta), n_cols), dtype=np.float32)
            base_pred = rng.random(len(va_meta), dtype=np.float32)
            base = mod29.evaluate(pd.Series(base_pred), yva,
                                  dva)[ab.PRIMARY_METRIC]["mean"]
            m = Ridge(alpha=ALPHA_RIDGE)
            m.fit(Xtr, ytr)
            perf = mod29.evaluate(pd.Series(m.predict(Xva)), yva, dva)
            p = perf[ab.PRIMARY_METRIC]["mean"]
            if p is not None and base is not None:
                deltas.append(float(p - base))
        if not deltas:
            continue
        arr = np.asarray(deltas, dtype=float)
        out[n_cols] = {
            "n_cols": n_cols, "reps": len(arr),
            "mean": round(float(arr.mean()), 6),
            "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 6),
            "p50": round(float(np.percentile(arr, 50)), 6),
            "p95": round(float(np.percentile(arr, ab.NOISE_PERCENTILE)), 6),
            "p05": round(float(np.percentile(arr, 5)), 6),
            "max": round(float(arr.max()), 6),
            "all": [round(float(x), 6) for x in arr],
        }
        LOG.info("  n_cols=%d | Δ_noise 均值=%s p95=%s max=%s（%d 次）",
                 n_cols, out[n_cols]["mean"], out[n_cols]["p95"],
                 out[n_cols]["max"], len(arr))
    return out


# ---------------------------------------------------------------- 主流程
def group_size(g: str, gc: dict[str, list[str]]) -> int:
    return len(gc[g])


def classify_shape(deltas_by_k: dict[int, float], tol: float) -> str:
    """按 Δ 在 k 上的走势判读：increasing / flat / decreasing。

    跨度不超过噪声 95 分位（tol）时判为 flat——k 之间的差异落在噪声内，不解释为趋势。
    """
    ks = sorted(k for k in deltas_by_k if k != len(ab.GROUPS) - 1)  # LOFO 不参与形状
    if len(ks) < 2:
        return "insufficient"
    v = np.asarray([deltas_by_k[k] for k in ks], dtype=float)
    span = float(v.max() - v.min())
    if span <= tol:
        return "flat"
    # 单调性：k 与 Δ 的秩相关
    from scipy.stats import spearmanr
    rho = float(spearmanr(np.asarray(ks, dtype=float), v).statistic)
    if not np.isfinite(rho):
        return "flat"
    if rho > 0 and (v[-1] - v[0]) > ab.SHAPE_EPS:
        return "increasing"
    if rho < 0 and (v[-1] - v[0]) < -ab.SHAPE_EPS:
        return "decreasing"
    return "flat"


def group_mean_ic() -> dict[str, float | None]:
    """每个维度组的组内平均单因子 IC（复用 active_column_verification.json，不重跑模型）。"""
    p = cfg.META_DIR / "active_column_verification.json"
    fg = cfg.META_DIR / "feature_groups.json"
    if not (p.exists() and fg.exists()):
        LOG.warning("缺少 active_column_verification.json / feature_groups.json，跳过 IC 定性判读")
        return {}
    ver = json.loads(p.read_text(encoding="utf-8")).get("results", {})
    groups = json.loads(fg.read_text(encoding="utf-8"))["columns"]
    acc: dict[str, list[float]] = {}
    for rec in groups:
        if rec["status"] != "POOL" or rec["group"] not in ab.GROUPS:
            continue
        ic = (ver.get(rec["column"]) or {}).get("ic_mean")
        if ic is not None and np.isfinite(ic):
            acc.setdefault(rec["group"], []).append(float(ic))
    return {g: (round(float(np.mean(v)), 5) if v else None) for g, v in acc.items()}


def ic_state(ic: float | None) -> str:
    if ic is None:
        return "unknown"
    if abs(ic) < ab.IC_WEAK:
        return "weak_ic"
    return "pos_ic" if ic > 0 else "neg_ic"


def qualitative_verdict(significant: bool, delta: float | None, ic: float | None) -> str:
    if delta is None:
        return "无数据"
    high = bool(significant) and delta > 0
    return ab.QUALITATIVE_MAP.get(("high_delta" if high else "low_delta", ic_state(ic)),
                                  "未定")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="结果文件名（默认自动探测正式/ smoke）")
    ap.add_argument("--skip-noise", action="store_true", help="跳过噪声零假设")
    ap.add_argument("--reps", type=int, default=ab.NOISE_REPLICATES)
    ap.add_argument("--noise-seed", type=int, default=ab.SEEDS[0])
    args = ap.parse_args()

    if args.input:
        src = cfg.META_DIR / args.input
    else:
        full = cfg.META_DIR / "ablation_delta_k.json"
        src = full if full.exists() else cfg.META_DIR / "ablation_smoke.json"
    if not src.exists():
        LOG.error("找不到 Δ 结果文件：%s（先跑 29_ablation_delta_k.py --run）", src)
        return 1
    data = json.loads(src.read_text(encoding="utf-8"))
    results = data.get("results", [])
    if not results:
        LOG.error("%s 里没有 results", src)
        return 1
    LOG.info("读取 %s（mode=%s，%d 条 Δ）", src.name, data.get("mode"), len(results))

    mod29 = _load_module29()
    gc = {g: v for g, v in mod29.group_columns().items()}

    # ---- 1. 配对 t ----
    stats: dict[str, dict] = {}
    for r in results:
        key = f"{r['arm']}|{r['group']}|k={r['k']}"
        t = paired_t(r.get("per_seed_delta", []))
        stats[key] = {"arm": r["arm"], "group": r["group"], "k": r["k"],
                      "delta_median": r.get("delta_median"),
                      "n_cols_with": r.get("n_cols_with"),
                      "n_cols_without": r.get("n_cols_without"),
                      "is_lofo": r.get("is_lofo", False),
                      "group_n_cols": group_size(r["group"], gc), **t}

    # ---- 2. Holm（每个臂分别校正；N 用预注册值）----
    for arm in sorted({s["arm"] for k, s in stats.items() if not k.startswith("_")}):
        keys = [k for k, s in stats.items() if not k.startswith("_") and s["arm"] == arm]
        h = holm({k: stats[k]["p"] for k in keys})
        meta = h.pop("_meta", {})
        for k in keys:
            stats[k]["p_holm"] = h[k]["p_holm"]
            stats[k]["holm_rank"] = h[k]["rank"]
            stats[k]["holm_reject"] = h[k]["reject"]
        stats.setdefault("_holm_meta", {})[arm] = meta

    # ---- 3. 噪声零假设 ----
    noise: dict[int, dict] = {}
    if not args.skip_noise:
        sizes = sorted({int(s["group_n_cols"]) for k, s in stats.items()
                        if not k.startswith("_")})
        LOG.info("噪声零假设列数集合 %s（%d 次重复）", sizes, args.reps)
        t0 = time.time()
        noise = noise_null(sizes, args.reps, args.noise_seed)
        LOG.info("噪声零假设耗时 %.0fs", time.time() - t0)

    # ---- 判定 ----
    for k, s in stats.items():
        if k.startswith("_"):
            continue
        thr = noise.get(int(s["group_n_cols"]), {}).get("p95")
        s["noise_p95"] = thr
        t_ok = s.get("t") is not None and abs(s["t"]) > ab.T_ABS_MIN
        p_ok = s.get("p_holm") is not None and s["p_holm"] < ab.HOLM_ALPHA
        n_ok = (thr is not None and s.get("delta_median") is not None
                and s["delta_median"] > thr)
        s["gate_t"] = bool(t_ok)
        s["gate_holm"] = bool(p_ok)
        s["gate_noise"] = bool(n_ok)
        s["significant"] = bool(t_ok and p_ok and n_ok)
        s["gate_missing"] = [g for g, ok in (("t", t_ok), ("holm", p_ok),
                                             ("noise", n_ok)) if not ok]

    # ---- 定性判读：LOFO Δ × 单因子 IC（只做 k=4 时替代曲线形状）----
    gic = group_mean_ic()
    for k, s in stats.items():
        if k.startswith("_"):
            continue
        ic = gic.get(s["group"])
        s["group_mean_ic"] = ic
        s["ic_state"] = ic_state(ic)
        s["qualitative"] = qualitative_verdict(s["significant"],
                                               s.get("delta_median"), ic)

    # ---- 形状判读（仅在跑了多个 k 时有意义）----
    shapes: dict[str, dict] = {}
    for arm in sorted({s["arm"] for k, s in stats.items() if not k.startswith("_")}):
        for g in ab.GROUPS:
            seq = {s["k"]: s["delta_median"] for k, s in stats.items()
                   if not k.startswith("_") and s["arm"] == arm and s["group"] == g
                   and s["delta_median"] is not None}
            if not seq:
                continue
            tol = max(float(noise.get(group_size(g, gc), {}).get("p95") or 0.0), 0.0)
            shapes[f"{arm}|{g}"] = {"arm": arm, "group": g, "seq": seq,
                                    "shape": classify_shape(seq, tol),
                                    "flat_tol": round(tol, 6)}

    # ---- 输出 ----
    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "source": src.name, "source_mode": data.get("mode"),
           "protocol": data.get("protocol"),
           "criteria": {"holm_alpha": ab.HOLM_ALPHA, "t_abs_min": ab.T_ABS_MIN,
                        "noise_percentile": ab.NOISE_PERCENTILE,
                        "n_comparisons": ab.N_COMPARISONS,
                        "min_seeds_for_claim": ab.MIN_SEEDS_FOR_CLAIM},
           "noise_null": noise, "group_mean_ic": gic,
           "cells": stats, "shapes": shapes}
    (cfg.META_DIR / "ablation_stats.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    _write_report(out, stats, shapes, noise)
    n_sig = sum(1 for k, s in stats.items()
                if not k.startswith("_") and s.get("significant"))
    LOG.info("完成：%d 个细胞，显著 %d 个 → data/_meta/ablation_stats.json",
             len([k for k in stats if not k.startswith("_")]), n_sig)
    return 0


def _write_report(out: dict, stats: dict, shapes: dict, noise: dict) -> None:
    L = ["# Stage 1 Δ(k) 统计判定", "",
         f"来源 `{out['source']}`（mode={out['source_mode']}）；"
         f"生成 {out['generated_at']}", "",
         "判据（三条同时满足才判显著）：`p_holm < "
         f"{ab.HOLM_ALPHA}` 且 `|t| > {ab.T_ABS_MIN}` 且 "
         f"`Δ_med > 同列数噪声 {ab.NOISE_PERCENTILE:.0f} 分位`。", ""]
    L += ["## 1. 噪声零假设（容量红利上界）", "",
          "| 列数 | 重复 | 均值 | p95 | max |", "|---:|---:|---:|---:|---:|"]
    for n, d in sorted(noise.items()):
        L.append(f"| {n} | {d['reps']} | {d['mean']:+.5f} | {d['p95']:+.5f} | {d['max']:+.5f} |")
    L += ["", "## 2. 细胞判定", "",
          "| 臂 | 组 | k | Δ_med | t | p | p_holm | 噪声p95 | 判定 | 门禁缺口 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    rows = [(k, s) for k, s in stats.items() if not k.startswith("_")]
    rows.sort(key=lambda kv: (str(kv[1]["arm"]), str(kv[1]["group"]), int(kv[1]["k"])))
    for _, s in rows:
        thr_s = "-" if s["noise_p95"] is None else f"{s['noise_p95']:+.5f}"
        miss = ",".join(s["gate_missing"]) if s["gate_missing"] else "-"
        L.append(f"| {s['arm']} | {s['group']} | {s['k']} | {s['delta_median']:+.5f} | "
                 f"{s['t']} | {s['p']} | {s['p_holm']} | {thr_s} | "
                 f"{'显著' if s['significant'] else '不显著'} | {miss} |")
    L += ["", "## 3. 定性判读（LOFO Δ × 组内平均单因子 IC）", "",
          "IC 取该组 POOL 列的 IC 均值（复用 `active_column_verification.json`，不重跑模型）；"
          f"`|IC| < {ab.IC_WEAK}` 记为单独无效。", "",
          "| 臂 | 组 | 组内平均IC | IC 状态 | LOFO Δ | 显著 | 定性判读 |",
          "|---|---|---:|---|---|---|---|"]
    rows3 = [(k, s) for k, s in stats.items() if not k.startswith("_")]
    rows3.sort(key=lambda kv: (str(kv[1]["arm"]), str(kv[1]["group"])))
    for _, s in rows3:
        ic = "-" if s.get("group_mean_ic") is None else f"{s['group_mean_ic']:+.5f}"
        L.append(f"| {s['arm']} | {s['group']} | {ic} | {s.get('ic_state', '-')} | "
                 f"{s['delta_median']:+.5f} | "
                 f"{'显著' if s['significant'] else '不显著'} | "
                 f"{s.get('qualitative', '-')} |")

    multi_k = len({s["k"] for k, s in stats.items() if not k.startswith("_")}) > 1
    if multi_k:
        L += ["", "## 4. 形状判读（多 k 时才有意义）", "",
              "| 臂 | 组 | Δ(k) 序列 | LOFO(k=4) | 判读 | 平坦容差 |",
              "|---|---|---|---|---|---:|"]
        for key in sorted(shapes):
            v = shapes[key]
            main = {k: d for k, d in v["seq"].items() if k != len(ab.GROUPS) - 1}
            lofo = v["seq"].get(len(ab.GROUPS) - 1)
            seq = " · ".join(f"k{k}:{d:+.4f}" for k, d in sorted(main.items())) or "-"
            L.append(f"| {v['arm']} | {v['group']} | {seq} | "
                     f"{'-' if lofo is None else f'{lofo:+.4f}'} | "
                     f"{v['shape']} | {v['flat_tol']:+.5f} |")
    L.append("")
    (cfg.LOGS_DIR / "ablation_stats.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
