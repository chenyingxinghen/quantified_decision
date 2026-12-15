"""局部极大值 vs 全局 Top-K+NMS：同预算换点的 A/B（`03` §15）。

## 为什么单独做这个 A/B

`03` §14.9.1 发现「FP 近（±5~10 日）超额 +1.0%~+5.1%，全为正」，
而 FP 远（>10 日）是 −1.9%~−3.4%。也就是说**同一个名额，落在附近几乎免费、落在远处是负的**。
`topk_nms` 的两个副作用正好把它推向远处：

    1. 固定 ±5 抑制，把「相隔 ≈5 日的两个真事件」并成一个提名，第二个名额被挤走；
    2. 被挤走的名额必须落到别的地方 —— 只能是远离任何事件的低分日。

局部极大值先只承认「峰」，相邻日重复提名的抑制交给峰的自然间隔，于是名额落在
分数结构的拐点上，而不是被 NMS 逼到序列别处。**预算 k 与 alpha 完全不动**，
这是同预算换点，不是多提名。

## 变体

    base      Top-K + NMS(5)        现行生产口径
    nms1      Top-K + NMS(1)        对照：只抑制相邻日。用来分离「局部极大值的功劳」
                                    与「NMS 太狠的锅」——若 nms1 就能拿到全部收益，
                                    那结论是「tol 设错了」，不是「峰更好」
    lm1/2/3   局部极大值（half=1/2/3），不足 k 用全局降序补足
    lm_free   局部极大值不补足        峰数由数据决定，看密度与每次提名的收益

## 指标

固定 k 下必然报 recall（分母 n_true 相同，可比）。但真正决定该不该换的是
**每次提名的 fwd20 超额**——它把「命中质量」和「提名数量」压成一个数，
也是 §14.9.4 排序所依据的那个量。

用法：
    python scripts/diagnostics/52_local_maxima.py
    python scripts/diagnostics/52_local_maxima.py --seed-dir artifacts/models/stage_keypoint/<dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402

m49 = import_module("scripts.diagnostics.49_event_accuracy")
m51 = import_module("scripts.diagnostics.51_error_cost")
load_pred, load_truth = m49.load_pred, m49.load_truth
nms_pick, nearest_dists, budget_k = m49.nms_pick, m49.nearest_dists, m49.budget_k

from scripts.models.train_stage_keypoint import locmax_pick  # noqa: E402

ART = cfg.ROOT / "artifacts" / "models" / "stage_keypoint"
OUT = cfg.META_DIR / "stage_keypoint_local_maxima.json"

TOLS = (1, 2, 3, 5)          # 紧容差扫描（同 49）
H = 20                       # 前瞻窗口（同 51）
TP_TOL = 5                   # 命中半径（与门禁一致）
NEAR_TOL = 10                # 5~10 日算 FP 近（§14.9.1 的灰区）
ALPHAS = (0.5, 1.0)          # 预算：α=1.0 是门禁 oracle 口径；0.5 是预算不足的真实场景
VARIANTS = ("base", "nms1", "lm1", "lm2", "lm3", "lm_free")
KINDS = ("TP", "FP_near", "FP_far")
FREE_K = 10 ** 9             # lm_free 用：不补足


def pick(variant: str, score: np.ndarray, k: int) -> np.ndarray:
    if variant == "base":
        return nms_pick(score, k, tol=TP_TOL)
    if variant == "nms1":
        return nms_pick(score, k, tol=1)
    if variant.startswith("lm"):
        if variant == "lm_free":
            return locmax_pick(score, FREE_K, half=2, fill=False)
        return locmax_pick(score, k, half=int(variant[2]))
    raise ValueError(variant)


def new_cell() -> dict:
    return {v: {"n_pred": 0, "n_true": 0,
                "hit_true": {t: 0 for t in TOLS},
                "hit_pred": {t: 0 for t in TOLS},
                "kind": {kk: {"n": 0, "ex": 0.0} for kk in KINDS},
                "ex_stock": {}, "n_stock": {},
                "lead_sum": 0, "lead_n": 0,
                "early": 0, "exact": 0, "late": 0} for v in VARIANTS}


def one_cell(df: pd.DataFrame, scale: str, cls: int, alpha: float) -> dict:
    """票内固定预算提名，逐变体累计。位置即「按 (code,date) 排序后的行内序号」。"""
    cu, col = f"c{scale}", f"p{scale}_{'U' if cls == 1 else 'D'}"
    acc = new_cell()
    for code, g in df.groupby("code", sort=False):
        lab = g[cu].to_numpy()
        t_idx = np.flatnonzero(lab == cls)
        if len(t_idx) == 0:
            continue
        score = g[col].to_numpy(dtype=np.float64)
        k = budget_k(len(g), alpha, len(t_idx))
        if k == 0:
            continue
        ex = g["excess"].to_numpy(dtype=np.float64)
        code = str(code)
        for v in VARIANTS:
            p_idx = pick(v, score, k)
            if len(p_idx) == 0:
                continue
            s = acc[v]
            s["n_true"] += len(t_idx)
            s["n_pred"] += len(p_idx)
            d_true = np.abs(nearest_dists(t_idx, p_idx))
            d_pred = np.abs(nearest_dists(p_idx, t_idx))
            for t in TOLS:
                s["hit_true"][t] += int((d_true <= t).sum())
                s["hit_pred"][t] += int((d_pred <= t).sum())
            kind = np.where(d_pred <= TP_TOL, "TP",
                            np.where(d_pred <= NEAR_TOL, "FP_near", "FP_far"))
            e = ex[p_idx]
            ok = np.isfinite(e)
            for kk in KINDS:
                m = (kind == kk) & ok
                s["kind"][kk]["n"] += int(m.sum())
                s["kind"][kk]["ex"] += float(e[m].sum())
            # 每次提名的超额均值（按票求和，便于聚类显著性）
            s["ex_stock"][code] = s["ex_stock"].get(code, 0.0) + float(e[ok].sum())
            s["n_stock"][code] = s["n_stock"].get(code, 0) + int(ok.sum())
            ld = nearest_dists(t_idx, p_idx)
            s["lead_sum"] += int(ld.sum())
            s["lead_n"] += len(ld)
            s["early"] += int((ld < 0).sum())
            s["exact"] += int((ld == 0).sum())
            s["late"] += int((ld > 0).sum())
    return acc


def summarize(acc: dict, n_rows: int) -> dict:
    out = {}
    for v in VARIANTS:
        s = acc[v]
        npd, nt = max(s["n_pred"], 1), max(s["n_true"], 1)
        c = {
            "n_pred": s["n_pred"], "n_true": s["n_true"],
            "nomination_density": round(s["n_pred"] / max(n_rows, 1), 5),
            "recall": {f"tol{t}": round(s["hit_true"][t] / nt, 4) for t in TOLS},
            "precision": {f"tol{t}": round(s["hit_pred"][t] / npd, 4) for t in TOLS},
            "kind_share": {kk: round(s["kind"][kk]["n"] / npd, 4) for kk in KINDS},
            "kind_excess": {kk: (round(s["kind"][kk]["ex"] / s["kind"][kk]["n"], 5)
                                 if s["kind"][kk]["n"] else None) for kk in KINDS},
        }
        # **每次提名的平均超额**：本节的核心判据
        tot_ex = sum(s["kind"][kk]["ex"] for kk in KINDS)
        tot_n = sum(s["kind"][kk]["n"] for kk in KINDS)
        c["excess_per_nomination"] = round(tot_ex / max(tot_n, 1), 5)
        if s["lead_n"]:
            c["lead"] = {
                "mean": round(s["lead_sum"] / s["lead_n"], 2),
                "share_early": round(s["early"] / s["lead_n"], 4),
                "share_exact": round(s["exact"] / s["lead_n"], 4),
                "share_late": round(s["late"] / s["lead_n"], 4),
            }
        # 按票的平均超额均值（显著性用这个，不是上面那个比率）
        vals = [s["ex_stock"][c0] / s["n_stock"][c0]
                for c0 in s["ex_stock"] if s["n_stock"][c0] > 0]
        c["per_stock_excess_mean"] = round(float(np.mean(vals)), 5) if vals else None
        out[v] = c
    return out


def clustered_pair(acc: dict, va: str, vb: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """逐票配对：变体 a − 变体 b 的「每股平均提名超额」差，符号翻转置换求 p。"""
    ka, kb = acc[va], acc[vb]
    codes = [c for c in ka["ex_stock"]
             if kb["n_stock"].get(c, 0) > 0 and ka["n_stock"].get(c, 0) > 0]
    if len(codes) < 10:
        return {"n_stocks": len(codes)}
    d = np.array([ka["ex_stock"][c] / ka["n_stock"][c]
                  - kb["ex_stock"][c] / kb["n_stock"][c] for c in codes])
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(d)))
    null = (signs * d).mean(axis=1)
    return {"n_stocks": int(len(codes)), "diff_per_stock": round(obs, 5),
            "p": round(float((np.abs(null) >= abs(obs)).mean()), 4),
            "win_rate": round(float((d > 0).mean()), 4)}


def eval_seed(d: Path) -> dict:
    print(f"\n[artifact] {d.name}")
    pred = load_pred(d)
    truth = load_truth()
    df = pred.merge(truth, on=["code", "date"], how="left")
    del pred, truth
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    d0, d1 = str(df.date.min())[:10], str(df.date.max())[:10]
    print(f"  {len(df):,} 行 / {df.code.nunique()} 票 / {d0}~{d1}")

    print(f"  [fwd] 取 {d0}~{d1} 的 fwd{H}（扣横截面中位）")
    fr = m51.forward_return(d0, d1, H)
    fr["code"] = fr["code"].astype(str)
    df["code"] = df["code"].astype(str)
    df = df.merge(fr, on=["code", "date"], how="left").sort_values(
        ["code", "date"]).reset_index(drop=True)
    print(f"  [fwd] 覆盖率 {float(df['fwd'].notna().mean()):.1%}")

    rep: dict = {"artifact": d.name, "horizon": H, "tp_tol": TP_TOL, "near_tol": NEAR_TOL,
                 "alphas": list(ALPHAS), "variants": list(VARIANTS),
                 "rows": int(len(df)), "stocks": int(df.code.nunique())}
    for s in lb.KEYPOINT_SCALES:
        rep[s] = {}
        for cls, name in ((1, "U"), (2, "D")):
            rep[s][name] = {}
            for a in ALPHAS:
                acc = one_cell(df, s, cls, a)
                sm = summarize(acc, len(df))
                sm["sig_vs_base"] = {v: clustered_pair(acc, v, "base")
                                     for v in VARIANTS if v != "base"}
                rep[s][name][f"alpha_{a}"] = sm

                print(f"  [{s}-{name}] α={a}")
                print("    " + " " * 14 + "".join(f"{t:>9}" for t in
                                                  ("r@±1", "r@±2", "r@±3", "r@±5", "超额/次")))
                for v in VARIANTS:
                    c = sm[v]
                    r = c["recall"]
                    print(f"    {v:<12s}" + "".join(f"{r[f'tol{t}']:>9.3f}" for t in TOLS)
                          + f"{c['excess_per_nomination']:>+9.4f}"
                          + f"  k={c['n_pred']:,}")
                sb = sm["sig_vs_base"]
                for v in VARIANTS[1:]:
                    g = sb.get(v, {})
                    if "diff_per_stock" in g:
                        print(f"      {v} − base: {g['diff_per_stock']:+.5f} "
                              f"(p={g['p']}, 胜率 {g['win_rate']:.1%}, n={g['n_stocks']})")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", nargs="*", default=None, dest="seed_dir")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    dirs = ([Path(p) for p in a.seed_dir] if a.seed_dir else [m49.latest_dir()])
    out = {"seeds": {}}
    for d in dirs:
        out["seeds"][d.name] = eval_seed(d)
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[write] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
