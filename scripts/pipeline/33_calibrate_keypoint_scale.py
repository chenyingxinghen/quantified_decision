"""标定关键点尺度阈值系数 k_k（03 §2.2 / §6.1-1）。

目标：使尺度 s 在训练期的枢轴间距**中位数 ≈ T_s**（10 / 20 / 40 交易日）。
方法：间距对 k 单调（k 越大 θ 越大、枢轴越少、间距越长），二分。
产出：`data/_meta/keypoint_scale_calib.json`。

同时输出 §6.1 的诊断量（间距分布、枢轴率、段幅度中位、尺度包含率），供门禁判定。

性能：抽样 STOCKS 只票、每尺度 BISECT 次 zigzag（每票 O(n) 单遍）。
      STOCKS×3×BISECT×n ≈ 300×3×12×3000 ≈ 3.2e7 步，实测 < 60 s。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from core.labels.keypoints import (zigzag_pivots, merge_small_segments,  # noqa: E402
                                   scale_threshold, saturated_mask)

OUT = cfg.DATA_DIR / "_meta" / "keypoint_scale_calib.json"
COLS = ["code", "date", "high", "low", "close", "preclose", "nav", "is_suspended"]


def _load(train_end: str, stocks: int, seed: int) -> pd.DataFrame:
    parts = []
    for y in range(2009, int(train_end[:4]) + 1):
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=COLS,
                                         filters=[("date", "<=", train_end)]))
    if not parts:
        raise SystemExit(f"clean 数据缺失: {cfg.CLEAN_DIR}")
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["code", "date"], keep="last")
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    codes = np.sort(df["code"].unique())
    if stocks and stocks < len(codes):
        rng = np.random.default_rng(seed)
        codes = np.sort(rng.choice(codes, size=stocks, replace=False))
    return df[df["code"].isin(codes)].reset_index(drop=True)


def _prep(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """返回 (nav, atr/close)。ATR 口径与 32_build_labels_v2 一致。"""
    high = g["high"].to_numpy(float)
    low = g["low"].to_numpy(float)
    close = g["close"].to_numpy(float)
    pre = g["preclose"].to_numpy(float)
    tr = np.maximum.reduce([high - low, np.abs(high - pre), np.abs(low - pre)])
    atr = (pd.Series(tr).rolling(lb.ATR_WIN, min_periods=int(lb.ATR_WIN * 0.8))
           .mean().to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        base = atr / close
    base = np.where(np.isfinite(base) & (close > 0), base, np.nan)
    return g["nav"].to_numpy(float), base


def _pivot_gaps(nav: np.ndarray, base: np.ndarray, k: float,
                min_amp: float, min_span: int) -> tuple[np.ndarray, np.ndarray]:
    """给定 k，返回 (间距数组, 枢轴索引)。与标注器完全同一套约束。"""
    thr = np.clip(k * base, lb.KEYPOINT_THR_MIN, lb.KEYPOINT_THR_MAX)
    sat = saturated_mask(thr)
    piv = zigzag_pivots(nav, thr)
    if len(piv):
        piv = piv[~sat[piv]]
    piv = merge_small_segments(piv, nav, min_amp, min_span)
    if len(piv) < 3:
        return np.empty(0, dtype=float), piv
    gaps = np.diff(piv).astype(float)
    gaps = gaps[gaps >= max(lb.KEYPOINT_MIN_GAP, min_span)]
    return gaps, piv


def _median_gap(nav: np.ndarray, base: np.ndarray, k: float,
                min_amp: float, min_span: int) -> float:
    gaps, _ = _pivot_gaps(nav, base, k, min_amp, min_span)
    return float(np.median(gaps)) if len(gaps) else np.inf


def _calibrate(stocks: list[tuple[np.ndarray, np.ndarray]], target: float,
               min_amp: float, bisect: int, min_span: int) -> dict:
    lo, hi = lb.KEYPOINT_SCALE_K_MIN, lb.KEYPOINT_SCALE_K_MAX
    best_k, best_gap, best_err = lo, np.inf, np.inf

    for _ in range(bisect):
        mid = 0.5 * (lo + hi)
        gaps_all = [g for nav, base in stocks
                    for g in _pivot_gaps(nav, base, mid, min_amp, min_span)[0]]
        if not gaps_all:
            lo = mid  # 枢轴过少 → 阈值太大 → 降 k
            continue
        med = float(np.median(gaps_all))
        err = abs(med - target)
        if err < best_err:
            best_k, best_gap, best_err = mid, med, err
        if med > target:
            hi = mid
        else:
            lo = mid

    # 用 best_k 汇总诊断量
    gaps_all, n_piv, n_gaps = [], 0, 0
    amp_all = []
    for nav, base in stocks:
        g, piv = _pivot_gaps(nav, base, best_k, min_amp, min_span)
        gaps_all.append(g)
        n_piv += len(piv)
        n_gaps += len(g)
        if len(piv) >= 2:
            v = nav[piv]
            ok = np.isfinite(v) & (v > 0)
            if ok.sum() >= 2:
                amp = np.abs(np.diff(v[ok]) / v[ok][:-1])
                amp_all.append(amp)
    gaps_cat = np.concatenate(gaps_all) if gaps_all else np.empty(0)
    amps = np.concatenate(amp_all) if amp_all else np.empty(0)
    return {
        "k": round(float(best_k), 4),
        "median_gap": round(float(best_gap), 2),
        "target": target,
        "min_span": min_span,
        "gap_p25": round(float(np.percentile(gaps_cat, 25)), 2) if len(gaps_cat) else None,
        "gap_p75": round(float(np.percentile(gaps_cat, 75)), 2) if len(gaps_cat) else None,
        "gap_min": int(gaps_cat.min()) if len(gaps_cat) else None,
        "amp_median": round(float(np.median(amps)), 4) if len(amps) else None,
        "n_pivots": int(n_piv),
        "n_segments": int(n_gaps),
        "pivots_per_stock": round(n_piv / max(len(stocks), 1), 2),
        "gap_in_range": bool(0.7 * target <= best_gap <= 1.4 * target),
        "span_ok": bool(len(gaps_cat) == 0 or gaps_cat.min() >= min_span),
    }


def _inclusion(stocks: list[tuple[np.ndarray, np.ndarray]], ks: dict,
               min_amp: float) -> dict:
    """§6.1-2 尺度包含：L 枢轴应基本落在 S 枢轴集合内（路径依赖，允许少量违例）。"""
    pairs = [("M", "S"), ("L", "M")]
    out = {}
    for coarse, fine in pairs:
        hit = tot = 0
        for nav, base in stocks:
            pc = merge_small_segments(
                zigzag_pivots(nav, np.clip(ks[coarse] * base, lb.KEYPOINT_THR_MIN,
                                           lb.KEYPOINT_THR_MAX)), nav, min_amp,
                lb.KEYPOINT_MIN_SPAN[coarse])
            pf = set(merge_small_segments(
                zigzag_pivots(nav, np.clip(ks[fine] * base, lb.KEYPOINT_THR_MIN,
                                           lb.KEYPOINT_THR_MAX)), nav, min_amp,
                lb.KEYPOINT_MIN_SPAN[fine]).tolist())
            if len(pc):
                tot += len(pc)
                hit += sum(1 for i in pc if int(i) in pf)
        out[f"{coarse}_in_{fine}"] = round(hit / tot, 4) if tot else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stocks", type=int, default=300, help="抽样票数（0=全量）")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train-end", default="2022-12-31")
    ap.add_argument("--bisect", type=int, default=12)
    ap.add_argument("--include-check", action="store_true", help="额外跑 §6.1-2 包含率")
    a = ap.parse_args()

    t0 = time.time()
    df = _load(a.train_end, a.stocks, a.seed)
    n_stocks = df["code"].nunique()
    print(f"[load] {len(df):,} 行 / {n_stocks} 票 / {time.time()-t0:.1f}s")

    t1 = time.time()
    stocks = []
    for _, g in df.groupby("code", sort=False):
        if len(g) < 120:
            continue
        nav, base = _prep(g)
        if np.isfinite(nav).sum() < 120:
            continue
        stocks.append((nav, base))
    print(f"[prep] {len(stocks)} 票可用于标定 / {time.time()-t1:.1f}s")

    t2 = time.time()
    res = {}
    for s in lb.KEYPOINT_SCALES:
        r = _calibrate(stocks, lb.SCALE_T[s], lb.KEYPOINT_MIN_AMP, a.bisect,
                       lb.KEYPOINT_MIN_SPAN[s])
        res[s] = r
        flag = "OK" if (r["gap_in_range"] and r["span_ok"]) else "FAIL"
        print(f"[{s}] k={r['k']:.3f} median_gap={r['median_gap']} "
              f"(target {r['target']}, min_span {r['min_span']}) "
              f"p25/p75={r['gap_p25']}/{r['gap_p75']} min={r['gap_min']} "
              f"piv/stock={r['pivots_per_stock']} amp_med={r['amp_median']} {flag}")
    print(f"[calib] {time.time()-t2:.1f}s")

    ks = {s: res[s]["k"] for s in lb.KEYPOINT_SCALES}
    payload = {
        "train_end": a.train_end,
        "n_stocks": n_stocks,
        "n_stocks_used": len(stocks),
        "min_amp": lb.KEYPOINT_MIN_AMP,
        "min_span": dict(lb.KEYPOINT_MIN_SPAN),
        "scales": res,
        "k": ks,
        "gate": {
            "gap_in_range_all": all(res[s]["gap_in_range"] for s in lb.KEYPOINT_SCALES),
            "span_ok_all": all(res[s]["span_ok"] for s in lb.KEYPOINT_SCALES),
            "k_monotone": ks["S"] < ks["M"] < ks["L"],
        },
    }
    if a.include_check:
        t3 = time.time()
        payload["inclusion"] = _inclusion(stocks, ks, lb.KEYPOINT_MIN_AMP)
        print(f"[inclusion] {payload['inclusion']} / {time.time()-t3:.1f}s")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[write] {OUT}  总耗时 {time.time()-t0:.1f}s")
    print(f"[gate] {payload['gate']}")
    return 0 if payload["gate"]["gap_in_range_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
