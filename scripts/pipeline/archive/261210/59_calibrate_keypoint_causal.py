"""标定因果关键点尺度的 k_k（已归档设计 05 §2：docs/archive/2026-12-08/05_关键点标签因果化.md）。

口径与旧标定（33_calibrate_keypoint_scale.py）**完全一致**：
  目标 = 每尺度相邻中心间距中位数 ≈ T_s（10 / 20 / 40 交易日）。
只把 `_pivot_gaps` 中的事后 zigzag 换成 `causal_centers`。
这样新的 k 可直接与旧的 1.2969/2.2109/3.5516 对照。

产出：`data/_meta/keypoint_scale_calib_causal.json`
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from core.labels.keypoints import scale_threshold, saturated_mask  # noqa: E402
from core.labels.keypoints_causal import causal_centers  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "calib33", Path(__file__).with_name("33_calibrate_keypoint_scale.py"))
m33 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m33)

OUT = cfg.META_DIR / "keypoint_scale_calib_causal.json"


def _gaps(nav: np.ndarray, base: np.ndarray, k: float,
          min_amp: float, min_span: int) -> np.ndarray:
    # base 已是 atr/close，直接乘 k；不要再反推 close（那是量纲错误）
    thr = np.clip(k * base, lb.KEYPOINT_THR_MIN, lb.KEYPOINT_THR_MAX)
    sat = saturated_mask(thr)
    c = causal_centers(nav, thr, sat, min_amp, min_span)
    if len(c) < 3:
        return np.empty(0, dtype=float)
    g = np.diff(c[:, 0]).astype(float)
    return g[g >= max(lb.KEYPOINT_MIN_GAP, min_span)]


def _fit(stocks: list[tuple[np.ndarray, np.ndarray]], target: float,
         min_amp: float, bisect: int, min_span: int) -> dict:
    lo, hi = lb.KEYPOINT_SCALE_K_MIN, lb.KEYPOINT_SCALE_K_MAX
    best_k, best_gap, best_err = lo, np.inf, np.inf
    for _ in range(bisect):
        mid = 0.5 * (lo + hi)
        gs = [_gaps(nav, base, mid, min_amp, min_span) for nav, base in stocks]
        cat = np.concatenate(gs) if gs else np.empty(0)
        if not len(cat):
            lo = mid
            continue
        med = float(np.median(cat))
        err = abs(med - target)
        if err < best_err:
            best_k, best_gap, best_err = mid, med, err
        if med > target:
            hi = mid
        else:
            lo = mid
    cat = np.concatenate([_gaps(nav, base, best_k, min_amp, min_span)
                          for nav, base in stocks])
    n_c = sum(len(_gaps(nav, base, best_k, min_amp, min_span)) for nav, base in stocks)
    return {"k": round(float(best_k), 4), "median_gap": round(float(best_gap), 2),
            "target": target, "min_span": min_span,
            "gap_p25": round(float(np.percentile(cat, 25)), 2) if len(cat) else None,
            "gap_p75": round(float(np.percentile(cat, 75)), 2) if len(cat) else None,
            "gap_min": int(cat.min()) if len(cat) else None,
            "n_centers": int(n_c),
            "centers_per_stock": round(n_c / max(len(stocks), 1), 2),
            "gap_in_range": bool(0.7 * target <= best_gap <= 1.4 * target),
            "span_ok": bool(len(cat) == 0 or cat.min() >= min_span)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stocks", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train-end", default="2022-12-31")
    ap.add_argument("--bisect", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    df = m33._load(a.train_end, a.stocks, a.seed)
    stocks = [m33._prep(g) for _, g in df.groupby("code", sort=False)]
    print(f"票 {len(stocks)}  载入 {time.time()-t0:.1f}s", flush=True)
    scales = {}
    for s in lb.KEYPOINT_SCALES:
        scales[s] = _fit(stocks, lb.SCALE_T[s], lb.KEYPOINT_MIN_AMP,
                         a.bisect, lb.KEYPOINT_MIN_SPAN[s])
        r = scales[s]
        print(f"  {s}: k={r['k']:.4f} median_gap={r['median_gap']} "
              f"centers/票={r['centers_per_stock']} pass={r['gap_in_range'] and r['span_ok']}",
              flush=True)
    ks = {s: scales[s]["k"] for s in lb.KEYPOINT_SCALES}
    obj = {"train_end": a.train_end, "n_stocks": len(stocks),
           "scales": scales, "k": ks,
           "gate": {"gap_in_range_all": all(scales[s]["gap_in_range"] for s in scales),
                    "span_ok_all": all(scales[s]["span_ok"] for s in scales),
                    "k_monotone": bool(ks["S"] < ks["M"] < ks["L"])},
           "elapsed_s": round(time.time() - t0, 1)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {OUT}  ({time.time()-t0:.1f}s)")
    print(json.dumps({"k": ks, "gate": obj["gate"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
