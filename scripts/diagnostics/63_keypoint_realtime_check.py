"""因果标签可实现性硬验证：用截断到 t 的数据能否算出与全量相同的 y[t]？

方法：对每票随机抽 20 个确认日 t，把 nav/thr 截断到 [0, t]，
用同一个 causal_centers + causal_soft_labels 重算，比对 y[t] 与全量 y[t]。
若全部一致 ⇒ 标签在 t 时刻完全可判定，推理时不需要未来数据。

对照组：v2 的 keypoint_labels 用未来端点，截断后 y[t] 必然改变（前视证据）。

产出：data/_meta/keypoint_causal_realtime_check.json
"""
from __future__ import annotations

import json
import sys
import importlib.util
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import labels as lb
from config import pipeline as cfg
from core.labels.keypoints import scale_threshold, saturated_mask, keypoint_labels
from core.labels.keypoints_causal import (causal_centers, causal_soft_labels,
                                          keypoint_labels_causal)

CALIB = cfg.META_DIR / "keypoint_scale_calib_causal.json"
COLS = ["code", "date", "high", "low", "close", "preclose", "nav", "is_suspended"]
N_STOCKS = 40
N_POINTS = 20


def atr_of(g: pd.DataFrame) -> np.ndarray:
    h, lo = g["high"].to_numpy(float), g["low"].to_numpy(float)
    c, pre = g["close"].to_numpy(float), g["preclose"].to_numpy(float)
    tr = np.maximum.reduce([h - lo, np.abs(h - pre), np.abs(lo - pre)])
    return (pd.Series(tr).rolling(lb.ATR_WIN, min_periods=int(lb.ATR_WIN * 0.8))
            .mean().to_numpy())


def main() -> None:
    ks = {s: float(v) for s, v in json.loads(CALIB.read_text(encoding="utf-8"))["k"].items()}
    parts = []
    for y in (2023, 2024):
        parts.append(pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet", columns=COLS))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["code", "date"], keep="last")
    codes = np.sort(df["code"].unique())
    rng = np.random.default_rng(7)
    codes = rng.choice(codes, size=min(N_STOCKS, len(codes)), replace=False)

    stats = {"causal": {"points": 0, "match": 0}, "v2": {"points": 0, "match": 0}}
    for code in codes:
        g = df[df["code"] == code].sort_values("date").reset_index(drop=True)
        nav = g["nav"].to_numpy(float)
        close = g["close"].to_numpy(float)
        atr = atr_of(g)
        if len(nav) < 200:
            continue
        full_c = keypoint_labels_causal(nav, close, atr, ks)
        full_v = keypoint_labels(nav, close, atr, ks)
        for s in lb.KEYPOINT_SCALES:
            centers = full_c[s]["centers"]
            if len(centers) == 0:
                continue
            pick = rng.choice(len(centers), size=min(N_POINTS, len(centers)), replace=False)
            for j in pick:
                t = int(centers[j, 0])
                # 截断到 t（只用 t 及以前）重算
                cut = keypoint_labels_causal(nav[:t + 1], close[:t + 1], atr[:t + 1], ks)[s]
                y_full = full_c[s]["y"][t]
                y_cut = cut["y"][t]
                stats["causal"]["points"] += 1
                stats["causal"]["match"] += int(np.allclose(y_full, y_cut, atol=1e-6))
                # 对照：v2 同点截断（枢轴确认依赖未来端点）
                cutv = keypoint_labels(nav[:t + 1], close[:t + 1], atr[:t + 1], ks)[s]
                yv_full, yv_cut = full_v[s]["y"][t], cutv["y"][t]
                stats["v2"]["points"] += 1
                stats["v2"]["match"] += int(np.allclose(yv_full, yv_cut, atol=1e-6))

    out = {}
    for name, d in stats.items():
        out[name] = {"points": d["points"], "match": d["match"],
                     "match_rate": round(d["match"] / max(d["points"], 1), 4)}
    out["conclusion"] = ("因果版 y[t] 仅用 t 及以前数据即可完全复现；v2 同点截断后改变 = 前视证据"
                         if out["causal"]["match_rate"] > 0.99 else "因果版仍有不一致，需排查")
    p = cfg.META_DIR / "keypoint_causal_realtime_check.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"-> {p}")


if __name__ == "__main__":
    main()
