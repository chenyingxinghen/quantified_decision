from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import labels as lb, pipeline as cfg

COLS = ["code", "date", "high", "low", "close", "preclose", "nav", "is_suspended"]

SOFT_COLS = [f"y{s}_{c}" for s in lb.KEYPOINT_SCALES for c in lb.KEYPOINT_CLASSES]
CODE_COLS = [f"c{s}" for s in lb.KEYPOINT_SCALES]


def load_calibration(calibration: Path) -> dict[str, float]:
    if not calibration.exists():
        raise SystemExit(f"缺少标定文件 {calibration}")
    obj = json.loads(calibration.read_text(encoding="utf-8"))
    ks = {s: float(obj["k"][s]) for s in lb.KEYPOINT_SCALES}
    if any(v <= 0 for v in ks.values()):
        raise SystemExit(f"k_k 未标定: {ks}")
    if not (ks["S"] < ks["M"] < ks["L"]):
        raise SystemExit(f"k_k 非单调递增: {ks}（尺度档位无效）")
    return ks


def read_keypoint_bars(start: str, end: str) -> pd.DataFrame:
    parts = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=COLS,
                                         filters=[("date", ">=", start), ("date", "<=", end)]))
    if not parts:
        raise SystemExit("clean 数据缺失")
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(["code", "date"], keep="last")
    return df.sort_values(["code", "date"]).reset_index(drop=True)


def _atr(g: pd.DataFrame) -> np.ndarray:
    h = g["high"].to_numpy(float)
    lo = g["low"].to_numpy(float)
    pre = g["preclose"].to_numpy(float)
    tr = np.maximum.reduce([h - lo, np.abs(h - pre), np.abs(lo - pre)])
    return (pd.Series(tr).rolling(lb.ATR_WIN, min_periods=int(lb.ATR_WIN * 0.8))
            .mean().to_numpy())


def stock_labels(g: pd.DataFrame, ks: dict[str, float], labeler) -> pd.DataFrame:
    n = len(g)
    y = np.zeros((n, len(SOFT_COLS)), dtype=np.float32)
    cls = np.zeros((n, len(CODE_COLS)), dtype=np.int8)
    res = labeler(g["nav"].to_numpy(float), g["close"].to_numpy(float),
                          _atr(g), k_by_scale=ks)
    for si, s in enumerate(lb.KEYPOINT_SCALES):
        yy = res[s]["y"]
        base = si * len(lb.KEYPOINT_CLASSES)
        y[:, base:base + 3] = yy
        cls[:, si] = yy.argmax(axis=1).astype(np.int8)
    out = pd.DataFrame(y, columns=SOFT_COLS)
    for si, s in enumerate(lb.KEYPOINT_SCALES):
        out[f"c{s}"] = cls[:, si]
    out.insert(0, "date", g["date"].to_numpy())
    out.insert(0, "code", g["code"].to_numpy())
    return out


def label_gate(stats: dict) -> dict:
    """§6.1-3/4 判定。

    正例率区间按实测结构定：S≈3.6%、M≈1.9%、L≈1.0%。核心不是绝对百分比，
    而是三件事——每类样本够、三尺度严格递减（粗尺度更稀疏）、N 软份额够高。
    """
    g = {}
    for s in lb.KEYPOINT_SCALES:
        st = stats[s]
        g[f"{s}_min_class"] = min(st["U"], st["D"])
        g[f"{s}_min_class_ok"] = min(st["U"], st["D"]) >= 5000
        g[f"{s}_rate_ok"] = all(0.005 <= st[k] <= 0.08 for k in ("U_rate", "D_rate"))
        g[f"{s}_N_ok"] = st["N_soft_share"] >= 0.70

    u = [stats[s]["U_rate"] for s in lb.KEYPOINT_SCALES]
    d = [stats[s]["D_rate"] for s in lb.KEYPOINT_SCALES]
    g["rate_monotone"] = all(a > b for a, b in zip(u[:-1], u[1:])) and \
        all(a > b for a, b in zip(d[:-1], d[1:]))
    g["all_ok"] = all(v for k, v in g.items() if k.endswith("_ok")) and g["rate_monotone"]
    return g
