"""补充因子的两条硬约束自检（02 §2.1-6 尺度不变 / §2.1-7 无前视）。

运行：
    python tests/test_factors.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.features.anomalies import SRC_COLS, stock_factor_wide

COLS = ["date", "code"] + [c for c in SRC_COLS if c not in ("date", "code")]


def _slice(n_codes: int = 200) -> pd.DataFrame:
    d = pd.read_parquet(cfg.CLEAN_DIR / "daily_2024.parquet", columns=COLS)
    d["date"] = d["date"].astype(str)
    codes = sorted(d["code"].unique())[:n_codes]
    return d[d["code"].isin(codes)].sort_values(["code", "date"]).reset_index(drop=True)


def test_scale_invariance() -> None:
    d = _slice()
    base = stock_factor_wide(d)
    d2 = d.copy()
    d2["nav"] = d2["nav"].astype(float) * 3.0
    scaled = stock_factor_wide(d2)
    worst = {}
    for name, a in base.items():
        b = scaled[name]
        diff = (a - b).abs()
        rel = diff / a.abs().replace(0, np.nan)
        worst[name] = float(np.nanmax(rel.to_numpy())) if np.isfinite(rel.to_numpy()).any() else 0.0
    bad = {k: v for k, v in worst.items() if v > 1e-8}
    print(f"尺度不变: {len(base) - len(bad)}/{len(base)} 列通过（阈值 1e-8）")
    if bad:
        print("失败列:", {k: round(v, 12) for k, v in bad.items()})
    assert not bad, f"尺度不变失败: {bad}"


def test_no_lookahead() -> None:
    d = _slice()
    cut = "2024-06-28"
    full = stock_factor_wide(d)
    trunc = stock_factor_wide(d[d["date"] <= cut])
    at = cut
    diffs = {}
    for name, a in full.items():
        if at not in a.index:
            continue
        x, y = a.loc[at], trunc[name].loc[at]
        both = x.notna() & y.notna()
        if both.sum() == 0:
            continue
        diffs[name] = float((x[both] - y[both]).abs().max())
    bad = {k: v for k, v in diffs.items() if v > 1e-9}
    print(f"无前视: {len(diffs) - len(bad)}/{len(diffs)} 列在 {cut} 一致")
    if bad:
        print("失败列:", bad)
    assert not bad, f"无前视失败: {bad}"


def test_label_free() -> None:
    d = _slice()
    f = stock_factor_wide(d)
    leaked = [c for c in f if c in ("energy_label", "stage_label", "fwd5", "fwd10", "exit_date")]
    assert not leaked, f"标签列混入特征: {leaked}"
    print("标签隔离: 通过")


if __name__ == "__main__":
    test_scale_invariance()
    test_no_lookahead()
    test_label_free()
