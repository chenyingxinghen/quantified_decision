from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg

from config import labels as lb

COLS = ["code", "date", "high", "low", "close", "preclose", "nav", "is_suspended"]


def load_stocks(train_end: str, stocks: int, seed: int) -> pd.DataFrame:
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


def prepare_stock(g: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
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
