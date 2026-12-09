"""阶段 A：补充因子面板（个股层，全部可由 baostock 源重建）。

产物：`data/features/factors_{year}.parquet`（date / code / 因子 + rank 用 `_cs` 列）
      `data/_meta/panel_factors.json`（覆盖率、与既有列的重合审计）

设计：
- 价格类由 `core.features.anomalies.stock_factor_wide` 在 date×code 宽表上向量化滚动；
- 基本面（资产/负债同比、盈利持续性）取 clean 层已 as-of 的财务列；
- 业绩预告由 baostock `performance_forecast` + 东财补充源（`data/supplement/`）as-of 合并；
- `_cs` 只在 rank 用的 STOCK_FACTORS 上生成，stage 用时序原值。

用法（开发期快照）：
    python scripts/panels/build_factor_panel.py --years 2009 2010 ... 2024
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.data.io import get_logger
from core.features.anomalies import (ALL_FACTORS, SRC_COLS, STAGE_FACTORS,
                                     STOCK_FACTORS, attach_fundamentals,
                                     stock_factor_wide)

LOG = get_logger("panel_factors", "panel_factors.log")
WARMUP_YEARS = 2


def _load(year: int) -> tuple[pd.DataFrame, int]:
    cols = SRC_COLS
    cur = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{year}.parquet", columns=cols)
    frames, n_warm = [cur], 0
    for k in range(1, WARMUP_YEARS + 1):
        p = cfg.CLEAN_DIR / f"daily_{year - k}.parquet"
        if p.exists():
            prev = pd.read_parquet(p, columns=cols)
            n_warm += len(prev)
            frames.append(prev)
    d = pd.concat(frames, ignore_index=True)
    return d.sort_values(["code", "date"], kind="stable").reset_index(drop=True), n_warm


def _wide_to_year_long(f: dict[str, pd.DataFrame], year: int) -> pd.DataFrame:
    dates = [d for d in next(iter(f.values())).index if str(d).startswith(str(year))]
    if not dates:
        return pd.DataFrame()
    frames = []
    for name, w in f.items():
        part = w.loc[dates]
        t = part.reset_index().melt(id_vars="date", var_name="code", value_name=name)
        frames.append(t.set_index(["date", "code"]))
    return pd.concat(frames, axis=1).reset_index()


def build_year(year: int) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    d, n_warm = _load(year)
    f = stock_factor_wide(d)
    long = _wide_to_year_long(f, year)
    if long.empty:
        return long, {}

    fin = d[["date", "code", "fin_YOYAsset", "fin_YOYLiability"]]
    fin = fin[fin["date"].astype(str).str.startswith(str(year))]
    fund = attach_fundamentals(fin)
    long = long.merge(fund, on=["date", "code"], how="left")

    long["date"] = long["date"].astype(str)
    for c in STOCK_FACTORS:
        long[f"{c}_cs"] = long.groupby("date", sort=False)[c].rank(pct=True)

    cov = {c: round(float(long[c].notna().mean()), 4) for c in ALL_FACTORS}
    stats = {"year": year, "rows": int(len(long)), "warmup_rows": n_warm,
             "coverage": cov, "seconds": round(time.time() - t0, 1)}
    LOG.info("%d rows=%d cov_min=%.3f sec=%.1f", year, len(long),
             min(cov.values()), stats["seconds"])
    return long, stats


def main() -> None:
    ap = argparse.ArgumentParser(description="补充因子面板（baostock 可重建）")
    ap.add_argument("--years", nargs="*", type=int)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    years = args.years or sorted(int(p.stem.split("_")[1])
                                 for p in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    out_dir = Path(args.out_dir) if args.out_dir else cfg.FEATURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = []
    for y in years:
        long, s = build_year(y)
        if long.empty:
            LOG.warning("%d 无数据，跳过", y)
            continue
        path = out_dir / f"factors_{y}.parquet"
        long.to_parquet(path, engine="pyarrow", compression="zstd", index=False)
        stats.append(s)

    if stats and not args.out_dir:
        meta = {"panel": "factors", "years": [s["year"] for s in stats],
                "rows_total": int(sum(s["rows"] for s in stats)),
                "stock_factors": STOCK_FACTORS, "stage_factors": STAGE_FACTORS,
                "cs_columns": [f"{c}_cs" for c in STOCK_FACTORS],
                "per_year": stats,
                "note": "价格类为 nav 比值形式；财务/预告 as-of；_cs 由逐日 rank(pct) 生成"}
        (cfg.META_DIR / "panel_factors.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        LOG.info("写出 %d 年，共 %d 行", len(stats), meta["rows_total"])


if __name__ == "__main__":
    main()
