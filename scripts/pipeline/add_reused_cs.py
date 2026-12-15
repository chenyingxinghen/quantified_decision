"""为 I/J/A′ 族"复用列"补 _cs 截面分位列（模型输入统一用 _cs）。

背景：12_build_features_a_prime.py 当年只为 A′ 族原始列生成了 _cs，
但 resid_vol20 / beta_ind_60 在 2026-12-03 定案归入 J 族，作为模型输入
必须有 _cs 列。本脚本按列增量补齐，不改任何已有列。

用法：
    python scripts/pipeline/add_reused_cs.py
    python scripts/pipeline/add_reused_cs.py --years 2024
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from core.data import io as common  # noqa: E402

LOG = common.get_logger("reused_cs", "add_reused_cs.log")
NEED = ["resid_vol20", "beta_ind_60", "beta_mkt_60",
        "mom5_resid_bi", "mom20_resid_bi", "mom60_resid_bi", "mom20_resid_mkt"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", type=int, default=None)
    args = ap.parse_args()
    t0 = time.time()
    files = sorted(cfg.FEATURES_DIR.glob("features_*.parquet"))
    if args.years:
        want = {str(y) for y in args.years}
        files = [f for f in files if f.stem.split("_")[1] in want]
    LOG.info("补齐复用列 _cs：%s，共 %d 年", NEED, len(files))
    for f in files:
        cols = pq.read_schema(f).names
        columns_to_refresh = [c for c in NEED if c in cols]   # 源列重算后 _cs 必须同步刷新
        miss_src = [c for c in NEED if c not in cols]
        if miss_src:
            LOG.error("  %s 缺源列 %s，跳过", f.stem, miss_src)
            continue
        if not columns_to_refresh:
            continue
        df = pd.read_parquet(f, columns=["date"] + columns_to_refresh)
        for c in columns_to_refresh:
            df[f"{c}_cs"] = df.groupby("date", sort=False)[c].rank(pct=True)
        # 增量写回：读全表 → 拼列 → 写回（键与行数不变）
        full = pd.read_parquet(f)
        add = df[[f"{c}_cs" for c in columns_to_refresh]]
        for c in add.columns:
            if c in full.columns:
                full = full.drop(columns=[c])
        merged = pd.concat([full.reset_index(drop=True), add.reset_index(drop=True)], axis=1)
        merged.to_parquet(f, engine="pyarrow", compression="zstd", index=False)
        LOG.info("  %s 补列 %s -> %d 列", f.stem, columns_to_refresh, len(merged.columns))
    LOG.info("完成，耗时 %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
