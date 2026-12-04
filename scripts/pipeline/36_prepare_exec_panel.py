"""构建执行面板：回测需要的日频可交易/可卖/可买/净值/MA20/块超额。

来源：clean 面板 + 交易块归属（与标签层同一套 block 基准），只读原始库。
输出：data/exec/exec_{year}.parquet，列 = code,date,nav,ma20,is_tradable,
      is_buyable,is_sellable,block_ret,block_src

用法： python scripts/pipeline/36_prepare_exec_panel.py
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("exec_panel", "exec_panel.log")
YEARS = [2022, 2023, 2024, 2025]
KEEP = ["code", "date", "nav", "ma20", "is_tradable", "is_buyable", "is_sellable",
        "block_ret", "block_src"]


def _load32():
    spec = importlib.util.spec_from_file_location(
        "a32", ROOT / "scripts/pipeline/32_build_labels_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    t0 = time.time()
    out_dir = cfg.DATA_DIR / "exec"
    out_dir.mkdir(parents=True, exist_ok=True)
    m32 = _load32()

    # 一次性读入需要的全部年份，避免逐年重复读盘
    parts = []
    for y in sorted({yy for yy in YEARS for yy in (yy - 1, yy, yy + 1)}):
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=m32.CLEAN_COLS))
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(["code", "date"], keep="last").sort_values(["code", "date"])
    df = df.reset_index(drop=True)
    LOG.info("载入 clean %d 行", len(df))

    df = m32._reindex_gaps(df)
    df = m32._attach_block(df)
    df["ma20"] = (df.groupby("code", sort=False)["nav"]
                    .transform(lambda s: s.rolling(m32.lb.MA_WIN, min_periods=m32.lb.MA_WIN).mean()))
    LOG.info("块基准与 MA20 就绪，%d 行", len(df))

    for y in YEARS:
        d = df[df["date"].astype(str).str[:4] == str(y)][KEEP].copy()
        d = d.sort_values(["code", "date"]).reset_index(drop=True)
        d.to_parquet(out_dir / f"exec_{y}.parquet", engine="pyarrow",
                     compression="zstd", index=False)
        LOG.info("%d: %d 行", y, len(d))
    LOG.info("完成，耗时 %.1fs", time.time() - t0)
    print(f"exec panel: {YEARS} -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
