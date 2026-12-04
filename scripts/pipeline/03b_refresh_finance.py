"""只刷新 Clean 层的财务列（点时口径修复的一次性迁移工具）。

背景
----
财务关联从「按 pub_date 取最近一条」改为「pub_date ≤ t 中报告期 stat_date 最新」
之后，Clean 的 `fin_*` / `fin_pub_date*` / `fin_stat_date*` 需要整体重算。其余列
（nav、标志位、行业、限价）不受影响，因此不必重建整层——按年重写财务列即可，
避免重复跑 nav 累乘与多次 merge。

幂等：重复执行结果一致；旧财务列会被整组替换。

用法： python scripts/pipeline/03b_refresh_finance.py [--years 2024 ...]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402


def load_build_clean():
    spec = importlib.util.spec_from_file_location(
        "build_clean", ROOT / "scripts/pipeline/01_build_clean.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", default=None)
    args = ap.parse_args()

    m = load_build_clean()
    t0 = time.time()
    finance, _, _ = m.load_asof_sources()

    years = args.years or sorted(
        p.stem.split("_")[1] for p in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if not p.exists():
            continue
        ty = time.time()
        df = pd.read_parquet(p)
        drop = [c for c in df.columns if c.startswith("fin_")]
        base = df.drop(columns=drop)
        base["date_dt"] = pd.to_datetime(base["date"])
        idx = base.index
        base = base.sort_values("date_dt", kind="stable")
        parts = [m._finance_values(base, f, table,
                                   [f"fin_{c}" for c in cfg.FINANCE_TABLES[table]])
                 for table, f in finance.items()]
        base = pd.concat([base, pd.concat(parts, axis=1)], axis=1)
        base["fin_pub_date"] = m._max_date_cols(base, "fin_pub_date", list(finance))
        base["fin_stat_date"] = m._max_date_cols(base, "fin_stat_date", list(finance))
        base = base.drop(columns=["date_dt"]).reindex(idx)
        base.to_parquet(p, engine="pyarrow", compression="zstd", index=False)
        cov = float(base["fin_stat_date"].notna().mean())
        LOG = common.get_logger("refresh_finance", "refresh_finance.log")
        LOG.info("  %s: %d 行，财务覆盖 %.4f（%.1fs）", y, len(base), cov, time.time() - ty)

    mf = json.loads((cfg.META_DIR / "manifest_clean.json").read_text(encoding="utf-8"))
    mf["finance_asof"] = "latest_stat_date_within_pub_date"
    mf["finance_refreshed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (cfg.META_DIR / "manifest_clean.json").write_text(
        json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
    common.get_logger("refresh_finance", "refresh_finance.log").info(
        "完成：%d 年，%.1fs", len(years), time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
