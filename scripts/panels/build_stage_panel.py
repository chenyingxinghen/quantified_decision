"""阶段 A：stage head 面板（date × code 的新增时序特征 + 阶段标签）。

产物：`data/samples/stage_panel_{year}.parquet` + `data/_meta/panel_stage.json`

只落**新增**时序特征（`core.features.timeseries.STAGE_TS_FEATURES`）；
01 §4.3 stage 行里已存在于 features 面板的列（slope20 / r2_20 / dist_high20 /
dist_high60 / up_ratio_20 / ts_pos_250 / ts_pos_120 / trend_age / age_since_local_low）
由 `core.data.panels.load_stage_panel` 读取时 join，不重复存储。

滚动窗口需要 warmup：每年拼上一年一起算，算完丢掉上一年（KDJ 的 EWM 记忆约 10 日，
一年 warmup 足够）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config import pipeline as cfg
from core.data.io import get_logger
from core.features.timeseries import stage_ts_features, STAGE_TS_FEATURES

LOG = get_logger("panel_stage", "panel_stage.log")

CLEAN_COLS = ["date", "code", "nav", "high", "low", "close", "is_suspended", "is_tradable"]
LABEL_COLS = ["date", "code", "stage_label", "energy_label", "event_observed",
              "is_censored", "can_enter"]


def build_year(year: int) -> pd.DataFrame:
    frames = []
    for y in (year - 1, year):
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p, columns=CLEAN_COLS))
    clean = pd.concat(frames, ignore_index=True)
    clean["date"] = clean["date"].astype(str)

    ts = stage_ts_features(clean)
    ts = ts[ts["date"].str.startswith(str(year))]

    lab = pd.read_parquet(cfg.LABELS_DIR / f"labels_{year}.parquet", columns=LABEL_COLS)
    lab["date"] = lab["date"].astype(str)
    tradable = clean[clean["date"].str.startswith(str(year))][["date", "code", "is_tradable"]]

    out = ts.merge(tradable, on=["date", "code"], how="left")
    out = out.merge(lab, on=["date", "code"], how="left")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="构造 stage head 面板")
    ap.add_argument("--years", nargs="*", type=int, help="只处理这些年份（smoke 用）")
    args = ap.parse_args()

    years = args.years or sorted(
        int(p.stem.split("_")[1]) for p in cfg.LABELS_DIR.glob("labels_*.parquet"))
    cfg.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    t0, stats = time.time(), []
    for y in years:
        t1 = time.time()
        df = build_year(y)
        p = cfg.SAMPLES_DIR / f"stage_panel_{y}.parquet"
        df.to_parquet(p, engine="pyarrow", compression="zstd", index=False)
        s = {"year": y, "rows": int(len(df)),
             "stage_notna": int(df["stage_label"].notna().sum()),
             "energy_notna": int(df["energy_label"].notna().sum()),
             "feature_coverage": {c: round(float(df[c].notna().mean()), 4)
                                  for c in STAGE_TS_FEATURES},
             "seconds": round(time.time() - t1, 1)}
        stats.append(s)
        LOG.info("%d rows=%d stage=%d sec=%.1f", y, s["rows"], s["stage_notna"], s["seconds"])

    if not args.years:
        cfg.META_DIR.mkdir(parents=True, exist_ok=True)
        (cfg.META_DIR / "panel_stage.json").write_text(json.dumps({
            "panel": "stage", "features_new": STAGE_TS_FEATURES, "per_year": stats,
            "rows_total": int(sum(s["rows"] for s in stats)),
            "note": "复用列不复制，读取时 join features_{year}.parquet",
            "seconds": round(time.time() - t0, 1),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("完成 %d 年，总耗时 %.1fs", len(years), time.time() - t0)


if __name__ == "__main__":
    main()
