"""因果可实时复现的评价尺（labels_causal）。

为什么要另建一份：`32_build_labels_v2.py` 的事件定义用了 `_zigzag_stages` 的
`prog=(nav−a)/(b−a)`，其中 `b` 是**未来枢轴端点** ⇒ `can_enter`(prog<0.7) 与
`EXIT_STAGES`(prog≥0.7) 在 t 时刻都不可计算（日志 47 §1）。事件实质是
「事后确认的上涨段前 30% 买入、同段 70% 卖出」= 机械捕获 `0.4×段幅`。

本脚本只用 t 及以前的信息定义同一件事：
  入场：已确认的上升状态（最近已确认枢轴低 + nav 已上行 ≥ θ）+ nav>MA20 + T+1 可买
  出场：三条**全部因果**的规则，谁先触发用谁
        R1  nav 跌破 MA20
        R2  raw 超额（pct − block_ret）连续 3 日 < 0
        TRAIL  nav 从**入场以来运行最高**回撤 ≥ θ（θ = clip(2·ATR20/close, 1%, 20%)，与 zigzag 同参）
        CAP   观察上限 OBS_MAX=60
  θ、运行最高、MA20、ATR20 全部只依赖 t 及以前 ⇒ 任意一天都能算出同样的入场/出场信号。

保留 `labels_{y}.parquet` 不动，输出 `labels_causal_{y}.parquet`，便于同池对照。

用法：
  python scripts/pipeline/build_causal_event_labels.py --years 2023 2024
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from core.data import io as common  # noqa: E402

LOG = common.get_logger("labels_causal", "labels_causal.log")

from core.labels.events_causal import build_year


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--out", default="labels_causal")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    t0 = time.time()
    out_dir = cfg.DATA_DIR / args.out
    years = args.years or [2023, 2024]
    end = cfg.SPLIT['val_end']
    if any(not 2009 <= y <= int(end[:4]) for y in years):
        ap.error('只支持开发期年份')
    if out_dir.resolve() != out_dir or not out_dir.is_relative_to(cfg.DATA_DIR):
        ap.error('输出不得离开开发数据根')
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for y in years:
        d = build_year(y, end=end, workers=args.workers)
        if d.empty:
            LOG.warning("%d 无数据", y)
            continue
        p = out_dir / f"labels_causal_{y}.parquet"
        d.to_parquet(p, engine="pyarrow", compression="zstd", index=False)
        ev = d[(d["event_observed"] == 1) & (d["is_censored"] == 0)]
        st = {"rows": int(len(d)), "can_enter": int(d["can_enter"].sum()),
              "event_observed": int(len(ev)),
              "censored": int(((d["can_enter"] == 1) & (d["is_censored"] == 1)).sum()),
              "stuck": int(d["is_stuck"].sum()),
              "mean_hold": float(ev["hold_days"].mean()) if len(ev) else None,
              "median_hold": float(ev["hold_days"].median()) if len(ev) else None,
              "mean_event_return": float(ev["event_return"].mean()) if len(ev) else None,
              "median_event_return": float(ev["event_return"].median()) if len(ev) else None,
              "exit_mix": {k: round(float(v), 4)
                           for k, v in ev["exit_reason"].value_counts(normalize=True).items()}}
        stats[y] = st
        LOG.info("%d: %d 行 | 可入场 %d | 完成事件 %d | 均持有 %s | 均值 %s",
                 y, st["rows"], st["can_enter"], st["event_observed"],
                 round(st["mean_hold"], 2) if st["mean_hold"] else None,
                 round(st["mean_event_return"], 4) if st["mean_event_return"] else None)
        print(y, json.dumps(st, ensure_ascii=False))
    meta = cfg.META_DIR / "manifest_labels_causal.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"years": years, "stats": stats,
                                "spec": "causal ruler: R1/R2/TRAIL/CAP, no future pivot",
                                "elapsed_s": round(time.time() - t0, 1)},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {meta}  ({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
