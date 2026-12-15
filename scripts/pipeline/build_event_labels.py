"""构建新标签体系 v2（01 §2.2/§2.3）。

与旧 28_build_labels.py 的区别：
- 不设固定持有期；R3 仅是观察上限右删失，不是到期强平；
- 新增趋势阶段阶段标注器（zigzag 2×ATR20，7 类）；
- 只在上升启动/延续阶段生成事件起点；
- 完成事件构造 energy_label；
- 右删失样本提供 survival 目标，不提供固定窗口收益梯度。

默认输出：data/labels/labels_YYYY.parquet + data/_meta/manifest_labels_v2.json。
现役构建与 `--development` 均按 Train/Val 边界截断标签输入。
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
from core.data.calendar import development_label_end  # noqa: E402
from core.data import io as common  # noqa: E402

LOG = common.get_logger("labels_v2", "labels_v2.log")

from core.labels.events_v2 import STAGE_CODE, build_year


def _worker(year: int, end: str | None) -> tuple[int, int, dict]:
    d = build_year(year, end=end)
    if not d.empty:
        d.to_parquet(cfg.LABELS_DIR / f"labels_{year}.parquet", engine="pyarrow",
                     compression="zstd", index=False)
    stats = {
        "rows": int(len(d)),
        "can_enter": int(d["can_enter"].sum()) if len(d) else 0,
        "event_observed": int(d["event_observed"].sum()) if len(d) else 0,
        "censored": int(((d["can_enter"] == 1) & (d["is_censored"] == 1)).sum()) if len(d) else 0,
        "stuck": int(d["is_stuck"].sum()) if len(d) else 0,
        "mean_hold": float(d.loc[d["event_observed"] == 1, "hold_days"].mean())
        if len(d) and int((d["event_observed"] == 1).sum()) else None,
    }
    return year, stats["rows"], stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--development", action="store_true", help="按训练/验证边界截断标签输入（现役默认）")
    args = ap.parse_args()
    bounded = args.development or cfg.DATA_DIR == cfg.ACTIVE_DATA_DIR

    t0 = time.time()
    years = args.years or [int(p.stem.split("_")[1]) for p in sorted(cfg.CLEAN_DIR.glob("daily_*.parquet"))]
    if bounded and any(not 2009 <= y <= int(cfg.SPLIT["val_end"][:4]) for y in years):
        ap.error("开发期标签年份必须在 2009 至验证期末之间")
    clean_fp = None
    if bounded:
        clean = json.loads((cfg.META_DIR / "manifest_clean.json").read_text(encoding="utf-8"))
        if clean.get("source_end") != cfg.SPLIT["val_end"]:
            ap.error("缺少已按开发期截断的 clean 清单")
        clean_fp = clean["fingerprint_sha256"]
    ends = {y: development_label_end(y) if bounded else None for y in years}
    cfg.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    stats: dict[int, dict] = {}
    if args.workers <= 1:
        for y in years:
            yr, n, st = _worker(y, ends[y])
            stats[yr] = st
            LOG.info("%d: %d 行 | 可入场 %d | 完成事件 %d | 卡死 %d | 均持有 %s",
                     yr, n, st["can_enter"], st["event_observed"], st["stuck"], st["mean_hold"])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_worker, y, ends[y]): y for y in years}
            for fut in as_completed(futs):
                yr, n, st = fut.result()
                stats[yr] = st
                LOG.info("%d: %d 行 | 可入场 %d | 完成事件 %d | 卡死 %d",
                         yr, n, st["can_enter"], st["event_observed"], st["stuck"])

    manifest_path = cfg.META_DIR / "manifest_labels_v2.json"
    prev_stats: dict[str, dict] = {}
    previous_ends = {}
    if manifest_path.exists() and args.years:
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if prev.get("version") == "v2" and prev.get("clean_fingerprint") == clean_fp:
                prev_stats = dict(prev.get("stats", {}))
                previous_ends = dict(prev.get("source_end_by_year", {}))
        except Exception:  # noqa: BLE001
            prev_stats = {}
    prev_stats.update({str(y): stats[y] for y in sorted(stats)})

    manifest = {
        "version": "v2",
        "clean_fingerprint": clean_fp,
        "source_end_by_year": previous_ends | {str(y): ends[y] for y in years},
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "definition": {
            "entry": "T+1 收盘，要求 T 日 stage ∈ {UP_START, UP_CONT} 且 trend_strength > 0 且 T+1 可买",
            "exit": "R1 / R2 / STAGE_EXIT 最早者；不可卖顺延；无固定持有期",
            "observation_cap": lb.OBS_MAX,
            "energy_label": "sign(resid) × |resid|/hold_days × path_eff, clip ±0.05；训练只完成事件",
            "eval_energy": "完成事件=energy_label；右删失=已观测区间下界；非事件=0；只用于评估",
            "residual": "market + block 双基准，窗口 T+2..exit，β 固定用 T 日",
            "survival": "完成事件 event_observed=1；右删失/stuck event_observed=0",
        },
        "stage_codes": STAGE_CODE,
        "years": sorted(int(y) for y in prev_stats),
        "stats": {y: prev_stats[y] for y in sorted(prev_stats, key=int)},
        "total_rows": int(sum(s["rows"] for s in prev_stats.values())),
        "stage1_scope": "趋势早中段事件标签；stage_label 为训练标签，不进特征",
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    LOG.info("完成：本轮 %d 年 / 清单 %d 年，总 %d 行，耗时 %.1fs",
             len(stats), len(manifest["years"]), manifest["total_rows"], time.time() - t0)
    print(json.dumps({"years_this_run": len(stats), "years_manifest": len(manifest["years"]),
                      "rows": manifest["total_rows"],
                      "seconds": round(time.time() - t0, 1)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
