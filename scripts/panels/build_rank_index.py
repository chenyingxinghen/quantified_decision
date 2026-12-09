"""阶段 A：rank head 样本索引（date × code 的标签 / flag / 前瞻收益）。

默认产物：`data/samples/rank_index_{year}.parquet` + `data/_meta/panel_rank.json`。
现役构建与 `--development` 的前瞻收益均按各自 Train/Val 边界截断。

**不复制 49 列 POOL**：它们已在 `data/features/features_{year}.parquet`（`_cs` 列），
由 `core.data.panels.load_rank_panel` 读取时 join，避免 ~1.5 GB 重复派生数据。

列：
  is_tradable            clean 层可交易标记（评估池 all_tradable 用）
  event_observed/can_enter/is_censored   事件 flag（训练过滤用）
  energy_label/eval_energy               训练 / 评估目标
  stage_label                            仅作记录，rank head 不用
  fwd5/fwd10                             T+1 买入固定持有收益，标签单调性硬约束用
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
from core.data.calendar import development_label_end
from core.data.io import get_logger
from core.features.forward import forward_returns, DEFAULT_HORIZONS

LOG = get_logger("panel_rank", "panel_rank.log")

LABEL_COLS = ["date", "code", "energy_label", "eval_energy", "event_observed",
              "is_censored", "can_enter", "stage_label"]
CLEAN_COLS = ["date", "code", "pctChg", "is_suspended", "is_buyable", "is_sellable", "is_tradable"]


def _read_clean(years: list[int], *, end: str | None = None) -> pd.DataFrame:
    frames = []
    filters = None if end is None else [("date", "<=", end)]
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p, columns=CLEAN_COLS, filters=filters))
    return pd.concat(frames, ignore_index=True)


def build_year(year: int, *, end: str | None = None) -> pd.DataFrame:
    lab = pd.read_parquet(cfg.LABELS_DIR / f"labels_{year}.parquet", columns=LABEL_COLS,
                          filters=None if end is None else [("date", "<=", end)])
    lab["date"] = lab["date"].astype(str)

    # fwd 需要 T+1..T+1+k，拼上下一年；is_tradable 只取当年
    years = [year] if end is not None and int(end[:4]) == year else [year, year + 1]
    clean = _read_clean(years, end=end)
    if end is not None:
        clean = clean[clean["date"] <= end]
    clean["pctChg"] = clean["pctChg"].mask(clean["is_suspended"].astype(bool), 0.0)
    fwd = forward_returns(clean, DEFAULT_HORIZONS)
    tradable = clean[clean["date"].astype(str).str.startswith(str(year))][
        ["date", "code", "is_tradable"]].copy()
    tradable["date"] = tradable["date"].astype(str)

    out = lab.merge(tradable, on=["date", "code"], how="left")
    out = out.merge(fwd, on=["date", "code"], how="left")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="构造 rank head 样本索引")
    ap.add_argument("--years", nargs="*", type=int, help="只处理这些年份（smoke 用）")
    ap.add_argument("--development", action="store_true", help="前瞻收益只读到各自 Train/Val 边界")
    args = ap.parse_args()
    bounded = args.development or cfg.DATA_DIR == cfg.ACTIVE_DATA_DIR

    years = args.years or sorted(
        int(p.stem.split("_")[1]) for p in cfg.LABELS_DIR.glob("labels_*.parquet"))
    if bounded and any(not 2009 <= y <= int(cfg.SPLIT["val_end"][:4]) for y in years):
        ap.error("开发期 rank 索引年份不得超出开发期")
    cfg.SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    t0, stats = time.time(), []
    for y in years:
        t1 = time.time()
        df = build_year(y, end=development_label_end(y) if bounded else None)
        p = cfg.SAMPLES_DIR / f"rank_index_{y}.parquet"
        df.to_parquet(p, engine="pyarrow", compression="zstd", index=False)
        s = {"year": y, "rows": int(len(df)),
             "event_rows": int((df["event_observed"] == 1).sum()),
             "energy_notna": int(df["energy_label"].notna().sum()),
             "censored": int(df["is_censored"].sum()),
             "fwd5_notna": int(df["fwd5"].notna().sum()),
             "tradable_share": round(float(df["is_tradable"].mean()), 4),
             "seconds": round(time.time() - t1, 1)}
        stats.append(s)
        LOG.info("%d rows=%d event=%d fwd5=%d sec=%.1f",
                 y, s["rows"], s["event_rows"], s["fwd5_notna"], s["seconds"])

    if not args.years:
        cfg.META_DIR.mkdir(parents=True, exist_ok=True)
        (cfg.META_DIR / "panel_rank.json").write_text(json.dumps({
            "panel": "rank_index", "per_year": stats,
            "rows_total": int(sum(s["rows"] for s in stats)),
            "event_rows_total": int(sum(s["event_rows"] for s in stats)),
            "note": "49 列 POOL 不复制，读取时 join features_{year}.parquet 的 _cs 列",
            "seconds": round(time.time() - t0, 1),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("完成 %d 年，总耗时 %.1fs", len(years), time.time() - t0)


if __name__ == "__main__":
    main()
