"""导出生产模型在 OOS 窗口的逐日 Top10 打分（只用于跨项目同尺对比）。

复用 MLFactorBacktestStrategy 的完整打分链路（横截面 rank、归一化、NAM 门控、
PIT 风险过滤），但不走撮合/止损；每日以空持仓请求 5 个信号，并通过已有的
MLFS_DEBUG_RANK 诊断钩子落盘排序后的 Top10 原始分。

输出为 date/rank/code/prob 的 parquet，供 quantified_research 的因果尺评估消费。
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config import DATABASE_PATH
from core.backtest.baostock_data_handler import BaostockDataHandler
from core.backtest.strategies import MLFactorBacktestStrategy
from core.data.baostock_main import BaostockDataManager


def parse_debug(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or "\tn_pred=" not in line:
            continue
        date = line.split("\t", 1)[0]
        marker = "top=" if "\ttop=" in line else "top10="
        top = ast.literal_eval(line.split(marker, 1)[1])
        for rank, (code, prob) in enumerate(top, 1):
            rows.append({"date": date, "rank": rank, "code": code, "prob": float(prob)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/mark/T147_yscale2_s42")
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-12-08")
    ap.add_argument("--cache-dir", default="database/system_data/factors_cache_oos")
    ap.add_argument("--out", default="diagnose_output/t147_oos_top10.parquet")
    ap.add_argument("--topn", type=int, default=10)
    a = ap.parse_args()

    root = Path(__file__).resolve().parents[2]
    debug = root / "diagnose_output" / f"_t147_oos_rank_debug_top{a.topn}.txt"
    out = root / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    debug.parent.mkdir(parents=True, exist_ok=True)

    # 断点续跑：诊断钩子逐日追加，进程被中断也能恢复已算日期，不重复打分。
    resume = None
    if debug.exists() and debug.stat().st_size > 0:
        saved = parse_debug(debug)
        saved.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
        resume = str(saved["date"].max())
        print(f"[resume] 已恢复 {len(saved)} 行，续跑日期 > {resume}", flush=True)
    os.environ["MLFS_DEBUG_RANK"] = str(debug)
    os.environ["MLFS_DEBUG_TOPN"] = str(a.topn)

    codes = BaostockDataManager().get_stock_list_from_db(None)["code"].tolist()
    handler = BaostockDataHandler(DATABASE_PATH)
    strategy = MLFactorBacktestStrategy(
        model_path=a.model, use_cache=True, cache_dir=str(root / a.cache_dir),
        preload_start=a.start, preload_end=a.end, max_positions=5,
        name="OOS评分导出",
    )
    strategy.initialize(stock_codes=codes)
    load_start = (datetime.strptime(a.start, "%Y-%m-%d") - timedelta(days=365)).strftime("%Y-%m-%d")
    handler.load_data(load_start, a.end, codes)

    dates = [d for d in handler.get_trading_dates(a.start, a.end)
             if resume is None or d > resume]
    for i, date in enumerate(dates, 1):
        snap = handler.get_market_snapshot(date)
        strategy.generate_signals(date, snap, {"positions": {}, "available_slots": 5})
        if i % 50 == 0:
            checkpoint = parse_debug(debug)
            checkpoint.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
            print(f"[score] {i}/{len(dates)} {date} checkpoint={len(checkpoint)}", flush=True)
    strategy.cleanup()

    d = parse_debug(debug)
    d.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
    debug.unlink(missing_ok=True)
    print(f"[write] {out} rows={len(d)} days={d['date'].nunique()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
