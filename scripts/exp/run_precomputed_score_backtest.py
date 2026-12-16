"""用原项目 BacktestEngine 回测外部预计算分数（跨项目对齐）。

只替换信号源；撮合、成本、ATR 止损/止盈、时间止损、最大持仓均走原项目实现。
用法：
    python scripts/exp/run_precomputed_score_backtest.py \
        --scores G:/ai_proj/quantified_research/oos/eval/rank_causal_oos_scores.parquet \
        --seed 7 --start 2025-01-01 --end 2026-12-08 --max-positions 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config import DATABASE_PATH
from config import strategy_config as sc
from core.backtest import BacktestEngine, PerformanceAnalyzer
from core.backtest.baostock_data_handler import BaostockDataHandler
from core.backtest.strategies.precomputed_score_strategy import PrecomputedScoreStrategy
from core.data.baostock_main import BaostockDataManager


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="含 date/code/rank(Rank 分数)/seed 的 parquet")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-12-08")
    ap.add_argument("--max-positions", type=int, default=5)
    ap.add_argument("--tag", default="cross_engine")
    ap.add_argument("--buy-cost", type=float, default=sc.BUY_COST_RATE)
    ap.add_argument("--sell-cost", type=float, default=sc.SELL_COST_RATE)
    ap.add_argument("--out-root", default="backtest_result")
    a = ap.parse_args()

    raw = pd.read_parquet(a.scores)
    if "seed" in raw.columns:
        raw = raw[raw["seed"] == a.seed]
    raw = raw[(raw["date"].astype(str) >= a.start) & (raw["date"].astype(str) <= a.end)].copy()
    raw["date"] = raw["date"].astype(str)
    raw["code"] = raw["code"].astype(str)
    raw["score"] = raw["rank"].astype(float)   # 81 导出里的 rank 列是模型分数
    scores = raw[["date", "code", "score"]].drop_duplicates(["date", "code"], keep="last")
    if scores.empty:
        raise SystemExit("指定 seed/窗口没有分数")

    strategy = PrecomputedScoreStrategy(
        scores, max_positions=a.max_positions,
        risk_min_price=sc.ML_FACTOR_RISK_MIN_PRICE,
        risk_exclude_st=sc.ML_FACTOR_RISK_EXCLUDE_ST,
        name=f"rank_gbdt_causal_seed{a.seed}",
    )
    handler = BaostockDataHandler(DATABASE_PATH)
    engine = BacktestEngine(
        strategy=strategy, data_handler=handler, initial_capital=sc.INITIAL_CAPITAL,
        commission_rate=sc.COMMISSION_RATE, max_positions=a.max_positions,
        buy_cost_rate=a.buy_cost, sell_cost_rate=a.sell_cost,
    )

    codes = BaostockDataManager().get_stock_list_from_db(None)["code"].tolist()
    load_start = (datetime.strptime(a.start, "%Y-%m-%d") - timedelta(days=365)).strftime("%Y-%m-%d")
    handler.load_data(load_start, a.end, codes)
    results = engine.run(start_date=a.start, end_date=a.end,
                         stock_codes=codes, verbose=True)

    tag = f"conf0_{a.tag}_minp1_nost_mp{a.max_positions}_{a.start}_to_{a.end}"
    out = Path(a.out_root) / "rank_gbdt_causal" / f"seed{a.seed}" / tag
    out.mkdir(parents=True, exist_ok=True)
    PerformanceAnalyzer.save_trades_to_csv(results["trades"], str(out / "backtest_trades.csv"))
    (out / "backtest_metrics.json").write_text(
        json.dumps(results.get("metrics", {}), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    eq = results.get("equity_curve") or []
    if eq:
        pd.DataFrame(eq, columns=["date", "equity"]).to_csv(
            out / "backtest_equity_curve.csv", index=False)

    try:
        from core.backtest.benchmark import (
            build_equal_weight_benchmark, build_buy_hold_equal_weight_benchmark,
            compute_relative_metrics, print_relative_summary,
        )
        benches = {
            "全市场等权(日频再平衡)": build_equal_weight_benchmark(a.start, a.end),
            "全市场等权(买入持有)": build_buy_hold_equal_weight_benchmark(a.start, a.end),
        }
        rel_all = {}
        for bname, bench in benches.items():
            rel = compute_relative_metrics(eq, bench)
            print_relative_summary(rel, bname)
            rel_all[bname] = rel
            if len(bench) > 0:
                fn = "benchmark_daily_return_%s.csv" % ("rebal" if "再平衡" in bname else "bh")
                bench.to_frame().to_csv(out / fn)
        (out / "backtest_benchmark.json").write_text(
            json.dumps(rel_all, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    except Exception as e:
        print(f"[警告] 基准对照失败: {e}")

    PerformanceAnalyzer.plot_equity_curve(
        eq, title=f"Backtest Equity Curve ({strategy.name})",
        save_path=str(out / "backtest_equity.png"))
    PerformanceAnalyzer.plot_confidence_performance(
        results["trades"], title=f"Confidence vs. Return ({strategy.name})",
        save_path=str(out / "backtest_confidence_analysis.png"))
    handler.close()
    print(f"[write] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
