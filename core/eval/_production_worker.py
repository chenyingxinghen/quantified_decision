"""Run a batch on the original engine. Executed by path with an isolated import context."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing, contextmanager, redirect_stdout
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch


@contextmanager
def readonly_sqlite():
    original = sqlite3.connect

    def connect(path, *args, **kwargs):
        uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
        conn = original(uri, *args, **{**kwargs, "uri": True})
        # Prevent writes to databases attached by unchanged production code as well.
        conn.execute("PRAGMA query_only=ON")
        return conn

    with patch.object(sqlite3, "connect", connect):
        yield


def run_account(request: dict) -> dict:
    import numpy as np
    import pandas as pd

    from config import DATABASE_PATH, TrainingConfig
    from config import strategy_config as sc
    from core.backtest import BacktestEngine
    from core.backtest.baostock_data_handler import BaostockDataHandler
    from core.backtest.benchmark import (
        build_buy_hold_equal_weight_benchmark, build_equal_weight_benchmark, compute_relative_metrics,
    )

    t0 = time.perf_counter()
    start, end = request["start"], request["end"]
    warm = (date.fromisoformat(start) - timedelta(days=365)).isoformat()
    root = Path(request["root"])
    db = Path(DATABASE_PATH).resolve(strict=True)
    positions = request["max_positions"]
    model = Path(request["model"]) if request["model"] else None
    strategy_files = []
    cache, confidence = None, None
    if model is not None:
        from core.backtest.strategies import MLFactorBacktestStrategy

        cache = Path(request["cache_dir"] or (root / TrainingConfig.CACHE_DIR)).resolve()
        if any(p.casefold() in {"oos", "factors_cache_oos"} for p in cache.parts):
            raise ValueError(f"不得加载 OOS 因子缓存：{cache}")
        if not next(cache.glob("*_factors.parquet"), None):
            raise FileNotFoundError(f"未找到原项目因子缓存：{cache}")
        confidence = (request["min_confidence"] if request["min_confidence"] is not None
                      else sc.ML_FACTOR_MIN_CONFIDENCE)
        strategy_files.append("core/backtest/strategies/ml_factor_strategy.py")
    if request["scores"]:
        from core.backtest.strategies.precomputed_score_strategy import PrecomputedScoreStrategy

        strategy_files.append("core/backtest/strategies/precomputed_score_strategy.py")

    benchmarks = {}
    with readonly_sqlite(), closing(BaostockDataHandler(str(db))) as handler:
        # One bounded read snapshot for prices and calendar, shared by all arms.
        handler.conn.execute("BEGIN")
        counts = handler.conn.execute(
            "SELECT code, COUNT(*) FROM daily_data WHERE date BETWEEN ? AND ? GROUP BY code ORDER BY code",
            (warm, end),
        ).fetchall()
        if model is not None and sc.ENABLE_FUNDAMENTAL_FILTER and sc.SELECTOR_MARKETS:
            # Production applies this universe pre-filter only when the fundamental gate is enabled.
            # Refuse mixing it with the old full-universe replay instead of silently shrinking its pool.
            raise ValueError("原项目启用了市场预裁剪；请用原入口复核该非标准历史口径")
        rows = sum(n for _, n in counts)
        if not 0 < rows <= request["max_quote_rows"]:
            raise ValueError(f"行情行数 {rows:,} 为空或超过预算 {request['max_quote_rows']:,}")
        codes = [code for code, _ in counts]
        # The old full-market parallel loader uses a 30-row threshold internally. Use
        # the equivalent native sequential loader to avoid repeatedly spawning workers.
        min_days = 30 if len(codes) > 100 else 60
        print(f"[quotes] {warm}..{end}: {rows:,} rows, {len(codes):,} codes", flush=True)
        handler.load_data(warm, end, codes, parallel=False, min_days=min_days)
        if not handler._data_cache:
            raise ValueError("预加载后无可用行情")
        dates = handler.get_trading_dates(start, end)
        if not dates:
            raise ValueError("账户窗口无交易日")
        quote_load_seconds = round(time.perf_counter() - t0, 3)
        if request["benchmark"]:
            benchmarks = {"全市场等权(日频再平衡)": build_equal_weight_benchmark(start, end, db_path=str(db)),
                          "全市场等权(买入持有)": build_buy_hold_equal_weight_benchmark(start, end, db_path=str(db))}
        results = {}

        def replay(name, strategy, metadata):
            t1 = time.perf_counter()
            print(f"[account] {name}: {len(dates)} sessions", flush=True)
            handler.prune_bar_cache(keep_dates=set())
            engine = BacktestEngine(strategy, handler, initial_capital=sc.INITIAL_CAPITAL,
                                    commission_rate=sc.COMMISSION_RATE, max_positions=positions,
                                    buy_cost_rate=request["buy_cost"], sell_cost_rate=request["sell_cost"])
            raw = engine.run(start, end, stock_codes=codes, verbose=False)
            curve = raw["equity_curve"]
            if [d for d, _ in curve] != dates or not np.isfinite([v for _, v in curve]).all():
                raise ValueError("原引擎资金曲线日期或数值异常")
            results[name] = {**metadata, **raw, "trades": [asdict(t) for t in raw["trades"]],
                             "benchmark": {key: compute_relative_metrics(curve, values)
                                           for key, values in benchmarks.items()},
                             "blocked_open_limit_up": engine._blocked_entries,
                             "blocked_exits": engine._blocked_exits,
                             "elapsed_seconds": round(time.perf_counter() - t1, 3)}

        for source in request["scores"]:
            frame = pd.read_parquet(source["table"], columns=["date", "code", "score"])
            score_dates = set(frame["date"].unique())
            if score_dates - set(dates):
                raise ValueError(f"{source['name']} 的分数包含非交易日")
            strategy = PrecomputedScoreStrategy(frame, max_positions=positions,
                                                risk_min_price=sc.ML_FACTOR_RISK_MIN_PRICE,
                                                risk_exclude_st=sc.ML_FACTOR_RISK_EXCLUDE_ST)
            replay(source["name"], strategy,
                   {**{k: v for k, v in source.items() if k not in {"name", "table"}},
                    "strategy": "precomputed_score", "sessions_without_scores": sorted(set(dates) - score_dates)})
            del frame, strategy
        if model is not None:
            strategy = MLFactorBacktestStrategy(model_path=str(model), min_confidence=confidence, use_cache=True,
                                                cache_dir=str(cache), max_positions=positions,
                                                risk_min_price=sc.ML_FACTOR_RISK_MIN_PRICE,
                                                risk_exclude_st=sc.ML_FACTOR_RISK_EXCLUDE_ST,
                                                preload_start=start, preload_end=end)
            replay(f"production:{model.name}", strategy,
                   {"source": {"kind": "production_model", "path": str(model), "cache_dir": str(cache)},
                    "strategy": "native_ml_factor", "min_confidence_pct": confidence})
        cached_codes = len(handler._data_cache)

    files = ["core/backtest/engine.py", "core/backtest/portfolio.py", "core/backtest/performance.py",
             "core/backtest/baostock_data_handler.py", "core/exit_rules.py", "core/factors/price_limits.py",
             "config/strategy_config.py", *strategy_files]
    if request["benchmark"]:
        files.append("core/backtest/benchmark.py")
    hashes = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files}
    return {"protocol": "production_account", "spec": {
        "start": start, "end": end, "warmup_from": warm, "trading_days": len(dates),
        "actual_start": dates[0], "actual_end": dates[-1], "database": str(db), "production_root": str(root),
        "quote_rows": rows, "quote_codes": len(codes), "cached_codes": cached_codes,
        "quote_load_seconds": quote_load_seconds, "min_quotes_per_code": min_days,
        "initial_capital": sc.INITIAL_CAPITAL, "max_positions": positions,
        "buy_cost": request["buy_cost"], "sell_cost": request["sell_cost"],
        "risk_min_price": sc.ML_FACTOR_RISK_MIN_PRICE, "risk_exclude_st": sc.ML_FACTOR_RISK_EXCLUDE_ST,
        "atr_stop": sc.ATR_STOP_MULTIPLIER, "atr_target": sc.ATR_TARGET_MULTIPLIER,
        "time_stop_days": sc.TIME_STOP_DAYS, "time_stop_min_loss_pct": sc.TIME_STOP_MIN_LOSS_PCT,
        "account_return_unit": "percent", "trade_pnl_pct_unit": "fraction", "engine_sha256": hashes,
    }, "models": results, "elapsed_seconds": round(time.perf_counter() - t0, 3)}


def main() -> None:
    import numpy as np

    def scalar(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"无法序列化原引擎字段：{type(value).__name__}")

    request = json.load(sys.stdin)
    sys.path.insert(0, request["root"])
    with redirect_stdout(sys.stderr):
        result = run_account(request)
    print(json.dumps(result, default=scalar))


if __name__ == "__main__":
    main()
