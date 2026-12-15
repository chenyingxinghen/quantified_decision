"""在独立进程调用原 BacktestEngine：零残差接线、残差或无底分四路配对回放。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT.with_name("quantified_decision")
sys.path.insert(0, str(ORIGINAL))  # 仅在此进程导入原项目，避免与研究侧同名包混用。
sys.path.insert(1, str(Path(__file__).resolve().parent))  # 只导入不依赖研究侧 config/core 的同目录模块。
from config import DATABASE_PATH, strategy_config as sc
from core.backtest import BacktestEngine
from core.backtest.baostock_data_handler import BaostockDataHandler
from core.backtest.portfolio import Portfolio
from core.backtest.strategies.precomputed_score_strategy import PrecomputedScoreStrategy

OUT = ROOT / "data" / "experiments" / "return_path"
START, END = "2024-10-08", "2024-11-01"
SEEDS = (7, 27)
MAX_POSITIONS, BUY_COST, SELL_COST = 5, 0.005, 0.005
MAX_QUOTES, MAX_SECONDS = 1_400_000, 180
PAIR_MAX_QUOTES, PAIR_MAX_TOTAL_QUOTES, PAIR_MAX_SECONDS = 1_600_000, 3_200_000, 300
REPLAY_FILE, TRACE_FILE = "rank_residual_replay.json", "rank_residual_trace.json"
ENGINE_FILES = ("core/backtest/engine.py", "core/backtest/portfolio.py", "core/backtest/baostock_data_handler.py",
                "core/backtest/strategies/precomputed_score_strategy.py", "core/exit_rules.py",
                "core/factors/price_limits.py", "config/strategy_config.py")
EXPECTED_CONFIG = {
    "ATR_STOP_MULTIPLIER": 1, "ATR_TARGET_MULTIPLIER": 3, "TIME_STOP_DAYS": 7,
    "TIME_STOP_MIN_LOSS_PCT": 0.15, "ENABLE_STOP_LOSS_EXIT": True, "ENABLE_TAKE_PROFIT_EXIT": True,
    "ENABLE_SUPPORT_BREAK_EXIT": False, "ENABLE_TIME_STOP_EXIT": True,
    "ML_FACTOR_RISK_MIN_PRICE": 1.0, "ML_FACTOR_RISK_EXCLUDE_ST": True, "DELIST_EXIT_HAIRCUT": 0.5,
}


def open_readonly(path: Path):
    return sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)


class ReadOnlyHandler(BaostockDataHandler):
    def __init__(self, path: Path):
        super().__init__(":memory:")
        self.conn.close()
        self.db_path, self.conn = str(path), open_readonly(path)


class Trace:
    def __init__(self):
        self.days = []

    def begin(self, day):
        self.days.append({"date": day, "decision_state": None, "orders": [], "entry_checks": [],
                          "buy_attempts": [], "exit_requests": [], "exit_checks": [], "sell_attempts": []})

    @property
    def today(self):
        return self.days[-1]


class TracedStrategy(PrecomputedScoreStrategy):
    def __init__(self, scores, trace, max_positions):
        super().__init__(scores, max_positions=max_positions)
        self.trace = trace
        for rows in self._by_date.values():
            codes, values = rows[:, 0], rows[:, 1].astype(float)
            if not np.array_equal(np.lexsort((codes.astype(str), -values)), np.arange(len(rows))):
                raise AssertionError("原策略未按分数降序、代码升序排列")

    def generate_signals(self, current_date, market_data, portfolio_state, **kwargs):
        signals = super().generate_signals(current_date, market_data, portfolio_state, **kwargs)
        self.trace.today["decision_state"] = dict(portfolio_state,
                                                  available_slots=self.max_positions - portfolio_state["position_count"])
        self.trace.today["orders"] = [asdict(signal) for signal in signals]
        return signals


class TracedPortfolio(Portfolio):
    def __init__(self, trace, **kwargs):
        super().__init__(**kwargs)
        self.trace = trace

    def open_position(self, stock_code, date, price, capital_allocation=None, stop_loss=None,
                      take_profit=None, metadata=None):
        cash_before = self.cash
        pos = super().open_position(stock_code, date, price, capital_allocation, stop_loss,
                                    take_profit, metadata)
        self.trace.today["buy_attempts"].append({"code": stock_code, "execution_date": date,
                                                 "price": price, "capital_request": capital_allocation,
                                                 "cash_before": cash_before, "cash_after": self.cash,
                                                 "position": asdict(pos) if pos is not None else None})
        return pos

    def close_position(self, stock_code, date, price, reason=""):
        cash_before = self.cash
        trade = super().close_position(stock_code, date, price, reason)
        self.trace.today["sell_attempts"].append({"code": stock_code, "execution_date": date,
                                                  "price": price, "reason": reason,
                                                  "cash_before": cash_before, "cash_after": self.cash,
                                                  "trade": asdict(trade) if trade is not None else None})
        return trade

    def record_equity(self, date):
        super().record_equity(date)
        self.trace.today.update(equity=self.equity_curve[-1][1], cash=self.cash,
                                positions=[asdict(pos) for pos in self.positions.values()])


class TracedEngine(BacktestEngine):
    def __init__(self, strategy, handler, trace, delist, max_positions, *, deadline=None):
        self.trace, self.bounded_delist, self.deadline = trace, delist, deadline
        cfg = dict(initial_capital=sc.INITIAL_CAPITAL, commission_rate=sc.COMMISSION_RATE,
                   max_positions=max_positions, buy_cost_rate=BUY_COST, sell_cost_rate=SELL_COST)
        super().__init__(strategy, handler, **cfg)
        self.portfolio = TracedPortfolio(trace, **cfg)

    def _load_delist_map(self):
        return self.bounded_delist

    def _check_exit_signals(self, date, market_data, verbose):
        if self.deadline is not None:
            check_replay_time(self.deadline)
        self.trace.begin(date)
        return super()._check_exit_signals(date, market_data, verbose)

    def _check_exit_conditions(self, position, date, bar, market_data):
        decision = super()._check_exit_conditions(position, date, bar, market_data)
        triggered, price, reason = decision
        if triggered:
            self.trace.today["exit_requests"].append({"code": position.stock_code, "price": price,
                                                       "reason": reason})
        return decision

    def _can_exit_at_close(self, stock_code, date, bar):
        allowed = super()._can_exit_at_close(stock_code, date, bar)
        outcome = "eligible" if allowed else ("suspended" if self._is_suspended(bar) else "close_blocked")
        self.trace.today["exit_checks"].append({"code": stock_code, "outcome": outcome})
        return allowed

    def _check_delist_exit(self, stock_code, current_date):
        decision = super()._check_delist_exit(stock_code, current_date)
        if decision is not None:
            code, price, reason = decision
            self.trace.today["exit_requests"].append({"code": code, "price": price, "reason": reason})
        return decision

    def _get_next_entry_price(self, current_date, stock_code, signal_price):
        before = self._blocked_entries
        match = super()._get_next_entry_price(current_date, stock_code, signal_price)
        fill_date, price = match
        i = self._trading_date_index[current_date] + 1
        next_date = self._trading_dates[i] if i < len(self._trading_dates) else None
        if fill_date is not None and price is not None:
            outcome = "eligible"
        elif next_date is None:
            outcome = "no_next_session"
        elif self._blocked_entries > before:
            outcome = "open_limit_up"
        else:
            bar = self.data_handler.get_bar_data(stock_code, next_date)
            outcome = "missing_bar" if bar is None else ("suspended" if self._is_suspended(bar) else "engine_rejected")
        self.trace.today["entry_checks"].append({"code": stock_code, "next_session": next_date,
                                                  "outcome": outcome, "price": price})
        return match


def commissioned_scores(raw: pd.DataFrame, *, slope: float | None) -> tuple[pd.DataFrame, float]:
    # slope=None 是原底分直连；其余真正执行残差层，不直接构造替代分数。
    ordered = raw.sort_values(["date", "code"], kind="stable", ignore_index=True)
    base = ordered["rank"].to_numpy(dtype=np.float64, copy=True)
    if ordered.empty or ordered.duplicated(["date", "code"]).any() or not np.isfinite(base).all():
        raise ValueError("候选为空、键重复或底分无效")
    if slope is None:
        score, max_abs_delta = base, 0.0
    else:
        head = torch.nn.Linear(1, 1, dtype=torch.float64)
        with torch.inference_mode():
            head.weight.zero_()
            head.bias.zero_()
            if slope != 0:
                head.weight.fill_(slope)
            v = torch.from_numpy(base).reshape(-1, 1)
            delta = head(v).reshape(-1)
            max_abs_delta = float(delta.abs().max())
            score = (v.reshape(-1) + delta).numpy()
    return ordered[["date", "code"]].assign(score=score), max_abs_delta


def trace_digest(days: list[dict]) -> str:
    return hashlib.sha256(json.dumps(days, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def replay(scores, handler, codes, delist, start, end, max_positions, *, deadline=None):
    trace = Trace()
    handler.prune_bar_cache(keep_dates=set())
    strategy = TracedStrategy(scores, trace, max_positions)
    engine = TracedEngine(strategy, handler, trace, delist, max_positions, deadline=deadline)
    expected_days = scores["date"].drop_duplicates().tolist()
    result = engine.run(start_date=start, end_date=end, stock_codes=codes, verbose=False)
    days = trace.days
    if [d["date"] for d in days] != expected_days:
        raise ValueError("回放交易日与底分日期不一致")
    if [(d["date"], d["equity"]) for d in days] != result["equity_curve"]:
        raise AssertionError("记录器与原引擎净值轴不一致")
    buys = [b for d in days for b in d["buy_attempts"]]
    sells = [s for d in days for s in d["sell_attempts"]]
    rejects = Counter(c["outcome"] for d in days for c in d["entry_checks"] if c["outcome"] != "eligible")
    exit_blocked = sum(c["outcome"] != "eligible" for d in days for c in d["exit_checks"])
    buy_n = sum(b["position"] is not None for b in buys)
    sell_n = sum(s["trade"] is not None for s in sells)
    if (buy_n - sell_n != result["portfolio_state"]["position_count"]
            or sell_n != len(result["trades"]) or exit_blocked != engine._blocked_exits
            or rejects["open_limit_up"] != engine._blocked_entries):
        raise AssertionError("跟踪的开平仓或拒单数量与引擎状态不一致")
    nav = np.array([d["equity"] for d in days], dtype=np.float64)
    if not np.isfinite(nav).all() or np.any(nav <= 0) or nav[-1] != result["portfolio_state"]["total_value"]:
        raise AssertionError("原引擎净值或期末账户不一致")
    total_return = float(nav[-1] / sc.INITIAL_CAPITAL - 1.0)
    max_dd = float((nav / np.maximum.accumulate(nav) - 1.0).min())
    metrics = result["metrics"]
    # 无闭合单时原引擎返回空指标；仍以真实记录的净值定义总收益和回撤。
    if sell_n and not np.allclose([total_return, max_dd],
                                   [metrics["total_return_pct"] / 100, metrics["max_drawdown"] / 100],
                                   rtol=0, atol=1e-12):
        raise AssertionError("计算的总收益或回撤未与原引擎指标对齐")
    stats = {"days": len(days), "order_days": sum(bool(d["orders"]) for d in days),
             "orders": sum(len(d["orders"]) for d in days), "buy_checks": sum(len(d["entry_checks"]) for d in days),
             "checks_rejected": dict(rejects), "buy_fills": buy_n,
             "portfolio_buy_rejected": len(buys) - buy_n, "exit_checks_blocked": exit_blocked,
             "exit_requests": sum(len(d["exit_requests"]) for d in days), "sell_fills": sell_n,
             "positions_at_end": result["portfolio_state"]["position_count"], "final_nav": days[-1]["equity"],
             "total_return": total_return, "max_drawdown": max_dd,
             "closed_avg_hold_days": float(metrics["avg_holding_days"]) if sell_n else None,
             "exit_reasons": {k: int(v) for k, v in metrics["exit_reasons"].items()},
             "trace_sha256": trace_digest(days)}
    return days, stats


def audit_seed(raw, handler, codes, delist, start, end, *, max_positions=MAX_POSITIONS):
    pure, _ = commissioned_scores(raw, slope=None)
    zero, delta = commissioned_scores(raw, slope=0.0)
    control, _ = commissioned_scores(raw, slope=-2.0)
    if delta != 0 or not pure.equals(zero):
        raise AssertionError("零头与底分直连的候选、分数不完全一致")
    traces, stats = {}, {}
    for name, table in (("base", pure), ("zero", zero), ("control", control)):
        traces[name], stats[name] = replay(table, handler, codes, delist, start, end, max_positions)
    for left, right in zip(traces["base"], traces["zero"], strict=True):
        for k in left:
            if left[k] != right[k]:
                raise AssertionError(f"零残差首次轨迹差异：{left['date']} / {k}")
    baseline = stats["base"]
    if not baseline["buy_fills"] or not baseline["sell_fills"]:
        raise AssertionError("纯底分回放无实际开仓或平仓；不能用空轨迹验收")
    first = next(i for i, d in enumerate(traces["base"]) if d["orders"])
    b, c = traces["base"][first], traces["control"][first]
    b_orders, c_orders = ([o["stock_code"] for o in d["orders"]] for d in (b, c))
    if b["decision_state"] != c["decision_state"] or not c_orders or set(b_orders) == set(c_orders):
        raise AssertionError("反序残差未在相同账户状态的首次发单换股")
    return {"candidates": len(pure), "score_max_abs_diff": 0.0, "nav_max_abs_diff": 0.0,
            "exact_trace_match": True, "base": baseline, "zero_trace_sha256": stats["zero"]["trace_sha256"],
            "control_first_decision": {"date": b["date"], "base_orders": b_orders, "control_orders": c_orders,
                                       "same_account_state": True}}, traces


def check_replay_time(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError("同引擎回放超出登记墙钟预算")


def original_source():
    config = {name: getattr(sc, name) for name in EXPECTED_CONFIG}
    if ((sc.INITIAL_CAPITAL, sc.BUY_COST_RATE, sc.SELL_COST_RATE) != (1.0, BUY_COST, SELL_COST)
            or config != EXPECTED_CONFIG):
        raise ValueError("原引擎配置与预登记值漂移")
    db = Path(DATABASE_PATH).resolve(strict=True)
    if db != ORIGINAL / "database" / "stock_daily.db":
        raise ValueError("原项目数据库路径与登记来源不符")
    hashes = {p: hashlib.sha256((ORIGINAL / p).read_bytes()).hexdigest() for p in ENGINE_FILES}
    return db, {"max_positions": MAX_POSITIONS, "initial_capital": sc.INITIAL_CAPITAL,
                "buy_cost": BUY_COST, "sell_cost": SELL_COST, "database": str(db),
                "engine_config": config, "engine_sha256": hashes}


@contextmanager
def load_original_window(db, start, end, *, max_quotes, deadline):
    t0 = time.perf_counter()
    if not start <= end <= "2024-12-31":
        raise ValueError("原引擎只读取开发期行情")
    check_replay_time(deadline)
    warm = (date.fromisoformat(start) - timedelta(days=365)).isoformat()
    handler = ReadOnlyHandler(db)
    try:
        # 同窗口各臂读取同一 SQLite 快照；原行情加载器只执行一次。
        handler.conn.execute("BEGIN")
        counts = handler.conn.execute("SELECT code, count(*) FROM daily_data WHERE date BETWEEN ? AND ? "
                                      "GROUP BY code ORDER BY code", (warm, end)).fetchall()
        rows = sum(n for _, n in counts)
        if not 0 < rows <= max_quotes:
            raise ValueError(f"回放行情为空或超出预算：{rows:,} 行")
        codes = [code for code, _ in counts]
        with closing(open_readonly(db.with_name("stock_meta.db"))) as meta:
            delist = dict(meta.execute("SELECT code, outDate FROM stock_basic WHERE outDate > '' AND outDate <= ?",
                                       (end,)).fetchall())
        check_replay_time(deadline)
        # 原并行工人 >=30 行门槛；沿用同口径的一次性串读，多臂共用。
        handler.load_data(warm, end, codes, parallel=False, min_days=30)
        if not handler._data_cache:
            raise ValueError("原行情缓存为空")
        check_replay_time(deadline)
        yield handler, codes, delist, {"warmup_from": warm, "quote_rows": rows, "quote_codes": len(codes),
                                      "cached_codes": len(handler._data_cache),
                                      "load_seconds": round(time.perf_counter() - t0, 3)}
    finally:
        handler.close()


def run() -> tuple[dict, dict]:
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    sp, mp = OUT / "oof_scores.parquet", OUT / "oof_manifest.json"
    if any(p.resolve() != p for p in (OUT, sp, mp)):
        raise ValueError("仅允许使用本项目实验目录内的已登记折外底分")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    with sp.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if (manifest["protocol"] != "return_path_development_oof" or manifest["pilot"]
            or manifest["rounds"] != 300 or manifest["seeds"] != list(SEEDS)
            or manifest["score_sha256"] != sha):
        raise ValueError("折外底分与登记清单不符")
    frame = pd.read_parquet(sp, columns=["date", "code", "seed", "rank"],
                            filters=[("date", ">=", START), ("date", "<=", END)])
    halves = [frame.loc[frame["seed"].eq(s)].sort_values(["date", "code"], ignore_index=True) for s in SEEDS]
    if not halves[0][["date", "code"]].equals(halves[1][["date", "code"]]):
        raise ValueError("双 seed 的候选键集不一致")
    db, source = original_source()
    report = {"protocol": "return_path_zero_residual", "score_sha256": sha, "start": START, "end": END,
              **source, "seeds": {}}
    traces = {}
    deadline = t0 + MAX_SECONDS
    with load_original_window(db, START, END, max_quotes=MAX_QUOTES, deadline=deadline) as (handler, codes, delist, meta):
        report.update(meta)
        for seed, raw in zip(SEEDS, halves, strict=True):
            check_replay_time(deadline)
            stats, tr = audit_seed(raw, handler, codes, delist, START, END)
            report["seeds"][str(seed)], traces[str(seed)] = stats, tr
    check_replay_time(deadline)
    report.update(elapsed_seconds=round(time.perf_counter() - t0, 3), verdict="PASS")
    return report, traces


def compare_replays(base, residual, initial_capital):
    from return_path_metrics import block_interval

    dates = [d["date"] for d in base]
    if not dates or dates != sorted(set(dates)) or dates != [d["date"] for d in residual] or initial_capital <= 0:
        raise ValueError("账户配对需相同的完整交易日轴和正的起始资金")
    a, b = (np.array([initial_capital, *(d["equity"] for d in days)], dtype=np.float64)
            for days in (base, residual))
    delta = (np.diff(b) - np.diff(a)) / initial_capital
    final_diff = float((b[-1] - a[-1]) / initial_capital)
    if not np.isclose(delta.sum(), final_diff, rtol=0, atol=1e-12):
        raise AssertionError("配对日净值增量之和不等于终值差")
    counts = Counter(dict(order_sequence_changed_days=0, order_membership_changed_days=0,
                          both_order_days=0, both_order_days_membership_changed=0,
                          base_only_orders=0, residual_only_orders=0, buy_fill_changed_days=0,
                          base_only_buy_fills=0, residual_only_buy_fills=0))
    first = None
    for left, right in zip(base, residual, strict=True):
        lo, ro = ([o["stock_code"] for o in d["orders"]] for d in (left, right))
        common = bool(lo and ro)
        membership_changed = set(lo) != set(ro)
        counts.update(order_sequence_changed_days=int(lo != ro), order_membership_changed_days=int(membership_changed),
                      both_order_days=int(common), both_order_days_membership_changed=int(common and membership_changed),
                      base_only_orders=len(set(lo) - set(ro)), residual_only_orders=len(set(ro) - set(lo)))
        if lo != ro and first is None:
            ls, rs = left["decision_state"], right["decision_state"]
            first = {"date": left["date"], "base_orders": lo, "residual_orders": ro,
                     "same_recorded_decision_state": ls is not None and ls == rs}
        lb, rb = ({(x["execution_date"], x["code"]) for x in d["buy_attempts"] if x["position"] is not None}
                  for d in (left, right))
        counts.update(buy_fill_changed_days=int(lb != rb), base_only_buy_fills=len(lb - rb),
                      residual_only_buy_fills=len(rb - lb))
    return {**counts, "first_order_sequence_difference": first, "total_return_delta": final_diff,
            "mean_daily_nav_increment_delta": float(delta.mean()),
            "daily_nav_increment_delta_ci95": block_interval([delta])}, delta


def run_rank_residual() -> tuple[dict, dict]:
    # 这个脚本只导入原项目的 config/core；残差模块的训练依赖在 run 内延迟导入。
    import pyarrow.parquet as pq
    import return_path_residual as rr
    from return_path_metrics import BLOCK_DAYS, BOOT_REPS, BOOT_SEED, block_interval

    t0 = time.perf_counter()
    deadline = t0 + PAIR_MAX_SECONDS
    torch.set_num_threads(rr.THREADS)
    if rr.SEEDS != SEEDS:
        raise ValueError("训练与回放的种子协议不一致")
    rr.verify_oof()
    fit_path, score_path = rr.checked_path(rr.FIT_FILE), rr.checked_path(rr.SCORE_FILE)
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    score_sha = rr.sha256(score_path)
    expected_rows = len(SEEDS) * sum(w.rows for w in rr.DEV_WINDOWS)
    if (fit["protocol"] != rr.PROTOCOL or fit["oof_score_sha256"] != rr.OOF_SHA
            or fit["score_sha256"] != score_sha or fit["seeds"] != list(SEEDS)
            or fit["parameters"] != rr.PARAM_COUNT or fit["epochs"] != rr.EPOCHS or fit["delta_limit"] != 1.0
            or fit["widths"] != list(rr.WIDTHS) or fit["train"]["label_through"] != rr.TRAIN_WINDOWS[-1].end
            or fit["score_rows"] != expected_rows or pq.ParquetFile(score_path).metadata.num_rows != expected_rows):
        raise ValueError("残差分数或训练清单与预登记样本和固定结构不符")
    zero = json.loads(rr.checked_path("zero_residual_audit.json").read_text(encoding="utf-8"))
    db, source = original_source()
    if (zero["protocol"] != "return_path_zero_residual" or zero["verdict"] != "PASS"
            or zero["score_sha256"] != rr.OOF_SHA or zero["engine_sha256"] != source["engine_sha256"]
            or any(zero[k] != source[k] for k in ("initial_capital", "max_positions", "buy_cost", "sell_cost"))
            or any(not zero["seeds"][str(seed)]["exact_trace_match"] for seed in SEEDS)):
        raise ValueError("原引擎或底分不再与零残差验收一致")

    results, traces = {}, {}
    paired = {str(seed): [] for seed in SEEDS}
    total_quote_rows = 0
    for w in rr.DEV_WINDOWS:
        check_replay_time(deadline)
        meta = fit["windows"][w.name]
        if ((meta["start"], meta["end"], meta["days"], meta["rows_per_seed"]) != (w.start, w.end, w.days, w.rows)
                or any(not (meta["seeds"][str(seed)]["zero_exact"] and meta["seeds"][str(seed)]["first_day_prefix_exact"])
                       for seed in SEEDS)):
            raise ValueError(f"训练输出的日期、覆盖或零头验收不符：{w.name}")
        keys, raw = rr.read_score_pair(rr.checked_path(rr.OOF_SCORE), "rank", w)
        learned_keys, learned = rr.read_score_pair(score_path, "score", w)
        if not keys.equals(learned_keys) or any(np.abs(learned[s] - raw[s]).max() > 1.0 + 1e-12 for s in SEEDS):
            raise ValueError(f"回放候选不一致或残差越界：{w.name}")
        window_traces, by_seed = {}, {}
        print(f"[load {w.name}] {w.start}..{w.end}", file=sys.stderr, flush=True)
        with load_original_window(db, w.start, w.end, max_quotes=min(PAIR_MAX_QUOTES, PAIR_MAX_TOTAL_QUOTES - total_quote_rows),
                                  deadline=deadline) as (handler, codes, delist, inputs):
            total_quote_rows += inputs["quote_rows"]
            for seed in SEEDS:
                days, stats = {}, {}
                for arm, values in (("base", raw[seed]), ("residual", learned[seed])):
                    check_replay_time(deadline)
                    days[arm], stats[arm] = replay(keys.assign(score=values), handler, codes, delist,
                                                   w.start, w.end, MAX_POSITIONS, deadline=deadline)
                comparison, delta = compare_replays(days["base"], days["residual"], sc.INITIAL_CAPITAL)
                if not np.isclose(comparison["total_return_delta"], stats["residual"]["total_return"] - stats["base"]["total_return"],
                                  rtol=0, atol=1e-12):
                    raise AssertionError("配对终值与两臂原引擎收益不一致")
                sk = str(seed)
                paired[sk].append(delta)
                window_traces[sk] = {**days, "daily_nav_increment_delta": delta.tolist()}
                by_seed[sk] = {**stats, "comparison": comparison}
                print(f"[replay {w.name} seed={seed}] checked {w.days} dates, both arms", file=sys.stderr, flush=True)
        del handler  # 下一段加载前释放这一段的行情缓存。
        traces[w.name] = window_traces
        results[w.name] = {"start": w.start, "end": w.end, "days": w.days, "candidates_per_seed": w.rows,
                           "inputs": inputs, "seeds": by_seed}
    check_replay_time(deadline)
    return {"protocol": "return_path_rank_residual_paired_replay", **source,
            "oof_score_sha256": rr.OOF_SHA, "rank_residual_score_sha256": score_sha,
            "rank_residual_fit_sha256": rr.sha256(fit_path), "full_window_scores": True,
            "bootstrap": {"block_days": BLOCK_DAYS, "reps": BOOT_REPS, "rng_seed": BOOT_SEED},
            "windows": results, "quote_rows_over_windows": total_quote_rows,
            "combined_daily_by_seed": {s: {"days": sum(len(p) for p in parts),
                                           "mean_daily_nav_increment_delta": float(np.concatenate(parts).mean()),
                                           "daily_nav_increment_delta_ci95": block_interval(parts)}
                                      for s, parts in paired.items()},
            "elapsed_seconds": round(time.perf_counter() - t0, 3)}, traces


def read_joint_window(path, w, seeds, *, include_path=False):
    from return_path_labels import return_columns

    columns = ["date", "code", "seed", "rank_score", "joint_score"]
    path_columns = return_columns() if include_path else []
    frame = pd.read_parquet(path, columns=columns + path_columns,
                            filters=[("date", ">=", w.start), ("date", "<=", w.end)])
    if len(frame) != len(seeds) * w.rows or set(frame["seed"]) != set(seeds):
        raise ValueError(f"{w.name} 的联合模型种子或分数行数不符")
    keys, pred = None, {}
    for seed in seeds:
        a = frame.loc[frame["seed"].eq(seed)].sort_values(columns[:2], ignore_index=True)
        key = a[columns[:2]]
        v = a[columns[-2:]].to_numpy(dtype=np.float64)
        if (len(key) != w.rows or key.duplicated().any() or key["date"].nunique() != w.days
                or not key["date"].between(w.start, w.end).all()
                or not key["code"].str.fullmatch(r"[0-9]{6}").fillna(False).all()
                or (keys is not None and not key.equals(keys)) or not np.isfinite(v).all()):
            raise ValueError(f"{w.name}/{seed} 的无底分两臂候选、日期或数值不符")
        keys = key
        pred[seed] = {"rank": v[:, 0], "joint": v[:, 1]}
        if include_path:
            curves = a[path_columns].to_numpy(dtype=np.float64)
            if not np.isfinite(curves).all():
                raise ValueError(f"{w.name}/{seed} 含非有限路径预测")
            endpoint = curves[:, -1]
            fraction = np.arange(1., 7.) / 7.
            excess = (curves[:, :-1] - endpoint[:, None] * fraction).mean(axis=1)
            pred[seed].update(endpoint=endpoint, shape=endpoint + 0.5 * excess)
    return keys, pred


def run_joint() -> tuple[dict, dict]:
    import pyarrow.parquet as pq
    import return_path_joint_protocol as jp
    import return_path_residual as rr
    from return_path_metrics import BLOCK_DAYS, BOOT_REPS, BOOT_SEED, block_interval

    t0 = time.perf_counter()
    deadline = t0 + PAIR_MAX_SECONDS
    torch.set_num_threads(jp.THREADS)
    fit_path, score_path, model_path = map(jp.checked_output, (jp.FIT_FILE, jp.SCORE_FILE, jp.MODEL_FILE))
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    score_sha = jp.sha256(score_path)
    expected = len(jp.SEEDS) * sum(w.rows for w in jp.DEV)
    if (fit["protocol"] != jp.PROTOCOL or fit["gbdt_model_input"] is not False
            or fit["feature_sha256"] != jp.FEATURE_SHA or fit["parameters"] != jp.PARAMETERS
            or fit["seeds"] != list(jp.SEEDS) or jp.SEEDS != rr.SEEDS or fit["epochs"] != jp.EPOCHS
            or fit["train"]["window"] != asdict(jp.TRAIN) or fit["score_rows"] != expected
            or fit["score_sha256"] != score_sha or fit["model_sha256"] != jp.sha256(model_path)
            or pq.ParquetFile(score_path).metadata.num_rows != expected):
        raise ValueError("独立模型的训练、权重或分数校验不通过")
    # This is a third, independent account only. Neither neural arm ever reads the GBDT predictions.
    rr.verify_oof()
    previous = json.loads(rr.checked_path(REPLAY_FILE).read_text(encoding="utf-8"))
    db, source = original_source()
    if (previous["protocol"] != "return_path_rank_residual_paired_replay" or previous["oof_score_sha256"] != rr.OOF_SHA
            or any(previous[k] != source[k] for k in ("engine_sha256", "initial_capital", "buy_cost", "sell_cost", "max_positions"))):
        raise ValueError("原引擎 或冻结 GBDT 参照不再与历史验收口径一致")

    pairs = {"joint_minus_rank": ("rank", "joint"), "joint_minus_gbdt": ("gbdt", "joint"),
             "rank_minus_gbdt": ("gbdt", "rank")}
    pool = {str(seed): {name: [] for name in pairs} for seed in jp.SEEDS}
    windows, traces, total_rows = {}, {}, 0
    for w in jp.DEV:
        check_replay_time(deadline)
        m = fit["windows"][w.name]
        if m["window"] != asdict(w) or m["prefix_inputs_and_scores_exact"] is not True:
            raise ValueError("无底分模型的窗口或首日截断验收不通过")
        keys, learned = read_joint_window(score_path, w, jp.SEEDS)
        reference_keys, frozen = rr.read_score_pair(rr.checked_path(rr.OOF_SCORE), "rank", w)
        if not keys.equals(reference_keys):
            raise ValueError("冻结 GBDT 参照与神经模型不是同一候选池")
        seeds, by_seed = {}, {}
        print(f"[load joint {w.name}] {w.start}..{w.end}", file=sys.stderr, flush=True)
        with load_original_window(db, w.start, w.end, max_quotes=min(PAIR_MAX_QUOTES, PAIR_MAX_TOTAL_QUOTES - total_rows),
                                  deadline=deadline) as (handler, codes, delist, inputs):
            total_rows += inputs["quote_rows"]
            for seed in jp.SEEDS:
                sk = str(seed)
                days, stats = {}, {}
                for arm, val in {**learned[seed], "gbdt": frozen[seed]}.items():
                    days[arm], stats[arm] = replay(keys.assign(score=val), handler, codes, delist,
                                                   w.start, w.end, MAX_POSITIONS, deadline=deadline)
                if stats["gbdt"]["trace_sha256"] != previous["windows"][w.name]["seeds"][sk]["base"]["trace_sha256"]:
                    raise AssertionError("冻结 GBDT 未精确复现原账户参照轨迹")
                comparisons, daily = {}, {}
                for name, (left, right) in pairs.items():
                    stats_pair, delta = compare_replays(days[left], days[right], sc.INITIAL_CAPITAL)
                    if not np.isclose(stats_pair["total_return_delta"], stats[right]["total_return"] - stats[left]["total_return"],
                                      rtol=0, atol=1e-12):
                        raise AssertionError("配对终值与两臂实际总收益差不一致")
                    pool[sk][name].append(delta)
                    comparisons[name] = {"left_arm": left, "right_arm": right, **stats_pair}
                    daily[name] = delta.tolist()
                by_seed[sk] = {"arms": days, "daily_deltas": daily}
                seeds[sk] = {"arms": stats, "comparisons": comparisons, "gbdt_reference_trace_exact": True}
                print(f"[replay joint {w.name}/{seed}] {w.days} days, three arms", file=sys.stderr, flush=True)
        del handler
        windows[w.name] = {"start": w.start, "end": w.end, "days": w.days, "rows_per_seed": w.rows,
                           "inputs": inputs, "seeds": seeds}
        traces[w.name] = by_seed
    check_replay_time(deadline)
    combined = {s: {p: {"days": sum(len(a) for a in v), "mean_daily_nav_increment_delta": float(np.concatenate(v).mean()),
                         "daily_nav_increment_delta_ci95": block_interval(v)} for p, v in r.items()} for s, r in pool.items()}
    return {"protocol": "return_path_joint_paired_replay", **source, "fit_sha256": jp.sha256(fit_path),
            "score_sha256": score_sha, "gbdt_reference_sha256": rr.OOF_SHA, "full_window_scores": True,
            "primary_comparison": "joint_minus_rank", "quote_rows_over_windows": total_rows,
            "bootstrap": {"block_days": BLOCK_DAYS, "reps": BOOT_REPS, "rng_seed": BOOT_SEED},
            "windows": windows, "combined_daily_by_seed": combined,
            "elapsed_seconds": round(time.perf_counter() - t0, 3)}, traces


def run_joint_full() -> tuple[dict, dict]:
    """§8：同一行情快照上跑两对独立账户，不引入其他模型或评价标签。"""
    import pyarrow.parquet as pq
    import return_path_joint_protocol as jp
    from return_path_metrics import BLOCK_DAYS, BOOT_REPS, BOOT_SEED

    t0 = time.perf_counter()
    deadline = t0 + PAIR_MAX_SECONDS
    torch.set_num_threads(jp.THREADS)
    fit_path, scores, models = map(jp.checked_output, ("joint_full_fit.json", "joint_full_scores.parquet",
                                                      "joint_full_models.pt"))
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    score_sha, model_sha = jp.sha256(scores), jp.sha256(models)
    expected = len(jp.SEEDS) * sum(w.rows for w in jp.DEV)
    if (fit["protocol"] != "return_path_joint_full_supervision" or fit["gbdt_model_input"] is not False
            or fit["seeds"] != list(jp.SEEDS) or fit["parameters"] != jp.PARAMETERS or fit["epochs"] != jp.EPOCHS
            or fit["path_unit"] != jp.PATH_UNIT or fit["path_weight"] != jp.PATH_WEIGHT
            or fit["feature_sha256"] != jp.FEATURE_SHA
            or (fit["train"]["start"], fit["train"]["end"], fit["train"]["label_ceiling"])
            != ("2009-06-25", "2022-12-30", "2022-12-31")
            or fit["dev_prefix_exact"] is not True or fit["dev_keys_match_section6"] is not True
            or fit["scores_sha256"] != score_sha or fit["models_sha256"] != model_sha
            or fit["score_rows"] != expected or pq.ParquetFile(scores).metadata.num_rows != expected):
        raise ValueError("全量训练清单、权重或分数不符合 §8")
    ref_path = jp.checked_output(jp.REPLAY_FILE)
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_scores = jp.checked_output(jp.SCORE_FILE)
    ref_score_sha = jp.sha256(ref_scores)
    db, source = original_source()
    contract_keys = ("engine_sha256", "engine_config", "initial_capital", "buy_cost", "sell_cost", "max_positions")
    if (ref["protocol"] != "return_path_joint_paired_replay" or ref["score_sha256"] != ref_score_sha
            or any(ref[k] != source[k] for k in contract_keys)):
        raise ValueError("开发参照分数或原引擎条件与 §6 不一致")

    pairs = {"joint_minus_rank": ("rank", "joint"), "shape_minus_endpoint": ("endpoint", "shape")}
    windows, traces, total_rows = {}, {}, 0
    for w in jp.DEV:
        check_replay_time(deadline)
        keys, values = read_joint_window(scores, w, jp.SEEDS, include_path=True)
        reference = pd.read_parquet(ref_scores, columns=[*jp.KEY, "seed"],
                                    filters=[("date", ">=", w.start), ("date", "<=", w.end)])
        if (len(reference) != len(jp.SEEDS) * w.rows or any(not keys.equals(
                reference.loc[reference["seed"].eq(s), jp.KEY].sort_values(jp.KEY, ignore_index=True)) for s in jp.SEEDS)):
            raise ValueError(f"{w.name} 的全量训练候选不同于九个月版本")
        by_seed, window_traces = {}, {}
        print(f"[load joint-full {w.name}] {w.start}..{w.end}", file=sys.stderr, flush=True)
        with load_original_window(db, w.start, w.end, max_quotes=min(PAIR_MAX_QUOTES, PAIR_MAX_TOTAL_QUOTES - total_rows),
                                  deadline=deadline) as (handler, codes, delist, inputs):
            total_rows += inputs["quote_rows"]
            if any(inputs[k] != ref["windows"][w.name]["inputs"][k]
                   for k in ("warmup_from", "quote_rows", "quote_codes", "cached_codes")):
                raise ValueError(f"{w.name} 的暖机或行情覆盖与 §6 不一致")
            for seed in jp.SEEDS:
                days, stats, comparisons, daily = {}, {}, {}, {}
                for arm, val in values[seed].items():
                    check_replay_time(deadline)
                    days[arm], stats[arm] = replay(keys.assign(score=val), handler, codes, delist,
                                                   w.start, w.end, MAX_POSITIONS, deadline=deadline)
                for label, (left, right) in pairs.items():
                    comparison, delta = compare_replays(days[left], days[right], source["initial_capital"])
                    if not np.isclose(comparison["total_return_delta"], stats[right]["total_return"] - stats[left]["total_return"],
                                      rtol=0, atol=1e-12):
                        raise AssertionError("配对终值与两臂实际总收益差不一致")
                    comparisons[label] = {"left_arm": left, "right_arm": right, **comparison}
                    daily[label] = delta.tolist()
                by_seed[str(seed)] = {"arms": stats, "comparisons": comparisons}
                window_traces[str(seed)] = {"arms": days, "daily_deltas": daily}
                print(f"[replay joint-full {w.name}/{seed}] {w.days} dates, four accounts", file=sys.stderr, flush=True)
        del handler
        windows[w.name] = {"start": w.start, "end": w.end, "days": w.days, "rows_per_seed": w.rows,
                           "inputs": inputs, "seeds": by_seed}
        traces[w.name] = window_traces
    check_replay_time(deadline)
    return {"protocol": "return_path_joint_full_paired_replay", **source, "fit_sha256": jp.sha256(fit_path),
            "score_sha256": score_sha, "model_sha256": model_sha, "section6_replay_sha256": jp.sha256(ref_path),
            "section6_score_sha256": ref_score_sha, "full_window_scores": True, "primary_comparisons": list(pairs),
            "readout": {"horizon": 7, "shape_weight": 0.5, "shape_term": "mean(r_h-(h/7)*r_7), h=1..6"},
            "bootstrap": {"block_days": BLOCK_DAYS, "reps": BOOT_REPS, "rng_seed": BOOT_SEED},
            "windows": windows, "quote_rows_over_windows": total_rows,
            "elapsed_seconds": round(time.perf_counter() - t0, 3)}, traces


def stored_days(trace, report, w_name, seed, arm):
    entry = trace[w_name][str(seed)]
    days = entry["arms"][arm] if "arms" in entry else entry[arm]
    expected = report["windows"][w_name]["seeds"][str(seed)]["arms"][arm]["trace_sha256"]
    if trace_digest(days) != expected:
        raise ValueError(f"复用的 {w_name}/{seed}/{arm} 轨迹与已审计摘要不一致")
    return days


def read_steps_window(path, w, seeds, cells):
    columns = ["date", "code", "seed", "cell", "rank_score", "joint_score"]
    frame = pd.read_parquet(path, columns=columns, filters=[("date", ">=", w.start), ("date", "<=", w.end)])
    if len(frame) != len(seeds) * len(cells) * w.rows or set(frame["seed"]) != set(seeds) or set(frame["cell"]) != set(cells):
        raise ValueError(f"{w.name} 的细胞、种子或行数不符")
    keys, pred = None, {}
    for seed in seeds:
        pred[seed] = {}
        for cell in cells:
            a = frame.loc[frame["seed"].eq(seed) & frame["cell"].eq(cell)].sort_values(columns[:2], ignore_index=True)
            key = a[columns[:2]]
            v = a[["rank_score", "joint_score"]].to_numpy(dtype=np.float64)
            if (len(key) != w.rows or key.duplicated().any() or key["date"].nunique() != w.days
                    or not key["date"].between(w.start, w.end).all()
                    or not key["code"].str.fullmatch(r"[0-9]{6}").fillna(False).all()
                    or (keys is not None and not key.equals(keys)) or not np.isfinite(v).all()):
                raise ValueError(f"{w.name}/{cell}/{seed} 的候选、日期或数值不符")
            keys = key
            pred[seed][cell] = {"rank": v[:, 0], "joint": v[:, 1]}
    return keys, pred


def run_joint_steps() -> tuple[dict, dict]:
    """§9：固定更新次数下拆分年份、统计来源与步数，不引入其他模型或评价标签。"""
    import pyarrow.parquet as pq
    import return_path_joint_protocol as jp
    from return_path_metrics import BLOCK_DAYS, BOOT_REPS, BOOT_SEED, block_interval

    t0 = time.perf_counter()
    deadline = t0 + 600
    torch.set_num_threads(jp.THREADS)
    fit_path, scores = (jp.checked_output(n) for n in ("joint_steps_fit.json", "joint_steps_scores.parquet"))
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    score_sha = jp.sha256(scores)
    cells = ["A2", "B", "C", "D"]
    expected = len(jp.SEEDS) * len(cells) * sum(w.rows for w in jp.DEV)
    if (fit["protocol"] != "return_path_joint_steps_factorial" or fit["updates"] != 910
            or fit["gbdt_model_input"] is not False or fit["cell_a2_exact_section6"] is not True
            or fit["seeds"] != list(jp.SEEDS) or fit["parameters"] != jp.PARAMETERS
            or fit["score_sha256"] != score_sha or fit["score_rows"] != expected
            or set(fit["cells"]) != set(cells) or pq.ParquetFile(scores).metadata.num_rows != expected):
        raise ValueError("机制拆分的清单、等价门禁或分数不符合 §9")
    sec6 = json.loads(jp.checked_output(jp.REPLAY_FILE).read_text(encoding="utf-8"))
    sec6_trace = json.loads(jp.checked_output(jp.TRACE_FILE).read_text(encoding="utf-8"))
    sec8 = json.loads(jp.checked_output("joint_full_replay.json").read_text(encoding="utf-8"))
    sec8_trace = json.loads(jp.checked_output("joint_full_trace.json").read_text(encoding="utf-8"))
    db, source = original_source()
    contract = ("engine_sha256", "engine_config", "initial_capital", "buy_cost", "sell_cost", "max_positions")
    for report in (sec6, sec8):
        if any(report[k] != source[k] for k in contract):
            raise ValueError("参照轨迹的原引擎条件与本次不一致")
    if sec6["score_sha256"] != fit["section6"]["score_sha256"] or sec8["score_sha256"] != fit["section8"]["score_sha256"]:
        raise ValueError("机制拆分引用的 §6/§8 分数与现有产物不符")

    within = {str(s): {} for s in jp.SEEDS}
    mechanism = {str(s): {} for s in jp.SEEDS}
    windows, traces, total_rows = {}, {}, 0
    for w in jp.DEV:
        check_replay_time(deadline)
        keys, values = read_steps_window(scores, w, jp.SEEDS, cells)
        stored_keys = pd.read_parquet(jp.checked_output(jp.SCORE_FILE), columns=jp.KEY,
                                      filters=[("date", ">=", w.start), ("date", "<=", w.end)])
        if len(stored_keys) != len(jp.SEEDS) * w.rows or not keys.equals(
                stored_keys.drop_duplicates().sort_values(jp.KEY, ignore_index=True)):
            raise ValueError(f"{w.name} 的细胞候选不同于 §6")
        by_seed, window_traces = {}, {}
        print(f"[load joint-steps {w.name}] {w.start}..{w.end}", file=sys.stderr, flush=True)
        with load_original_window(db, w.start, w.end, max_quotes=min(PAIR_MAX_QUOTES, PAIR_MAX_TOTAL_QUOTES - total_rows),
                                  deadline=deadline) as (handler, codes, delist, inputs):
            total_rows += inputs["quote_rows"]
            if any(inputs[k] != sec6["windows"][w.name]["inputs"][k]
                   for k in ("warmup_from", "quote_rows", "quote_codes", "cached_codes")):
                raise ValueError(f"{w.name} 的暖机或行情覆盖与 §6 不一致")
            for seed in jp.SEEDS:
                sk = str(seed)
                days = {cell: {} for cell in cells}
                stats = {cell: {} for cell in cells}
                for cell in ("B", "C", "D"):
                    for arm in jp.ARMS:
                        check_replay_time(deadline)
                        days[cell][arm], stats[cell][arm] = replay(
                            keys.assign(score=values[seed][cell][arm]), handler, codes, delist,
                            w.start, w.end, MAX_POSITIONS, deadline=deadline)
                for arm in jp.ARMS:
                    days["A2"][arm] = stored_days(sec6_trace, sec6, w.name, seed, arm)
                    stats["A2"][arm] = sec6["windows"][w.name]["seeds"][sk]["arms"][arm]
                by_seed[sk] = {"arms": {f"{c}/{a}": stats[c][a] for c in cells for a in jp.ARMS}}
                window_traces[sk] = {"arms": days, "stats": by_seed[sk]["arms"]}
                print(f"[replay joint-steps {w.name}/{seed}] {w.days} dates, {len(cells)}x2 accounts",
                      file=sys.stderr, flush=True)
        del handler
        for seed in jp.SEEDS:
            sk = str(seed)
            days, stats = window_traces[sk]["arms"], window_traces[sk]["stats"]
            for cell in cells:
                comparison, delta = compare_replays(days[cell]["rank"], days[cell]["joint"], source["initial_capital"])
                if not np.isclose(comparison["total_return_delta"],
                                  stats[f"{cell}/joint"]["total_return"] - stats[f"{cell}/rank"]["total_return"],
                                  rtol=0, atol=1e-12):
                    raise AssertionError(f"{cell} 配对终值与两臂总收益差不一致")
                within[sk].setdefault(cell, []).append(delta)
                by_seed[sk].setdefault("within_cell", {})[cell] = {"pair": "joint_minus_rank", **comparison}
            by_seed[sk]["arms"].update({f"E/{a}": sec8["windows"][w.name]["seeds"][sk]["arms"][a] for a in jp.ARMS})
            arms = {"A_joint": days["A2"]["joint"], "B_joint": days["B"]["joint"], "C_joint": days["C"]["joint"],
                    "D_joint": days["D"]["joint"],
                    "E_joint": stored_days(sec8_trace, sec8, w.name, seed, "joint")}
            for label, (left, right) in {"B_minus_A": ("A_joint", "B_joint"),
                                         "C_minus_A": ("A_joint", "C_joint"),
                                         "D_minus_B": ("B_joint", "D_joint"),
                                         "E_minus_D": ("D_joint", "E_joint")}.items():
                comparison, delta = compare_replays(arms[left], arms[right], source["initial_capital"])
                mechanism[sk].setdefault(label, []).append(delta)
                by_seed[sk].setdefault("mechanism", {})[label] = {"left_arm": left, "right_arm": right, **comparison}
        windows[w.name] = {"start": w.start, "end": w.end, "days": w.days, "rows_per_cell_seed": w.rows,
                           "inputs": inputs, "seeds": by_seed}
        traces[w.name] = window_traces
    check_replay_time(deadline)
    combine = lambda pool: {s: {k: {"days": sum(len(x) for x in v), "mean_daily_nav_increment_delta": float(np.concatenate(v).mean()),
                                     "daily_nav_increment_delta_ci95": block_interval(v)} for k, v in r.items()}
                            for s, r in pool.items()}
    return {"protocol": "return_path_joint_steps_paired_replay", **source, "fit_sha256": jp.sha256(fit_path),
            "score_sha256": score_sha, "section6_replay_sha256": jp.sha256(jp.checked_output(jp.REPLAY_FILE)),
            "section8_replay_sha256": jp.sha256(jp.checked_output("joint_full_replay.json")),
            "updates": 910, "cells": cells, "full_window_scores": True,
            "reused_accounts": {"A2": "§6 joint_trace.json", "E": "§8 joint_full_trace.json"},
            "replayed_accounts": {c: len(jp.SEEDS) * len(jp.ARMS) * len(jp.DEV) for c in ("B", "C", "D")},
            "bootstrap": {"block_days": BLOCK_DAYS, "reps": BOOT_REPS, "rng_seed": BOOT_SEED},
            "windows": windows, "quote_rows_over_windows": total_rows,
            "combined_within_cell": combine(within), "combined_mechanism": combine(mechanism),
            "elapsed_seconds": round(time.perf_counter() - t0, 3)}, traces


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--rank-residual", action="store_true", help="运行预登记的单路残差账户对照")
    mode.add_argument("--joint", action="store_true", help="运行无 GBDT 的同容量单路/四路账户对照")
    mode.add_argument("--joint-full", action="store_true", help="按 §8 回放全量模型的四路/单路与形状/终点")
    mode.add_argument("--joint-steps", action="store_true", help="按 §9 回放固定更新次数的四个细胞")
    ap.add_argument("--save-result", action="store_true", help="保存审计摘要和逐日轨迹，拒绝覆盖")
    args = ap.parse_args(argv)
    if args.joint_steps:
        import return_path_joint_protocol as jp
        summary, details = map(jp.checked_output, ("joint_steps_replay.json", "joint_steps_trace.json"))
        replay_fn = run_joint_steps
    elif args.joint_full:
        import return_path_joint_protocol as jp
        summary, details = map(jp.checked_output, ("joint_full_replay.json", "joint_full_trace.json"))
        replay_fn = run_joint_full
    elif args.joint:
        import return_path_joint_protocol as jp
        summary, details = jp.checked_output(jp.REPLAY_FILE), jp.checked_output(jp.TRACE_FILE)
        replay_fn = run_joint
    elif args.rank_residual:
        summary, details, replay_fn = OUT / REPLAY_FILE, OUT / TRACE_FILE, run_rank_residual
    else:
        summary, details, replay_fn = OUT / "zero_residual_audit.json", OUT / "zero_residual_trace.json", run
    if any(p.resolve() != p for p in (summary, details)):
        raise ValueError("仅允许使用本项目的实验输出目录")
    if args.save_result and any(p.exists() or p.is_symlink() for p in (summary, details)):
        raise FileExistsError("回放结果已存在；复跑请不带 --save-result")
    report, traces = replay_fn()
    if args.save_result:
        for path, data in ((details, traces), (summary, report)):
            with path.open("x", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
