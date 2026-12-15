"""截面倾斜尺：连续权重、逐日可加、成本分腿。

与事件尺（`ruler`）和账户回放（`account`）互补。这里不做撮合、不设仓位槽位，
只把「当日分数」换成「当日截面权重」，得到一条可加的日收益序列：路径无关，
方差随权重分散而下降，用于模型选型与 alpha 宽度剖面。

本模块不读 OOS、不重训模型、不写现役权重；输出是开发期估计量，不是可成交净值。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic, effective_width

BAR_COLUMNS = ("date", "code", "open", "close", "nav", "is_suspended", "is_tradable")
LADDER = 5
BREADTH = (5, 20, 50, 100)
BLOCK_DAYS = 10
BOOT_REPS = 2_000
BOOT_SEED = 42
BUY_COST = 0.0008
SELL_COST = 0.0013
HOLDINGS_PER_YEAR = 250


def load_bars(start: str, quote_end: str) -> pd.DataFrame:
    """只读 [start, quote_end] 的日线；quote_end 可晚于信号末日，只供成熟报价。"""
    years = range(int(start[:4]), int(quote_end[:4]) + 1)
    parts = []
    for year in years:
        path = cfg.CLEAN_DIR / f"daily_{year}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"缺少日线：{path}")
        d = pd.read_parquet(path, columns=list(BAR_COLUMNS))
        d = d.loc[d["date"].between(start, quote_end)]
        if not d.empty:
            parts.append(d)
    if not parts:
        raise ValueError("窗口内无日线")
    d = pd.concat(parts, ignore_index=True)
    d["date"] = d["date"].astype(str)
    d["code"] = d["code"].astype(str)
    return d.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)


def next_open_returns(bars: pd.DataFrame, calendar, *, start: str, end: str,
                      quote_end: str | None = None) -> pd.DataFrame:
    """T 日候选的 T+1 开盘到 T+2 开盘收益，与 `return_path_labels.r_1` 同口径。

    按市场日历查 T+1/T+2，不用单股行偏移；停牌或缺价不冒充有效开盘。
    `end` 是信号末日，`quote_end` 是报价上限（可更晚，用于让末日成熟）。
    """
    quote_end = end if quote_end is None else quote_end
    if not start <= end <= quote_end:
        raise ValueError("要求 start <= end <= quote_end")
    days = pd.Index(calendar)
    if days.empty or days.hasnans or not days.is_unique or not days.is_monotonic_increasing:
        raise ValueError("市场日历必须非空、无缺失、严格递增")
    d = bars.loc[bars["date"].between(start, quote_end), list(BAR_COLUMNS)]
    if d.empty:
        return pd.DataFrame({"date": [], "code": [], "r1": []}, dtype=object)
    day_idx = days.get_indexer(d["date"])
    code_idx = pd.factorize(d["code"], sort=False)[0]
    if (day_idx < 0).any() or (code_idx < 0).any():
        raise ValueError("行情含非市场交易日或缺失证券代码")
    width = len(days)
    key = code_idx.astype(np.int64) * width + day_idx
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    if (sorted_key[1:] == sorted_key[:-1]).any():
        raise ValueError("行情 (date, code) 键重复")

    op, cl, nav = (d[col].to_numpy(dtype=np.float64, na_value=np.nan) for col in ("open", "close", "nav"))
    quoted = d["is_suspended"].eq(0).fillna(False).to_numpy(dtype=bool)
    valid = (quoted & np.isfinite(op) & np.isfinite(cl) & np.isfinite(nav)
             & (op > 0) & (cl > 0) & (nav > 0))
    adj_open = np.full(len(d), np.nan)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        adj_open[valid] = nav[valid] * (op[valid] / cl[valid])
    adj_open[~np.isfinite(adj_open) | (adj_open <= 0)] = np.nan
    sorted_open = adj_open[order]
    cutoff = days.searchsorted(quote_end, side="right")

    def quote(offset: int) -> np.ndarray:
        wanted = key + offset
        idx = np.searchsorted(sorted_key, wanted).clip(max=len(sorted_key) - 1)
        hit = (day_idx + offset < cutoff) & (sorted_key[idx] == wanted)
        return np.where(hit, sorted_open[idx], np.nan)

    entry, exit_ = quote(1), quote(2)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        r1 = exit_ / entry - 1.0
    r1[~np.isfinite(r1)] = np.nan
    signal = d["date"].le(end).to_numpy()
    return pd.DataFrame({"date": d["date"].to_numpy()[signal], "code": d["code"].to_numpy()[signal],
                         "r1": r1[signal]})


def _matrix(keys: pd.DataFrame, values: np.ndarray, dates: pd.Index, codes: pd.Index) -> np.ndarray:
    rows = dates.get_indexer(keys["date"])
    cols = codes.get_indexer(keys["code"])
    m = np.full((len(dates), len(codes)), np.nan)
    known = (rows >= 0) & (cols >= 0)
    m[rows[known], cols[known]] = values[known]
    return m


def _target_row(score: np.ndarray, kind: str, top_n: int) -> np.ndarray:
    """单日目标权重；无效分数不参与，不符合规则的权重大为 0。"""
    w = np.zeros_like(score)
    ok = np.isfinite(score)
    k = int(ok.sum())
    if k == 0:
        return w
    if kind == "breadth":
        n = min(top_n, k)
        pick = np.flatnonzero(ok)[np.argsort(-score[ok], kind="stable")[:n]]
        w[pick] = 1.0 / n
        return w
    order = np.argsort(-score[ok], kind="stable")
    u = 1.0 - (np.arange(k) + 0.5) / k
    raw = np.maximum(0.0, 2.0 * u - 1.0)
    if raw.sum() <= 0:
        return w
    w[np.flatnonzero(ok)[order]] = raw / raw.sum()
    return w


def _ladder(weights: np.ndarray, ladder: int) -> np.ndarray:
    """W_t = 前 H 日目标的等权平均；窗口首日按扩张均值起步。

    不能丢弃前 H−1 日：窗口起点常常紧接一段急跌，丢掉起始日等于把首段回撤剔出
    样本，会把日均收益整段抬高（2024Q4 实测偏差 +0.147pp/日）。
    """
    out = np.full_like(weights, np.nan)
    for t in range(len(weights)):
        out[t] = weights[max(0, t - ladder + 1):t + 1].mean(axis=0)
    return out


def _block_boot(x: np.ndarray, block: int, reps: int, seed: int) -> np.ndarray:
    n = len(x)
    if n == 0:
        return np.array([])
    block = max(1, min(block, n))
    k = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    return x[idx].mean(axis=1)


def _summ(x: np.ndarray, blocks: int, reps: int, seed: int) -> dict:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return {"days": 0}
    boot = _block_boot(x, blocks, reps, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean_pp": round(float(x.mean()) * 100, 4),
            "ci95_pp": [round(float(lo) * 100, 4), round(float(hi) * 100, 4)],
            "ann_pp": round(float(x.mean()) * 100 * HOLDINGS_PER_YEAR, 2),
            "cum_pp": round(float(x.sum()) * 100, 3),
            "t_like": round(float(x.mean() / (boot.std(ddof=1) or np.nan)), 2)}


def tilt_series(scores: pd.DataFrame, returns: pd.DataFrame, *, kind: str, top_n: int = 5,
                ladder: int = LADDER, buy_cost: float = BUY_COST, sell_cost: float = SELL_COST) -> dict:
    """单臂的逐日 gross / active / cost / 换手。

    scores 需为 date/code/score 全截面；returns 为 date/code/r1。
    """
    if ladder < 1:
        raise ValueError("ladder 必须 >= 1")
    if not 0 <= buy_cost < 1 or not 0 <= sell_cost < 1:
        raise ValueError("单边费率须在 [0,1) 内")
    dates = pd.Index(sorted(scores["date"].unique()))
    codes = pd.Index(sorted(set(scores["code"]) | set(returns["code"])))
    s = _matrix(scores[["date", "code"]], scores["score"].to_numpy(float), dates, codes)
    r = _matrix(returns[["date", "code"]], returns["r1"].to_numpy(float), dates, codes)
    obs = np.isfinite(r)
    r0 = np.where(obs, r, 0.0)

    target = np.vstack([_target_row(s[t], kind, top_n) for t in range(len(dates))])
    weights = _ladder(target, ladder)

    gross, active, cost_b, cost_s, cov, n_eff = ([] for _ in range(6))
    prev = np.zeros(codes.size)
    days = []
    for t in range(len(dates)):
        w = weights[t]
        if not np.isfinite(w).all():
            continue
        m = obs[t]
        shown = w * m
        total = shown.sum()
        if total <= 0.5:
            continue
        wn = shown / total
        g = float(wn @ r0[t])
        bench = float(r0[t][m].mean()) if m.any() else np.nan
        delta = wn - prev
        cost_b.append(float(np.maximum(0.0, delta).sum()))
        cost_s.append(float(np.maximum(0.0, -delta).sum()))
        gross.append(g)
        active.append(g - bench)
        cov.append(float(1.0 - total))
        n_eff.append(float((total ** 2) / max(float((wn ** 2).sum()), 1e-12)))
        prev = wn
        days.append(str(dates[t]))

    if not gross:
        raise ValueError("没有可评估的交易日：权重与收益无可观测交集")
    cb = np.asarray(cost_b)
    cs = np.asarray(cost_s)
    cost = cb * buy_cost + cs * sell_cost
    return {"days": len(days), "dates": days,
            "gross": np.asarray(gross), "active": np.asarray(active), "cost": cost,
            "turnover_buy": cb, "turnover_sell": cs,
            "missing_weight": np.asarray(cov), "effective_n": np.asarray(n_eff)}


def evaluate_tilt(window, models, *, breadth=BREADTH, ladder: int = LADDER, include_tilt: bool = True,
                  buy_cost: float = BUY_COST, sell_cost: float = SELL_COST,
                  blocks: int = BLOCK_DAYS, reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> dict:
    """统一入口：全截面分数 → 宽度剖面 + 连续倾斜臂。"""
    if not models:
        raise ValueError("截面倾斜尺需要模型分数")
    if reps < 1 or blocks < 1 or ladder < 1:
        raise ValueError("reps / blocks / ladder 必须为正")
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ValueError("模型名称重复")
    for m in models:
        if m.coverage != "full":
            raise ValueError(f"{m.name} 为 TopK 截断，截面倾斜尺需要全截面分数")
        if not m.scores["date"].between(window.start, window.end).all():
            raise ValueError(f"{m.name} 含窗口外分数")
    if any(n < 1 for n in breadth):
        raise ValueError("breadth 的每个 N 必须为正")

    from core.data.calendar import trading_calendar

    calendar = trading_calendar()
    pos = int(np.searchsorted(calendar, window.end, side="right")) - 1
    if pos < 0:
        raise ValueError(f"{window.end} 不在市场日历内")
    quote_end = str(calendar[min(pos + 2, len(calendar) - 1)])
    bars = load_bars(window.start, quote_end)
    returns = next_open_returns(bars, calendar, start=window.start, end=window.end, quote_end=quote_end)
    signal_days = int(returns["date"].nunique())
    returns = returns.loc[np.isfinite(returns["r1"])]
    if returns.empty:
        raise ValueError("窗口内没有成熟的 T+1→T+2 开盘收益")

    out = {}
    for m in models:
        joined = m.scores.merge(returns, on=["date", "code"], how="left")
        coverage = float(np.isfinite(joined["r1"]).mean())
        arms = {}
        for n in breadth:
            series = tilt_series(m.scores, returns, kind="breadth", top_n=int(n), ladder=ladder,
                                 buy_cost=buy_cost, sell_cost=sell_cost)
            arms[f"top{n}"] = _arm_report(series, blocks, reps, seed)
        if include_tilt:
            series = tilt_series(m.scores, returns, kind="tilt", top_n=0, ladder=ladder,
                                 buy_cost=buy_cost, sell_cost=sell_cost)
            arms["tilt"] = _arm_report(series, blocks, reps, seed)
        out[m.name] = {**m.describe(), "return_coverage": round(coverage, 4), "arms": arms,
                       "rank_ic": _rank_ic_block(joined, breadth, blocks, reps, seed)}

    return {"protocol": "tilt_ruler",
            "spec": {"start": window.start, "end": window.end, "quote_end": quote_end,
                     "signal_days": signal_days, "matured_return_days": int(returns["date"].nunique()),
                     "estimators": ["topn_active", "weighted_rank_ic"],
                     "ladder": ladder, "breadth": list(breadth), "include_tilt": include_tilt,
                     "buy_cost": buy_cost, "sell_cost": sell_cost,
                     "block_days": blocks, "reps": reps, "bootstrap_seed": seed,
                     "return_unit": "fraction", "data_dir": str(cfg.DATA_DIR)},
            "models": out}


def _ic_summary(x: np.ndarray, blocks: int, reps: int, seed: int) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"days": 0}
    boot = _block_boot(x, blocks, reps, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": round(float(x.mean()), 5), "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "days": int(x.size)}


def _rank_ic_block(joined: pd.DataFrame, breadth, blocks: int, reps: int, seed: int) -> dict:
    """宽度由持仓数反解 α，在当日全截面上算加权秩相关；另给 α=0 的均匀参照。"""
    n_ref = int(np.median(joined.groupby("date").size()))
    out = {"n_reference": n_ref, "widths": {}}
    for n in breadth:
        width = min(int(n), n_ref)
        alpha = alpha_for_width(width, n_ref)
        tab = daily_weighted_ic(joined["date"], joined["score"], joined["r1"], alpha)
        out["widths"][f"top{n}"] = {"alpha": round(alpha, 4),
                                    "effective_width": round(effective_width(alpha, n_ref), 2),
                                    **_ic_summary(tab["ic"], blocks, reps, seed)}
    tab = daily_weighted_ic(joined["date"], joined["score"], joined["r1"], 0.0)
    out["widths"]["all"] = {"alpha": 0.0, "effective_width": n_ref,
                            **_ic_summary(tab["ic"], blocks, reps, seed)}
    return out


def _arm_report(series: dict, blocks: int, reps: int, seed: int) -> dict:
    cost = series["cost"]
    net = series["gross"] - cost
    return {"days": series["days"],
            "gross": _summ(series["gross"], blocks, reps, seed),
            "active": _summ(series["active"], blocks, reps, seed),
            "net": _summ(net, blocks, reps, seed),
            "cost_pp_per_day": round(float(cost.mean()) * 100, 4),
            "turnover_buy": round(float(series["turnover_buy"].mean()), 4),
            "turnover_sell": round(float(series["turnover_sell"].mean()), 4),
            "effective_n": round(float(series["effective_n"].mean()), 1),
            "missing_weight": round(float(series["missing_weight"].mean()), 4)}
