"""B1：三套出场对照回测（标签规则 / 执行层 / 纯排名）。

口径见 `docs/工作日志/17_B1三套出场对照预注册.md`。

产物：
- data/_meta/exit_gap_v2.json
- logs/exit_gap_v2.md
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import ablation as ab  # noqa: E402
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("exit_gap", "exit_gap_v2.log")
BUY_COST = cfg.BUY_COST
SELL_COST = cfg.SELL_COST
P_ENTRY_MIN = 0.5
H_GRID = [0, 3, 5, 7, 10]
EVAL_YEARS = [2023, 2024]
TRAIN_YEARS = list(range(2009, 2023))
EXEC_DIR = cfg.DATA_DIR / "exec"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dense(panel: pd.DataFrame, cal: np.ndarray, codes: np.ndarray, col: str, dtype=float) -> np.ndarray:
    """(len(cal), len(codes)) 稠密矩阵，缺失为 NaN / False。"""
    m = np.full((len(cal), len(codes)), np.nan if dtype is float else False, dtype=dtype)
    ci = {c: i for i, c in enumerate(codes)}
    di = {d: i for i, d in enumerate(cal)}
    sub = panel[panel["date"].isin(di) & panel["code"].isin(ci)]
    rows = sub["date"].map(di).to_numpy()
    cols = sub["code"].map(ci).to_numpy()
    if dtype is float:
        m[rows, cols] = sub[col].to_numpy(dtype=float)
    else:
        m[rows, cols] = sub[col].to_numpy(dtype=bool)
    return m


def _first_true(bools: np.ndarray, start: int):
    """bool 数组中 index ≥ start 的第一个 True 的位置；没有则 None。"""
    idx = np.flatnonzero(bools)
    if len(idx) == 0:
        return None
    j = np.searchsorted(idx, start)
    return int(idx[j]) if j < len(idx) else None


class Board:
    """一次运行的全部面板与退出规则。"""

    def __init__(self, exec_df: pd.DataFrame, cal: np.ndarray, codes: np.ndarray):
        self.cal = cal
        self.codes = codes
        self.nav = _dense(exec_df, cal, codes, "nav")
        self.ma20 = _dense(exec_df, cal, codes, "ma20")
        self.sellable = _dense(exec_df, cal, codes, "is_sellable", dtype=bool)
        self.buyable = _dense(exec_df, cal, codes, "is_buyable", dtype=bool)
        self.tradable = _dense(exec_df, cal, codes, "is_tradable", dtype=bool)
        self.block_ret = _dense(exec_df, cal, codes, "block_ret")
        # R1：nav 下穿自身 MA20
        with np.errstate(invalid="ignore"):
            r1 = (self.nav[:-1] >= self.ma20[:-1]) & (self.nav[1:] < self.ma20[1:])
        self.r1 = np.vstack([np.zeros((1, len(codes)), dtype=bool), r1])
        # R2：连续 3 日相对交易块超额为负
        neg = self.block_ret < 0
        r2 = np.zeros_like(neg)
        r2[2:] = neg[2:] & neg[1:-1] & neg[:-2]
        self.r2 = r2
        self.in_topk = np.zeros((len(cal), len(codes)), dtype=bool)
        self.score: np.ndarray | None = None

    def set_topk(self, score: np.ndarray, p_valid: np.ndarray, tradable: np.ndarray, k: int):
        """按分数取每日 TopK（只在可交易且 p_valid 过门槛的池里取）。"""
        self.in_topk[:] = False
        self.score = np.array(score, dtype="float64", copy=True)
        for i in range(len(self.cal)):
            cand = np.flatnonzero(tradable[i] & (p_valid[i] >= P_ENTRY_MIN)
                                  & np.isfinite(score[i]))
            if len(cand) == 0:
                continue
            order = cand[np.argsort(-score[i][cand])[:k]]
            self.in_topk[i, order] = True

    def exit_rank(self, ci: int, entry_i: int, h_protect: int):
        """模式 C/B 的排名退出触发日：entry_i 之后第一个不在 TopK 的交易日。"""
        start = entry_i + 1
        if h_protect > 0:
            start = max(start, entry_i + 1 + h_protect)
        return _first_true(~self.in_topk[:, ci], start)

    def exit_risk(self, ci: int, entry_i: int):
        """硬风控触发日：R1 或 R2。"""
        risk = self.r1[:, ci] | self.r2[:, ci]
        return _first_true(risk, entry_i + 1)

    def sell_day(self, ci: int, trigger_i: int):
        """触发后顺延到最近可卖日。"""
        if trigger_i is None:
            return None
        j = trigger_i
        while j < len(self.cal) and not bool(self.sellable[j, ci]):
            j += 1
        return j if j < len(self.cal) else None


def _simulate(board: Board, k: int, mode: str, h_protect: int,
              buy_cost: float = BUY_COST, sell_cost: float = SELL_COST) -> dict:
    """组合回测。mode ∈ {'B','C'}。"""
    n_d, n_c = board.nav.shape
    cash = 1.0
    pos: dict[int, dict] = {}
    pending: list[dict] = []
    equity = np.full(n_d, np.nan)
    turnover = 0.0
    trades = 0
    for i in range(n_d):
        # 1) 昨日排队的买入在今日收盘成交
        for pb in pending:
            ci = pb["ci"]
            if not bool(board.buyable[i, ci]) or not np.isfinite(board.nav[i, ci]):
                continue
            px = board.nav[i, ci]
            if px <= 0 or cash <= 0:
                continue
            value = min(pb["value"], cash / (1 + buy_cost))
            if value <= 0:
                continue
            shares = value / px
            cash -= value * (1 + buy_cost)
            turnover += value
            trades += 1
            pos[ci] = {"shares": shares, "entry_i": i, "signal_i": pb["signal_i"],
                       "exit_trigger": None}
        pending = []
        # 2) 出场检查
        for ci in list(pos.keys()):
            p = pos[ci]
            if p["exit_trigger"] is None:
                if mode == "C":
                    p["exit_trigger"] = board.exit_rank(ci, p["entry_i"], 0)
                else:
                    trg_risk = board.exit_risk(ci, p["entry_i"])
                    trg_rank = board.exit_rank(ci, p["entry_i"], h_protect)
                    cands = [t for t in (trg_risk, trg_rank) if t is not None]
                    p["exit_trigger"] = min(cands) if cands else None
            if p["exit_trigger"] is None or i < p["exit_trigger"]:
                continue
            if not bool(board.sellable[i, ci]) or not np.isfinite(board.nav[i, ci]):
                continue
            px = board.nav[i, ci]
            value = p["shares"] * px
            cash += value * (1 - sell_cost)
            turnover += value
            trades += 1
            del pos[ci]
        # 3) 盯市
        eq = cash
        for ci, p in pos.items():
            px = board.nav[i, ci]
            if np.isfinite(px) and px > 0:
                eq += p["shares"] * px
        equity[i] = eq
        # 4) 选股排队（T 日信号，T+1 收盘成交）
        free = k - len(pos) - len(pending)
        if free > 0 and i + 1 < n_d:
            held = set(pos.keys())
            picks = np.flatnonzero(board.in_topk[i] & board.tradable[i])
            # 补仓必须按分数从高到低；flatnonzero 返回代码字典序，是错的
            if getattr(board, "score", None) is not None:
                fin = picks[np.isfinite(board.score[i][picks])]
                picks = fin[np.argsort(-board.score[i][fin])]
            n_added = 0
            for ci in picks:
                if n_added >= free:
                    break
                if ci in held:
                    continue
                val = equity[i] / k
                if val <= 0:
                    continue
                pending.append({"ci": int(ci), "value": val, "signal_i": i})
                n_added += 1
    # 5) 期末清算
    last = n_d - 1
    for ci, p in pos.items():
        px = board.nav[last, ci]
        if np.isfinite(px) and px > 0:
            value = p["shares"] * px
            cash += value * (1 - sell_cost)
            turnover += value
            trades += 1
    equity[last] = cash
    return {"equity": equity, "turnover": turnover, "trades": trades}


def _metrics(equity: np.ndarray, mkt: np.ndarray, cal: np.ndarray) -> dict:
    e = equity[np.isfinite(equity)]
    if len(e) < 10:
        return {}
    rets = np.diff(e) / e[:-1]
    rets = rets[np.isfinite(rets)]
    n = len(rets)
    ann = (e[-1] / e[0]) ** (252.0 / n) - 1.0
    vol = float(rets.std(ddof=1)) * np.sqrt(252) if n > 1 else 0.0
    exc = rets - mkt[:n] if len(mkt) >= n else rets - (mkt.mean() if len(mkt) else 0.0)
    sharpe = float(exc.mean() / exc.std(ddof=1) * np.sqrt(252)) if n > 1 and exc.std(ddof=1) > 0 else None
    peak = np.maximum.accumulate(e)
    mdd = float((e / peak - 1).min())
    mask = np.isfinite(equity)
    idx = pd.DatetimeIndex(pd.to_datetime(cal[mask]))
    s = pd.Series(e, index=idx)
    mon_ret = s.resample("ME").last().pct_change().dropna()
    pos_m = int((mon_ret > 0).sum())
    tot = float(mon_ret.sum())
    return {
        "total_return": round(float(e[-1] / e[0] - 1), 6),
        "ann_return": round(float(ann), 6),
        "ann_vol": round(float(vol), 6),
        "sharpe_excess": None if sharpe is None else round(sharpe, 3),
        "max_dd": round(mdd, 6),
        "monthly_positive_ratio": round(pos_m / len(mon_ret), 4) if len(mon_ret) else None,
        "month_max_share": round(float(mon_ret.max() / tot), 4) if tot > 0 and len(mon_ret) else None,
        "n_days": int(n),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="ridge,lightgbm")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    args = ap.parse_args()
    seeds = args.seeds or list(ab.SEEDS)

    m33 = _load("a33", "scripts/pipeline/33_stage1_v2.py")
    gc = m33.group_columns()
    all_cols = sum((gc[g] for g in ab.GROUPS), [])

    exec_df = pd.concat([pd.read_parquet(EXEC_DIR / f"exec_{y}.parquet")
                         for y in (2022, 2023, 2024, 2025)], ignore_index=True)
    cal_all = np.array(sorted(exec_df["date"].unique()))
    codes = np.array(sorted(exec_df["code"].unique()))
    cal = cal_all[(cal_all >= "2023-01-01") & (cal_all <= "2024-12-31")]
    LOG.info("执行面板：%d 交易日 × %d 只股票", len(cal), len(codes))
    board = Board(exec_df, cal, codes)

    mkt = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"])
    mkt_map = dict(zip(mkt["date"], mkt["mkt_ret_ew"]))
    mkt_arr = np.array([mkt_map.get(d, 0.0) for d in cal], dtype=float)
    mkt_cum = float(np.prod(1 + mkt_arr) - 1)
    mkt_ann = float((1 + mkt_cum) ** (252 / max(len(mkt_arr), 1)) - 1)
    mkt_eq = np.cumprod(1 + mkt_arr)
    mkt_mdd = float((mkt_eq / np.maximum.accumulate(mkt_eq) - 1).min())
    out_market = {"cum_return": round(mkt_cum, 6), "ann_return": round(mkt_ann, 6),
                  "max_dd": round(mkt_mdd, 6), "n_days": int(len(mkt_arr))}
    LOG.info("全市场等权基准：累计 %.4f 年化 %.4f 最大回撤 %.4f", mkt_cum, mkt_ann, mkt_mdd)

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "label_version": "v2", "k": ab.MIN_GROUP_FOR_TOPK,
           "p_entry_min": P_ENTRY_MIN, "h_grid": H_GRID,
           "cost": {"buy": BUY_COST, "sell": SELL_COST},
           "market_benchmark": out_market,
           "cells": []}
    t0 = time.time()
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        for seed in seeds:
            tr_rank = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                     split_end=ab.SPLIT["train_end"], pool="rank")
            tr_all = m33.load_panel(TRAIN_YEARS, all_cols, sample=True, seed=seed,
                                    split_end=ab.SPLIT["train_end"], pool="all")
            va = m33.load_panel(EVAL_YEARS, all_cols, sample=False, seed=seed,
                                split_end=ab.SPLIT["val_end"], pool="all")
            parts = m33.fit_predict_parts(tr_rank, tr_all, va, all_cols, arm, seed=seed)
            score = parts["score"]
            p_valid = parts["p_valid"]
            di = {d: i for i, d in enumerate(cal)}
            ci_map = {c: i for i, c in enumerate(codes)}
            sc = np.full((len(cal), len(codes)), np.nan)
            pv = np.zeros((len(cal), len(codes)))
            rows = va["date"].map(di).to_numpy()
            cols_ = va["code"].map(ci_map).to_numpy()
            ok = np.array([r in di and c in ci_map for r, c in zip(va["date"], va["code"])])
            sc[rows[ok], cols_[ok]] = score[ok]
            pv[rows[ok], cols_[ok]] = p_valid[ok]
            board.set_topk(sc, pv, board.tradable & np.isfinite(sc), ab.MIN_GROUP_FOR_TOPK)

            cell = {"arm": arm, "seed": seed, "portfolio": {}, "per_trade": {}}
            for mode, hs in (("C", [0]), ("B", H_GRID)):
                for h in hs:
                    sim = _simulate(board, ab.MIN_GROUP_FOR_TOPK, mode, h)
                    met = _metrics(sim["equity"], mkt_arr, cal)
                    met["turnover_annual"] = round(
                        sim["turnover"] / max(np.nanmean(sim["equity"]), 1e-9) * 252 / max(met.get("n_days", 1), 1), 4)
                    met["trades"] = sim["trades"]
                    # 成本前后分解
                    sim0 = _simulate(board, ab.MIN_GROUP_FOR_TOPK, mode, h, 0.0, 0.0)
                    met0 = _metrics(sim0["equity"], mkt_arr, cal)
                    met["gross_total_return"] = met0.get("total_return")
                    met["gross_ann_return"] = met0.get("ann_return")
                    met["cost_drag_ann"] = (round(met0.get("ann_return", 0) - met.get("ann_return", 0), 6)
                                             if met0.get("ann_return") is not None else None)
                    met["ann_excess_vs_market"] = (round(met["ann_return"] - mkt_ann, 6)
                                                  if met.get("ann_return") is not None else None)
                    key = f"{mode}|H={h}"
                    cell["portfolio"][key] = met
                    LOG.info("%s seed=%d %s 净累计=%.4f 毛累计=%.4f 年化=%.4f 毛年化=%.4f mdd=%.4f trades=%d",
                             arm, seed, key, met.get("total_return", 0), met0.get("total_return", 0),
                             met.get("ann_return", 0), met0.get("ann_return", 0),
                             met.get("max_dd", 0), sim["trades"])

            # 逐笔对比（同一批 Top5 pick，按是否事件 pick 分层）
            va = va.copy()
            va["_row"] = np.arange(len(va))
            va["_di"] = va["date"].map(di)
            va["_ci"] = va["code"].map(ci_map)
            top_rows = []
            for i in range(len(cal)):
                picks = np.flatnonzero(board.in_topk[i])
                if len(picks) == 0:
                    continue
                for ci in picks:
                    top_rows.append((i, int(ci)))
            if top_rows:
                tdf = pd.DataFrame(top_rows, columns=["_di", "_ci"])
                sel = va.merge(tdf, on=["_di", "_ci"], how="inner")
                buckets = {"all": {"A": [], "B": [], "C": []},
                           "event": {"A": [], "B": [], "C": []},
                           "non_event": {"A": [], "B": [], "C": []}}
                for _, r in sel.iterrows():
                    ci = int(r["_ci"])
                    i = int(r["_di"])
                    entry = i + 1
                    if entry >= len(cal) or not np.isfinite(board.nav[entry, ci]):
                        continue
                    if not bool(board.buyable[entry, ci]):
                        continue
                    px_entry = board.nav[entry, ci]
                    is_event = int(r["event_observed"]) == 1
                    bk = "event" if is_event else "non_event"
                    if is_event and np.isfinite(r["event_return"]):
                        buckets["all"]["A"].append(float(r["event_return"]) - (BUY_COST + SELL_COST))
                        buckets["event"]["A"].append(float(r["event_return"]) - (BUY_COST + SELL_COST))
                    for mode, h, key in (("C", 0, "C"), ("B", 5, "B")):
                        if mode == "C":
                            trg = board.exit_rank(ci, entry, 0)
                        else:
                            tr_risk = board.exit_risk(ci, entry)
                            tr_rank = board.exit_rank(ci, entry, h)
                            cands = [t for t in (tr_risk, tr_rank) if t is not None]
                            trg = min(cands) if cands else None
                        sd = board.sell_day(ci, trg)
                        if sd is None or not np.isfinite(board.nav[sd, ci]):
                            continue
                        v = float(board.nav[sd, ci] / px_entry - 1.0) - (BUY_COST + SELL_COST)
                        buckets["all"][key].append(v)
                        buckets[bk][key].append(v)
                for bname, modes in buckets.items():
                    cell["per_trade"][bname] = {}
                    for key, arr in modes.items():
                        a = np.asarray(arr, dtype=float)
                        cell["per_trade"][bname][key] = {
                            "n": int(len(a)),
                            "mean": round(float(a.mean()), 6) if len(a) else None,
                            "median": round(float(np.median(a)), 6) if len(a) else None,
                            "positive_ratio": round(float((a > 0).mean()), 4) if len(a) else None,
                        }
            out["cells"].append(cell)

    out["seconds"] = round(time.time() - t0, 1)

    # 市值单列对照：同机制组合，只把分数换成 log_mktcap_cs（无 p_valid 门槛）
    cap_parts = []
    for y in EVAL_YEARS:
        p = cfg.FEATURES_DIR / f"features_{y}.parquet"
        if p.exists():
            cap_parts.append(pd.read_parquet(p, columns=["code", "date", "log_mktcap_cs"]))
    capdf = pd.concat(cap_parts, ignore_index=True)
    capdf = capdf[capdf["date"].isin(set(cal))]
    capm = np.full((len(cal), len(codes)), np.nan)
    rows = capdf["date"].map(di).to_numpy()
    cols_ = capdf["code"].map(ci_map).to_numpy()
    capm[rows, cols_] = capdf["log_mktcap_cs"].to_numpy(dtype=float)
    board.set_topk(capm, np.ones_like(capm), board.tradable & np.isfinite(capm), ab.MIN_GROUP_FOR_TOPK)
    cap_cell = {"arm": "cap_only", "seed": 0, "portfolio": {}, "per_trade": {}}
    for mode, h in (("C", 0), ("B", 7)):
        sim = _simulate(board, ab.MIN_GROUP_FOR_TOPK, mode, h)
        met = _metrics(sim["equity"], mkt_arr, cal)
        met["turnover_annual"] = round(sim["turnover"] / max(np.nanmean(sim["equity"]), 1e-9)
                                       * 252 / max(met.get("n_days", 1), 1), 4)
        met["trades"] = sim["trades"]
        sim0 = _simulate(board, ab.MIN_GROUP_FOR_TOPK, mode, h, 0.0, 0.0)
        met0 = _metrics(sim0["equity"], mkt_arr, cal)
        met["gross_total_return"] = met0.get("total_return")
        met["gross_ann_return"] = met0.get("ann_return")
        met["cost_drag_ann"] = (round(met0.get("ann_return", 0) - met.get("ann_return", 0), 6)
                                 if met0.get("ann_return") is not None else None)
        met["ann_excess_vs_market"] = (round(met["ann_return"] - mkt_ann, 6)
                                      if met.get("ann_return") is not None else None)
        cap_cell["portfolio"][f"{mode}|H={h}"] = met
    out["cap_only"] = cap_cell

    (cfg.META_DIR / "exit_gap_v2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# B1 三套出场对照回测", "",
         f"生成时间：{out['generated_at']}　耗时：{out['seconds']}s　"
         f"K={out['k']}　p_valid 门槛={out['p_entry_min']}", "",
         f"市场基准（全市场等权）：累计 {out['market_benchmark']['cum_return']}　"
         f"年化 {out['market_benchmark']['ann_return']}　最大回撤 {out['market_benchmark']['max_dd']}", "",
         "## 组合口径（毛=零成本，净=含成本）", "",
         "| 臂 | 种子 | 模式 | H | 毛累计 | 净累计 | 毛年化 | 净年化 | 成本拖累 | 超额 | 最大回撤 | 月胜率 | 换手 | 笔数 |",
         "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in out["cells"]:
        for key, m in c["portfolio"].items():
            mode, h = key.split("|H=")
            L.append(f"| {c['arm']} | {c['seed']} | {mode} | {h} | {m.get('gross_total_return')} | "
                     f"{m.get('total_return')} | {m.get('gross_ann_return')} | {m.get('ann_return')} | "
                     f"{m.get('cost_drag_ann')} | {m.get('ann_excess_vs_market')} | "
                     f"{m.get('max_dd')} | {m.get('monthly_positive_ratio')} | "
                     f"{m.get('turnover_annual')} | {m.get('trades')} |")
    L += ["", "## 市值单列对照（同机制，只按 log_mktcap 排序）", "",
          "| 模式 | H | 毛累计 | 净累计 | 毛年化 | 净年化 | 超额 | 最大回撤 | 换手 | 笔数 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, m in out.get("cap_only", {}).get("portfolio", {}).items():
        mode, h = key.split("|H=")
        L.append(f"| {mode} | {h} | {m.get('gross_total_return')} | {m.get('total_return')} | "
                 f"{m.get('gross_ann_return')} | {m.get('ann_return')} | "
                 f"{m.get('ann_excess_vs_market')} | {m.get('max_dd')} | "
                 f"{m.get('turnover_annual')} | {m.get('trades')} |")

    L += ["", "## 逐笔口径（同一批 Top5 pick，模式 B 用 H=5）", "",
          "| 臂 | 种子 | 分层 | 模式 | 笔数 | 均值净超额 | 中位 | 正比例 |",
          "|---|---:|---|---|---:|---:|---:|---:|"]
    for c in out["cells"]:
        for bname, modes in c["per_trade"].items():
            for key, m in modes.items():
                L.append(f"| {c['arm']} | {c['seed']} | {bname} | {key} | {m['n']} | {m['mean']} | "
                         f"{m['median']} | {m['positive_ratio']} |")
    (cfg.LOGS_DIR / "exit_gap_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
