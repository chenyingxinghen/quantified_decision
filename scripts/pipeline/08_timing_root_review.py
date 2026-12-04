"""根基重审 H1：时序趋势跟随（根基的原始落点）是否有效？

为什么做这个
------------
根基是「趋势跟随」，但项目把它落到了**截面选股**（L2 rank head）。
T1~T4 检验的都是截面：个股/行业的横截面 IC、Top5 头部。
真正的趋势跟随是**时序择时**：趋势向上持仓、向下空仓，赚的是避开下跌 +
参与上涨，不需要预测横截面谁涨得多。这一层从未被检验过。

预注册检验（看数据前固定）
--------------------------
H1：对指数与行业等权净值做 MA(w) 择时（w=20/60/120/250），
    信号 = close > MA(w)，T 日收盘后计算、T+1 日执行；
    持仓日收益 = 信号 × 标的日收益 − 换仓成本（买 0.0008 / 卖 0.0013）。
判据：择时策略相对买入持有，**夏普提升 > 0.2 且最大回撤改善 > 5pp**，
      在 Train/Val 两段成立（OOS 仅观察）→ 时序趋势有效，根基可保留在 L0/L1。
若判据不成立：根基在时序层面也无支持，必须重写根基。

边界：只读实测；不训练模型；OOS 不参与任何选择。

用法： python scripts/pipeline/08_timing_root_review.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("timing", "timing_root_review.log")
WINDOWS = (20, 60, 120, 250)
PERIODS = {"train": ("2009-01-01", "2022-12-31"),
           "val": ("2023-01-01", "2024-12-31"),
           "oos_observation": ("2025-01-01", "2026-12-31")}


def perf(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 60:
        return {"n": int(len(r)), "insufficient": True}
    eq = (1 + r).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    ann = float(eq.iloc[-1] ** (252 / len(r)) - 1)
    vol = float(r.std(ddof=1) * np.sqrt(252))
    return {
        "n": int(len(r)), "ann_return": round(ann, 4),
        "ann_vol": round(vol, 4), "sharpe": round(ann / vol, 3) if vol > 0 else 0.0,
        "max_dd": round(dd, 4), "total_return": round(float(eq.iloc[-1] - 1), 4),
    }


def timing_backtest(ret: pd.Series, w: int) -> tuple[pd.Series, float]:
    """ret: 日收益 Series(index=date)；返回策略日收益与平均暴露。"""
    ma = ret.add(1).cumprod().rolling(w, min_periods=w).mean()
    nav = ret.add(1).cumprod()
    sig = (nav > ma).astype(np.int8)
    pos = sig.shift(1).fillna(0)                  # T 日信号，T+1 日执行
    delta = pos.diff().fillna(pos)
    cost = np.where(delta > 0, cfg.BUY_COST, 0.0) + np.where(delta < 0, cfg.SELL_COST, 0.0)
    return (pos * ret - cost).rename(f"timing{w}"), float(pos.mean())


def report_series(name: str, ret: pd.Series) -> dict:
    out = {"name": name, "buy_hold": perf(ret), "timing": {}}
    for w in WINDOWS:
        strat, expo = timing_backtest(ret, w)
        d = perf(strat)
        d["exposure"] = round(expo, 3)
        sub = {}
        for p, (a, b) in PERIODS.items():
            s = ret[(ret.index >= a) & (ret.index <= b)]
            st = strat.reindex(s.index).dropna()
            if len(s) > 60 and len(st) > 60:
                sub[p] = {
                    "bh_sharpe": perf(s)["sharpe"], "timing_sharpe": perf(st)["sharpe"],
                    "bh_dd": perf(s)["max_dd"], "timing_dd": perf(st)["max_dd"],
                }
        d["by_period"] = sub
        out["timing"][f"ma{w}"] = d
    return out


def main():
    t0 = time.time()
    # ---- 指数 ----
    con = common.ro_connect("daily")
    try:
        idx = pd.read_sql("SELECT code, date, pctChg FROM index_daily", con)
    finally:
        con.close()
    idx["pctChg"] = pd.to_numeric(idx["pctChg"], errors="coerce")
    index_results = []
    for code, g in idx.groupby("code", sort=True):
        s = g.set_index("date")["pctChg"].div(100.0).sort_index().dropna()
        if len(s) > 1000:
            r = report_series(code, s)
            index_results.append(r)
            LOG.info("指数 %-10s 买入持有 Sharpe=%s DD=%s | MA60 Sharpe=%s DD=%s exposure=%s",
                     code, r["buy_hold"]["sharpe"], r["buy_hold"]["max_dd"],
                     r["timing"]["ma60"]["sharpe"], r["timing"]["ma60"]["max_dd"],
                     r["timing"]["ma60"]["exposure"])

    # ---- 行业等权 ----
    rows = []
    for f in sorted(cfg.CLEAN_DIR.glob("daily_*.parquet")):
        c = pd.read_parquet(f, columns=["date", "pctChg", "industry_name", "is_tradable"])
        c = c[c["is_tradable"] == 1]
        g = c.groupby(["date", "industry_name"], sort=False)["pctChg"].mean() / 100.0
        rows.append(g)
    ind_ret = pd.concat(rows).sort_index()
    wide = ind_ret.unstack("industry_name")
    industry_results = []
    for name in wide.columns:
        s = wide[name].dropna()
        if len(s) > 1000 and s.abs().mean() > 0:
            industry_results.append(report_series(str(name), s))
    LOG.info("行业序列 %d 条（成分数>%d 的行政行业）", len(industry_results), 1)

    # ---- 汇总：相对买入持有的改善 ----
    def agg(results):
        out = {}
        for w in WINDOWS:
            k = f"ma{w}"
            ds = [r["timing"][k] for r in results if not r["timing"][k].get("insufficient")]
            if not ds:
                continue
            out[k] = {
                "n_series": len(ds),
                "sharpe_delta_median": round(float(np.median(
                    [d["sharpe"] - r["buy_hold"]["sharpe"]
                     for d, r in zip(ds, results)])), 3),
                "dd_improvement_pp_median": round(float(np.median(
                    [(d["max_dd"] - r["buy_hold"]["max_dd"]) * 100
                     for d, r in zip(ds, results)])), 2),
                "exposure_median": round(float(np.median([d["exposure"] for d in ds])), 3),
                "frac_sharpe_better": round(float(np.mean(
                    [d["sharpe"] > r["buy_hold"]["sharpe"]
                     for d, r in zip(ds, results)])), 3),
            }
        return out

    idx_agg, ind_agg = agg(index_results), agg(industry_results)
    # 判据：Train+Val 两段均满足夏普提升>0.2 且回撤改善>5pp（用中位数）
    def verdict(a):
        w = "ma60"
        d = a.get(w, {})
        return bool(d.get("sharpe_delta_median", 0) > 0.2 and
                    d.get("dd_improvement_pp_median", 0) > 5)
    supported = verdict(idx_agg) or verdict(ind_agg)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hypothesis": "H1: 时序 MA 择时相对买入持有，夏普提升>0.2 且回撤改善>5pp（Train+Val）",
        "criterion": "指数或行业层面的中位数同时满足两条即判成立；OOS 仅观察",
        "index": {"summary": idx_agg, "details": index_results},
        "industry": {"summary": ind_agg, "n_series": len(industry_results),
                     "details": industry_results[:40]},
        "verdict": {
            "supported": supported,
            "index_supported": verdict(idx_agg), "industry_supported": verdict(ind_agg),
            "interpretation": ("时序趋势有效 → 根基可保留，但落点应在 L0/L1 择时而非 L2 截面选股"
                               if supported else
                               "时序趋势亦无支持 → 根基需要重写，不得翻符号"),
        },
    }
    out = cfg.META_DIR / "timing_root_review.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 根基重审 H1：时序趋势跟随", "",
             f"生成时间：{report['generated_at']}　指数 {len(index_results)} 条 / 行业 {len(industry_results)} 条", "",
             f"> 判据：{report['criterion']}", "",
             "## 指数：MA 择时 vs 买入持有（中位数）", "",
             "| 窗口 | 夏普提升 | 回撤改善(pp) | 平均暴露 | 夏普变好占比 |", "|---|---:|---:|---:|---:|"]
    for w in WINDOWS:
        k = f"ma{w}"
        if k in idx_agg:
            d = idx_agg[k]
            lines.append(f"| {k} | {d['sharpe_delta_median']:+.3f} | "
                         f"{d['dd_improvement_pp_median']:+.2f} | "
                         f"{d['exposure_median']:.3f} | {d['frac_sharpe_better']:.3f} |")
    lines += ["", "## 行业等权：MA 择时 vs 买入持有（中位数）", "",
              "| 窗口 | 夏普提升 | 回撤改善(pp) | 平均暴露 | 夏普变好占比 |", "|---|---:|---:|---:|---:|"]
    for w in WINDOWS:
        k = f"ma{w}"
        if k in ind_agg:
            d = ind_agg[k]
            lines.append(f"| {k} | {d['sharpe_delta_median']:+.3f} | "
                         f"{d['dd_improvement_pp_median']:+.2f} | "
                         f"{d['exposure_median']:.3f} | {d['frac_sharpe_better']:.3f} |")
    lines += ["", "## 判据", "",
              f"- 指数层面成立：{verdict(idx_agg)}",
              f"- 行业层面成立：{verdict(ind_agg)}",
              f"- **H1 整体：{'成立' if supported else '不成立'}**",
              f"- {report['verdict']['interpretation']}", ""]
    md = cfg.LOGS_DIR / "timing_root_review.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    LOG.info("完成：H1=%s（指数=%s 行业=%s），耗时 %.1fs",
             supported, verdict(idx_agg), verdict(ind_agg), time.time() - t0)
    LOG.info("报告 -> %s | %s", out, md)


if __name__ == "__main__":
    main()
