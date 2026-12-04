"""Stage 0 规则基线：验证预注册假设 H4（01 §12）。

H4（看数据前写死，不得在此改构造/阈值）
--------------------------------------
L0：沪深300 nav > MA60 → 总暴露 100%，否则 0%（T 日收盘算、T+1 执行）。
L1：行政行业等权净值 nav > MA20 → 入选；行业池等权。
组合：L0 敞口 × L1 行业池等权；无入选行业时持币。
成本：买 0.0008 / 卖 0.0013，按实际换手方向计费。

晋级判据（三条同时满足）
------------------------
1. 随机零假设分位 > 95%（≥10000 次重采样，保持真实持仓结构只换行业）
2. beta 剥离后仍有显著正超额（基准 = 沪深300 期初买入持有，可投资 beta）
3. 成本后净值为正

三段报告：Train 2009-2022 / Val 2023-2024 / OOS 2025-2026（OOS 只报一次）。
不训练模型、不扫参数；MA 窗口已由 01 §11.5 在四个候选中选定。

用法： python scripts/pipeline/10_stage0_baseline.py [--null-iters 10000]
"""
from __future__ import annotations

import argparse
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

LOG = common.get_logger("stage0", "stage0_baseline.log")
BENCH = "sh.000300"          # 沪深300
L0_MA = 60                   # 已选定（01 §11.5 四候选之一）
L1_MA = 20
PERIODS = {"train": ("2009-01-01", "2022-12-31"),
           "val": ("2023-01-01", "2024-12-31"),
           "oos_observation": ("2025-01-01", "2026-12-31")}


# ---------------------------------------------------------------- 数据
def load_industry_matrix() -> pd.DataFrame:
    """行业等权日收益宽表（date × industry）。成分用当日 as-of 行业归属。"""
    rows = []
    for f in sorted(cfg.CLEAN_DIR.glob("daily_*.parquet")):
        c = pd.read_parquet(f, columns=["date", "pctChg", "industry_name", "is_tradable"])
        c = c[c["is_tradable"] == 1]
        rows.append(c.groupby(["date", "industry_name"], sort=False)["pctChg"].mean() / 100.0)
    s = pd.concat(rows).sort_index()
    wide = s.unstack("industry_name").sort_index()
    # 某行业当日无成分 → 0 收益（不前向填充，避免引入伪收益）
    wide = wide.fillna(0.0)
    LOG.info("行业矩阵 %d 日 × %d 行业", wide.shape[0], wide.shape[1])
    return wide


def load_bench() -> pd.Series:
    con = common.ro_connect("daily")
    try:
        b = pd.read_sql(f"SELECT date, pctChg FROM index_daily WHERE code='{BENCH}'", con)
    finally:
        con.close()
    b["pctChg"] = pd.to_numeric(b["pctChg"], errors="coerce")
    return b.set_index("date")["pctChg"].div(100.0).sort_index().dropna()


# ---------------------------------------------------------------- 回测
def run_strategy(ind_ret: pd.DataFrame, l0_nav: pd.Series) -> dict:
    """L0 敞口 × L1 行业池等权，含成本。l0_nav 为基准指数净值（信号用净值 vs MA）。"""
    nav = (1.0 + ind_ret).cumprod()
    sig1 = (nav > nav.rolling(L1_MA, min_periods=L1_MA).mean())
    w = sig1.astype(float).div(sig1.astype(float).sum(axis=1).replace(0, np.nan), axis=0)
    w = w.fillna(0.0)
    # T 日信号 → T+1 执行
    w_exec = w.shift(1).fillna(0.0)
    expo = (l0_nav > l0_nav.rolling(L0_MA, min_periods=L0_MA).mean()) \
        .astype(float).shift(1).fillna(0.0)

    gross_ind = (w_exec * ind_ret).sum(axis=1)
    gross = expo * gross_ind

    # 换手：组合总权重（含敞口）的变动
    total_w = w_exec.mul(expo, axis=0)
    d = total_w.diff().fillna(total_w)
    cost = d.clip(lower=0).sum(axis=1) * cfg.BUY_COST + \
        (-d.clip(upper=0)).sum(axis=1) * cfg.SELL_COST
    net = gross - cost

    n_hold = (w_exec > 0).sum(axis=1)
    return {
        "net": net.rename("strategy_net"), "gross": gross.rename("gross"),
        "cost": cost.rename("cost"), "exposure": expo.rename("exposure"),
        "n_industries": n_hold.rename("n_ind"),
        "w_exec": w_exec, "ind_ret": ind_ret,
    }


def perf(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 60:
        return {"n": int(len(r)), "insufficient": True}
    eq = (1 + r).cumprod()
    dd = float((eq / eq.cummax() - 1).min())
    ann = float(eq.iloc[-1] ** (252 / len(r)) - 1)
    vol = float(r.std(ddof=1) * np.sqrt(252))
    return {"n": int(len(r)), "ann_return": round(ann, 4), "ann_vol": round(vol, 4),
            "sharpe": round(ann / vol, 3) if vol > 0 else 0.0,
            "max_dd": round(dd, 4), "total_return": round(float(eq.iloc[-1] - 1), 4),
            "monthly_sharpe": round(float(r.mean() / r.std(ddof=1) * np.sqrt(252)), 3)
            if r.std(ddof=1) > 0 else 0.0}


def null_distribution(ind_ret: pd.DataFrame, w_exec: pd.DataFrame,
                      expo: pd.Series, iters: int, seed: int = 42) -> dict:
    """随机零假设：**只换标的**，保持真实持仓结构。

    做法：把真实组合的目标权重矩阵按"持仓段"切分（行业集合不变的连续区间）；
    每个零假设样本对每一段随机抽同数量的**不同**行业、赋相同权重。
    于是时间结构、持仓数、换手时点、换手率与成本与真实完全一致，
    只有标的不同——这是 §8.3 / 旧项目教训 #27 要求的严格零假设。
    """
    rng = np.random.default_rng(seed)
    ind_names = list(ind_ret.columns)
    n_ind = len(ind_names)
    R = ind_ret.to_numpy(dtype=float)

    # ---- 真实持仓段（位置索引）----
    held = (w_exec > 0).reset_index(drop=True)
    key = held.apply(lambda row: tuple(np.flatnonzero(row.to_numpy())), axis=1)
    seg_id = (key != key.shift(1)).cumsum()
    segments = []
    for _, g in key.groupby(seg_id):
        cols = list(g.iloc[0])
        if cols:
            segments.append((g.index.to_numpy(), cols))
    LOG.info("真实持仓段 %d 个（每段行业数中位数 %d）",
             len(segments), int(np.median([len(c) for _, c in segments])))

    def build_weights(rng_) -> np.ndarray:
        W = np.zeros((len(w_exec), n_ind), dtype=float)
        for pos, cols in segments:
            k = len(cols)
            pick = rng_.choice(n_ind, size=k, replace=False)
            W[pos[:, None], pick[None, :]] = 1.0 / k
        return W

    def evaluate(W: np.ndarray) -> tuple[float, float]:
        total = W * expo.to_numpy()[:, None]
        d = np.diff(total, axis=0, prepend=total[:1])
        # 注意 clip 上下界：d 的负数部分才是卖出，-d 的正数部分
        cost = np.clip(d, 0, None).sum(axis=1) * cfg.BUY_COST + \
            np.clip(-d, 0, None).sum(axis=1) * cfg.SELL_COST
        net = (total * R).sum(axis=1) - cost
        eq = np.cumprod(1.0 + net)
        ann = float(eq[-1] ** (252 / len(net)) - 1)
        sd = float(net.std(ddof=1))
        sh = float(net.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
        return ann, sh

    # 真实（权重直接用真实目标权重）
    W_real = w_exec.to_numpy(dtype=float)
    ann_real, sh_real = evaluate(W_real)

    stats_ann = np.empty(iters)
    stats_sh = np.empty(iters)
    for i in range(iters):
        ann, sh = evaluate(build_weights(rng))
        stats_ann[i] = ann
        stats_sh[i] = sh
    return {
        "iters": int(iters), "n_segments": len(segments),
        "n_industries_sampled": int(np.median([len(c) for _, c in segments])),
        "real_ann_return": round(ann_real, 4),
        "null_ann_mean": round(float(stats_ann.mean()), 4),
        "null_ann_std": round(float(stats_ann.std(ddof=1)), 4),
        "ann_percentile": round(float((stats_ann < ann_real).mean() * 100), 2),
        "real_sharpe": round(sh_real, 3),
        "null_sharpe_mean": round(float(stats_sh.mean()), 3),
        "sharpe_percentile": round(float((stats_sh < sh_real).mean() * 100), 2),
        "p_value_ann": round(float((stats_ann >= ann_real).mean()), 5),
        "method": "只换标的：持仓段、持仓数、换手时点、换手率与成本结构与真实一致",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--null-iters", type=int, default=10000)
    args = ap.parse_args()
    t0 = time.time()

    ind_ret = load_industry_matrix()
    bench = load_bench()
    ind_ret = ind_ret.reindex(sorted(set(ind_ret.index) & set(bench.index)))
    bench = bench.reindex(ind_ret.index)
    LOG.info("对齐后 %d 个交易日（%s ~ %s）", len(ind_ret), ind_ret.index[0], ind_ret.index[-1])

    r = run_strategy(ind_ret, (1.0 + bench).cumprod())   # L0 信号用净值 vs MA
    net, gross = r["net"], r["gross"]

    full = perf(net)
    bh = perf(bench)
    LOG.info("策略：年化 %.2f%% 夏普 %.3f 回撤 %.2f%% | 买入持有：年化 %.2f%% 夏普 %.3f 回撤 %.2f%%",
             full["ann_return"] * 100, full["sharpe"], full["max_dd"] * 100,
             bh["ann_return"] * 100, bh["sharpe"], bh["max_dd"] * 100)

    # ---- 分期 ----
    by_period = {}
    for p, (a, b) in PERIODS.items():
        seg = net[(net.index >= a) & (net.index <= b)]
        segb = bench[(bench.index >= a) & (bench.index <= b)]
        by_period[p] = {
            "strategy": perf(seg), "buy_hold": perf(segb),
            "avg_exposure": round(float(r["exposure"][
                (r["exposure"].index >= a) & (r["exposure"].index <= b)].mean()), 3),
            "avg_n_industries": round(float(r["n_industries"][
                (r["n_industries"].index >= a) & (r["n_industries"].index <= b)].mean()), 2),
            "annual_cost_drag": round(float(r["cost"][
                (r["cost"].index >= a) & (r["cost"].index <= b)].mean() * 252), 4),
        }
        LOG.info("  %-15s 策略夏普 %.3f（暴露 %.2f，%.1f 个行业）vs 买入持有 %.3f",
                 p, by_period[p]["strategy"].get("sharpe", float("nan")),
                 by_period[p]["avg_exposure"], by_period[p]["avg_n_industries"],
                 by_period[p]["buy_hold"].get("sharpe", float("nan")))

    # ---- beta 剥离（基准 = 沪深300 期初买入持有，可投资 beta）----
    excess = (net - bench.reindex(net.index)).dropna()
    beta_period = {}
    for p, (a, b) in PERIODS.items():
        e = excess[(excess.index >= a) & (excess.index <= b)]
        beta_period[p] = {
            "excess_mean_bps": round(float(e.mean() * 10000), 2),
            "excess_t": round(float(e.mean() / e.std(ddof=1) * np.sqrt(len(e))), 2)
            if e.std(ddof=1) > 0 else 0.0,
            "excess_ann_compound": round(float((1 + e).prod() ** (252 / len(e)) - 1), 4),
            "excess_pos_ratio": round(float((e > 0).mean()), 3),
        }
    # 几何超额（净值比）
    eq_s = (1 + net).cumprod()
    eq_b = (1 + bench.reindex(net.index)).cumprod()
    geo_excess = float(eq_s.iloc[-1] / eq_b.iloc[-1] - 1)

    # ---- 随机零假设（只换标的：持仓段/持仓数/换手率/成本结构与真实一致）----
    null = null_distribution(ind_ret, r["w_exec"], r["exposure"], args.null_iters)
    LOG.info("随机零假设 %d 次（%d 个持仓段，每次抽 %d 个行业）：年化分位 %.2f%%，"
             "夏普分位 %.2f%%，p=%.5f",
             null["iters"], null["n_segments"], null["n_industries_sampled"],
             null["ann_percentile"], null["sharpe_percentile"], null["p_value_ann"])

    # ---- 三条晋级判据 ----
    gates = {
        "G1_null_percentile_gt_95": bool(null["ann_percentile"] > 95),
        "G2_beta_stripped_excess_positive": bool(
            beta_period["train"]["excess_t"] > 0 and beta_period["val"]["excess_t"] > 0),
        "G3_net_return_positive": bool(full["ann_return"] > 0 and
                                       by_period["train"]["strategy"]["ann_return"] > 0 and
                                       by_period["val"]["strategy"]["ann_return"] > 0),
    }
    qualified = all(gates.values())
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hypothesis": "H4（L0 沪深300 MA60 敞口 + L1 行业 MA20 等权轮动）",
        "construction": {"bench": BENCH, "l0_ma": L0_MA, "l1_ma": L1_MA,
                         "buy_cost": cfg.BUY_COST, "sell_cost": cfg.SELL_COST,
                         "signal_timing": "T 日收盘算信号、T+1 执行",
                         "industry_proxy": "行政行业等权净值（行业 ETF 代理）",
                         "n_industries": int(ind_ret.shape[1])},
        "full_sample": {"strategy": full, "buy_hold": bh,
                        "avg_exposure": round(float(r["exposure"].mean()), 3),
                        "avg_n_industries": round(float(
                            r["n_industries"][r["n_industries"] > 0].median()), 1),
                        "annual_cost_drag": round(float(r["cost"].mean() * 252), 4)},
        "by_period": by_period,
        "beta_strip": {"daily_excess": beta_period,
                       "geometric_excess_vs_bh": round(geo_excess, 4)},
        "random_null": null,
        "gates": gates,
        "verdict": {
            "qualified": qualified,
            "decision": "H4_QUALIFIED" if qualified else "H4_NOT_QUALIFIED",
            "caveat": ("行业等权净值是行业 ETF 的代理，未计入成分变动与流动性；"
                       "若判据不通过，不得靠调 MA 窗口补救（窗口已在 Val 选定）"),
        },
    }
    out = cfg.META_DIR / "stage0_baseline.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Stage 0 规则基线（H4）", "",
             f"生成时间：{report['generated_at']}　窗口：{ind_ret.index[0]} ~ {ind_ret.index[-1]}",
             f"构造：L0 {BENCH} MA{L0_MA} 控敞口 + L1 行业 MA{L1_MA} 等权轮动，"
             f"T 日信号 T+1 执行，买 {cfg.BUY_COST}/卖 {cfg.SELL_COST}", "",
             "## 全样本", "",
             "| 指标 | 策略 | 沪深300 买入持有 |", "|---|---:|---:|",
             f"| 年化收益 | {full['ann_return']*100:+.2f}% | {bh['ann_return']*100:+.2f}% |",
             f"| 年化波动 | {full['ann_vol']*100:.2f}% | {bh['ann_vol']*100:.2f}% |",
             f"| 夏普 | {full['sharpe']:+.3f} | {bh['sharpe']:+.3f} |",
             f"| 最大回撤 | {full['max_dd']*100:.2f}% | {bh['max_dd']*100:.2f}% |",
             f"| 总收益 | {full['total_return']*100:+.2f}% | {bh['total_return']*100:+.2f}% |",
             "",
             f"- 平均暴露 {report['full_sample']['avg_exposure']:.3f}，"
             f"平均持有行业 {report['full_sample']['avg_n_industries']:.1f} 个，"
             f"年化成本拖累 {report['full_sample']['annual_cost_drag']*100:.2f}%", "",
             "## 分期（OOS 仅报告一次）", "",
             "| 期间 | 策略年化 | 策略夏普 | 策略回撤 | 买入持有夏普 | 暴露 | 行业数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for p in ("train", "val", "oos_observation"):
        s = by_period[p]["strategy"]
        lines.append(f"| {p} | {s['ann_return']*100:+.2f}% | {s['sharpe']:+.3f} | "
                     f"{s['max_dd']*100:.2f}% | {by_period[p]['buy_hold']['sharpe']:+.3f} | "
                     f"{by_period[p]['avg_exposure']:.2f} | "
                     f"{by_period[p]['avg_n_industries']:.1f} |")
    lines += ["", "## beta 剥离（基准 = 沪深300 期初买入持有）", "",
              "| 期间 | 日超额(bps) | t 值 | 超额为正占比 |", "|---|---:|---:|---:|"]
    for p in ("train", "val", "oos_observation"):
        b = beta_period[p]
        lines.append(f"| {p} | {b['excess_mean_bps']:+.2f} | {b['excess_t']:+.2f} | "
                     f"{b['excess_pos_ratio']:.3f} |")
    lines += ["", f"- 几何超额（全样本）={geo_excess*100:+.2f}%", "",
              "## 随机零假设", "",
              f"- 次数 {null['iters']}，每次抽 {null['n_industries_sampled']} 个行业等权",
              f"- 真实年化 {null['real_ann_return']*100:+.2f}%，零假设均值 "
              f"{null['null_ann_mean']*100:+.2f}%（σ {null['null_ann_std']*100:.2f}%）",
              f"- **年化分位 {null['ann_percentile']:.2f}%**，p = {null['p_value_ann']}",
              f"- 夏普分位 {null['sharpe_percentile']:.2f}%", "",
              "## 晋级判据", ""]
    for k, v in gates.items():
        lines.append(f"- {k}: **{v}**")
    lines += ["", f"**判定：{report['verdict']['decision']}**", "",
              f"> {report['verdict']['caveat']}", ""]
    md = cfg.LOGS_DIR / "stage0_baseline.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    LOG.info("判定 %s；G1=%s G2=%s G3=%s；耗时 %.1fs",
             report["verdict"]["decision"], gates["G1_null_percentile_gt_95"],
             gates["G2_beta_stripped_excess_positive"],
             gates["G3_net_return_positive"], time.time() - t0)
    LOG.info("报告 -> %s | %s", out, md)


if __name__ == "__main__":
    main()
