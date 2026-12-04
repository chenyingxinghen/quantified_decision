"""Stage 0 基线 H4b：仅 L0 时序择时（裁剪掉被证伪的 L1 行业轮动）。

裁剪依据（只用 Val，OOS 未参与决策）
------------------------------------
H4（L0+L1）在 `10_stage0_baseline.py` 中判定 NOT_QUALIFIED。归因分解显示：
    L0 only  夏普：Train 0.217 / Val 0.298→(单看 L0) 0.839 / OOS 0.468   ← 稳定有效
    L1 only  夏普：Train 0.511 / Val −0.383 / OOS 0.002                  ← Val 起失效
L1（行业 MA20 轮动）在 Val 上被证伪，且它把 OOS 拖累至 0。按 §8.3 闭环"训练诊断"
先做组件归因、再决定保留哪些，是规定流程；裁剪发生在 Val 上，OOS 不参与决策。

H4b 构造（看数据前写死）
------------------------
标的：沪深300（sh.000300）。信号：nav > MA60 → 持仓 100%，否则空仓（T 日信号 T+1 执行）。
无 L1、无截面排序、无其他参数。成本：买 0.0008 / 卖 0.0013，段切换时全额计费。

晋级判据（同 §12 H4，三条同时满足）
----------------------------------
1. 随机零假设分位 > 95%：保持真实持仓段（持仓/空仓的起止时点）**只换标的**
   ——每次随机抽 m 只股票等权，m 固定为 50；≥10000 次。
2. beta 剥离后仍有显著正超额：基准 = 沪深300 期初买入持有；Train 与 Val 的日超额 t 均 > 0。
3. 成本后净值为正：全样本、Train、Val 三段年化均 > 0。

三段报告：Train 2009-2022 / Val 2023-2024 / OOS 2025-2026（OOS 只报一次）。

用法： python scripts/pipeline/11_stage0_l0_only.py [--null-iters 10000]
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

LOG = common.get_logger("stage0b", "stage0_l0_only.log")
BENCH = "sh.000300"
L0_MA = 60
NULL_POOL = 50
PERIODS = {"train": ("2009-01-01", "2022-12-31"),
           "val": ("2023-01-01", "2024-12-31"),
           "oos_observation": ("2025-01-01", "2026-12-31")}


def load_bench() -> pd.Series:
    con = common.ro_connect("daily")
    try:
        b = pd.read_sql(f"SELECT date, pctChg FROM index_daily WHERE code='{BENCH}'", con)
    finally:
        con.close()
    b["pctChg"] = pd.to_numeric(b["pctChg"], errors="coerce")
    return b.set_index("date")["pctChg"].div(100.0).sort_index().dropna()


def load_stock_matrix() -> tuple[np.ndarray, list[str], list[str]]:
    """构造（日期 × 个股）日收益矩阵。分年读入，避免一次性 pivot 1500 万行。"""
    codes: list[str] = []
    frames = []
    for f in sorted(cfg.CLEAN_DIR.glob("daily_*.parquet")):
        d = pd.read_parquet(f, columns=["date", "code", "pctChg", "is_tradable"])
        d = d[d["is_tradable"] == 1]
        piv = d.pivot_table(index="date", columns="code", values="pctChg",
                            aggfunc="mean")
        frames.append(piv)
        codes.extend(piv.columns.tolist())
    all_codes = sorted(set(codes))
    mats = [fr.reindex(columns=all_codes).fillna(0.0).to_numpy(dtype=float) / 100.0
            for fr in frames]
    dates: list[str] = []
    for fr in frames:
        dates.extend(fr.index.tolist())
    M = np.vstack(mats)
    LOG.info("股票收益矩阵 %d 日 × %d 股", M.shape[0], M.shape[1])
    return M, all_codes, dates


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
            "max_dd": round(dd, 4), "total_return": round(float(eq.iloc[-1] - 1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--null-iters", type=int, default=10000)
    args = ap.parse_args()
    t0 = time.time()

    bench = load_bench()
    # 与个股面板同一时间范围（Stage 0 各部分口径一致）
    cal = set(pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                              columns=["date"])["date"].tolist())
    bench = bench[[d in cal for d in bench.index]]
    LOG.info("基准序列 %d 日（%s ~ %s）", len(bench), bench.index[0], bench.index[-1])
    bnav = (1.0 + bench).cumprod()
    expo = (bnav > bnav.rolling(L0_MA, min_periods=L0_MA).mean()).astype(float) \
        .shift(1).fillna(0.0)
    # 段切换计费
    d = expo.diff().fillna(expo)
    cost = d.clip(lower=0) * cfg.BUY_COST + (-d.clip(upper=0)) * cfg.SELL_COST
    net = (expo * bench - cost).rename("net")
    gross = (expo * bench).rename("gross")

    full = perf(net)
    bh = perf(bench)
    LOG.info("H4b 全样本：年化 %.2f%% 夏普 %.3f 回撤 %.2f%% | 买入持有 年化 %.2f%% 夏普 %.3f 回撤 %.2f%%",
             full["ann_return"] * 100, full["sharpe"], full["max_dd"] * 100,
             bh["ann_return"] * 100, bh["sharpe"], bh["max_dd"] * 100)

    by_period = {}
    for p, (a, b) in PERIODS.items():
        seg = net[(net.index >= a) & (net.index <= b)]
        segb = bench[(bench.index >= a) & (bench.index <= b)]
        by_period[p] = {
            "strategy": perf(seg), "buy_hold": perf(segb),
            "avg_exposure": round(float(expo[(expo.index >= a) & (expo.index <= b)].mean()), 3),
            "n_switches": int((d[(d.index >= a) & (d.index <= b)] != 0).sum()),
        }
        LOG.info("  %-15s 夏普 %.3f 回撤 %.2f%% 暴露 %.3f 切换 %d 次",
                 p, by_period[p]["strategy"].get("sharpe", float("nan")),
                 by_period[p]["strategy"].get("max_dd", float("nan")) * 100,
                 by_period[p]["avg_exposure"], by_period[p]["n_switches"])

    # ---- beta 剥离（基准 = 沪深300 期初买入持有）----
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
    eq_s = (1 + net).cumprod()
    eq_b = (1 + bench.reindex(net.index)).cumprod()
    geo = float(eq_s.iloc[-1] / eq_b.iloc[-1] - 1)

    # ---- 随机零假设：只换标的，保持真实持仓段 ----
    LOG.info("构造股票收益矩阵用于零假设 ...")
    M, all_codes, dates = load_stock_matrix()
    date_index = {d: i for i, d in enumerate(dates)}
    pos = np.array([date_index[d] for d in net.index])
    expo_v = expo.to_numpy()
    bnav_v = bnav.reindex(net.index).to_numpy()
    bench_v = bench.reindex(net.index).to_numpy()
    # 真实持仓段（expo 的 0/1 变化点）
    seg_id = (expo_v != np.roll(expo_v, 1)).cumsum()
    segs = [(np.flatnonzero(seg_id == s)) for s in np.unique(seg_id)]
    hold_segs = [s for s in segs if expo_v[s[0]] > 0]
    LOG.info("真实持仓段 %d 个（总段 %d），零假设每次抽 %d 只股票",
             len(hold_segs), len(segs), NULL_POOL)

    def evaluate(pick_idx: np.ndarray | None) -> tuple[float, float]:
        """给定股票池（None 表示真实标的=沪深300）计算年化与夏普。"""
        if pick_idx is None:
            r = expo_v * bench_v
            c = cost.reindex(net.index).to_numpy()
            netv = r - c
        else:
            R = M[pos[:, None], pick_idx[None, :]].mean(axis=1)
            c = np.zeros(len(expo_v))
            for s in segs:
                if len(s) == 0:
                    continue
                prev = expo_v[s[0] - 1] if s[0] > 0 else 0.0
                cur = expo_v[s[0]]
                if cur != prev:
                    c[s[0]] = (cfg.BUY_COST if cur > prev else cfg.SELL_COST)
            netv = expo_v * R - c
        eq = np.cumprod(1 + netv)
        ann = float(eq[-1] ** (252 / len(netv)) - 1)
        sd = float(netv.std(ddof=1))
        sh = float(netv.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
        return ann, sh

    ann_real, sh_real = evaluate(None)
    rng = np.random.default_rng(42)
    stats_ann = np.empty(args.null_iters)
    stats_sh = np.empty(args.null_iters)
    for i in range(args.null_iters):
        pick = rng.choice(M.shape[1], size=NULL_POOL, replace=False)
        stats_ann[i], stats_sh[i] = evaluate(pick)
    null = {
        "iters": int(args.null_iters), "pool_size": NULL_POOL,
        "method": "只换标的：保持真实持仓段（沪深300 持仓/空仓起止时点）与成本结构",
        "real_ann_return": round(ann_real, 4),
        "null_ann_mean": round(float(stats_ann.mean()), 4),
        "null_ann_std": round(float(stats_ann.std(ddof=1)), 4),
        "ann_percentile": round(float((stats_ann < ann_real).mean() * 100), 2),
        "real_sharpe": round(sh_real, 3),
        "null_sharpe_mean": round(float(stats_sh.mean()), 3),
        "sharpe_percentile": round(float((stats_sh < sh_real).mean() * 100), 2),
        "p_value_ann": round(float((stats_ann >= ann_real).mean()), 5),
    }
    LOG.info("零假设 %d 次：年化分位 %.2f%%（真实 %.2f%% vs 零假设均值 %.2f%%），p=%.5f",
             null["iters"], null["ann_percentile"], null["real_ann_return"] * 100,
             null["null_ann_mean"] * 100, null["p_value_ann"])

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
        "hypothesis": "H4b（L0 沪深300 MA60 择时，裁剪掉被 Val 证伪的 L1 行业轮动）",
        "clipping_basis": "L1 only 在 Val 夏普 -0.383；裁剪只看 Val，OOS 未参与决策",
        "construction": {"bench": BENCH, "l0_ma": L0_MA,
                         "buy_cost": cfg.BUY_COST, "sell_cost": cfg.SELL_COST,
                         "signal_timing": "T 日收盘算信号、T+1 执行",
                         "null_pool": NULL_POOL},
        "full_sample": {"strategy": full, "buy_hold": bh,
                        "avg_exposure": round(float(expo.mean()), 3),
                        "annual_cost_drag": round(float(cost.mean() * 252), 4),
                        "n_switches": int((d != 0).sum())},
        "by_period": by_period,
        "beta_strip": {"daily_excess": beta_period,
                       "geometric_excess_vs_bh": round(geo, 4)},
        "random_null": null,
        "gates": gates,
        "verdict": {"qualified": qualified,
                    "decision": "H4B_QUALIFIED" if qualified else "H4B_NOT_QUALIFIED"},
    }
    out = cfg.META_DIR / "stage0_l0_only.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Stage 0 基线 H4b：仅 L0 时序择时", "",
             f"生成时间：{report['generated_at']}　构造：{BENCH} MA{L0_MA}，"
             f"T 日信号 T+1 执行，买 {cfg.BUY_COST}/卖 {cfg.SELL_COST}", "",
             f"> 裁剪依据：{report['clipping_basis']}", "",
             "## 全样本", "",
             "| 指标 | 策略 | 沪深300 买入持有 |", "|---|---:|---:|",
             f"| 年化收益 | {full['ann_return']*100:+.2f}% | {bh['ann_return']*100:+.2f}% |",
             f"| 年化波动 | {full['ann_vol']*100:.2f}% | {bh['ann_vol']*100:.2f}% |",
             f"| 夏普 | {full['sharpe']:+.3f} | {bh['sharpe']:+.3f} |",
             f"| 最大回撤 | {full['max_dd']*100:.2f}% | {bh['max_dd']*100:.2f}% |",
             f"| 总收益 | {full['total_return']*100:+.2f}% | {bh['total_return']*100:+.2f}% |",
             "",
             f"- 平均暴露 {report['full_sample']['avg_exposure']:.3f}，"
             f"切换 {report['full_sample']['n_switches']} 次，"
             f"年化成本 {report['full_sample']['annual_cost_drag']*100:.2f}%", "",
             "## 分期（OOS 仅报告一次）", "",
             "| 期间 | 策略年化 | 策略夏普 | 策略回撤 | 买入持有夏普 | 暴露 |", "|---|---:|---:|---:|---:|---:|"]
    for p in ("train", "val", "oos_observation"):
        s = by_period[p]["strategy"]
        lines.append(f"| {p} | {s['ann_return']*100:+.2f}% | {s['sharpe']:+.3f} | "
                     f"{s['max_dd']*100:.2f}% | {by_period[p]['buy_hold']['sharpe']:+.3f} | "
                     f"{by_period[p]['avg_exposure']:.2f} |")
    lines += ["", "## beta 剥离（基准 = 沪深300 期初买入持有）", "",
              "| 期间 | 日超额(bps) | t 值 | 超额为正占比 |", "|---|---:|---:|---:|"]
    for p in ("train", "val", "oos_observation"):
        bb = beta_period[p]
        lines.append(f"| {p} | {bb['excess_mean_bps']:+.2f} | {bb['excess_t']:+.2f} | "
                     f"{bb['excess_pos_ratio']:.3f} |")
    lines += ["", f"- 几何超额（全样本）={geo*100:+.2f}%", "",
              "## 随机零假设（只换标的）", "",
              f"- 次数 {null['iters']}，每次抽 {null['pool_size']} 只股票等权",
              f"- 真实年化 {null['real_ann_return']*100:+.2f}%，零假设均值 "
              f"{null['null_ann_mean']*100:+.2f}%（σ {null['null_ann_std']*100:.2f}%）",
              f"- **年化分位 {null['ann_percentile']:.2f}%**，p = {null['p_value_ann']}",
              f"- 夏普分位 {null['sharpe_percentile']:.2f}%", "",
              "## 晋级判据", ""]
    for k, v in gates.items():
        lines.append(f"- {k}: **{v}**")
    lines += ["", f"**判定：{report['verdict']['decision']}**", ""]
    md = cfg.LOGS_DIR / "stage0_l0_only.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    LOG.info("判定 %s；G1=%s G2=%s G3=%s；耗时 %.1fs",
             report["verdict"]["decision"], gates["G1_null_percentile_gt_95"],
             gates["G2_beta_stripped_excess_positive"],
             gates["G3_net_return_positive"], time.time() - t0)
    LOG.info("报告 -> %s | %s", out, md)


if __name__ == "__main__":
    main()
