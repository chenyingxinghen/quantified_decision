"""机制重审：把「个股反转」与「根基趋势延续」的四种解释逐一实测拆开。

背景：S0 第一族 A 的 9 个个股动量特征 IC 全负且高度显著，
判定 S0_A_MECHANISM_CONTRADICTED。但这可能只是**尺度/期限/条件/头部**
错配，而非根基本身错误。本脚本在看数据前固定四项检验与判据：

  T1 期限差异：ret_5/20/60 对 fwd 5/10/20/60 的 IC。
      判据：IC 随 horizon 增长由负转正 → 期限错配成立。
  T2 尺度差异：行业等权净值上的 ret_20 跨行业 IC。
      判据：行业级 IC > 0 且 |t|>3 → 根基在板块级成立，个股级不适用。
  T3 条件性延续：定义「趋势启动」= nav 上穿 MA20 且 ret_20>0，
      比较启动组 vs 非启动组的 fwd5/fwd20 均值。
      判据：启动组 fwd20 显著高于非启动组 → 「确认后延续」成立。
  T4 头部悖论：按 ret_20 每日截面取 Top5 / Top20 / Top1% / Top20%，
      算相对全市场等权的 fwd5 超额。
      判据：Top5 超额 > 0 → IC 悖论成立，全局负 IC 不代表 K=5 头部反向。

边界
----
* 只读实测，不训练模型、不选参数；前瞻收益仅作评价。
* OOS（2025-26）仅报告，不参与任何判据选择。
* 不事后修改定义或判据；若结果不支持，如实记录。

用法： python scripts/pipeline/07_mechanism_review.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("mech", "mechanism_review.log")
HORIZONS = (5, 10, 20, 60)
SIGNALS = ("ret_5", "ret_20", "ret_60")
PERIODS = {"train": ("2009-01-01", "2022-12-31"),
           "val": ("2023-01-01", "2024-12-31"),
           "oos_observation": ("2025-01-01", "2026-12-31")}


# ---------------------------------------------------------------- 工具
def daily_ic(sub: pd.DataFrame, sig: str, fwd: str) -> pd.Series:
    """按日截面 Spearman IC，向量化。"""
    s = sub[["date", sig, fwd]].dropna()
    if s.empty:
        return pd.Series(dtype=float)
    g = s.groupby("date", sort=False)
    x = g[sig].rank().to_numpy(dtype=float)
    y = g[fwd].rank().to_numpy(dtype=float)
    n = g[sig].transform("size").to_numpy(dtype=float)
    t = pd.DataFrame({"date": s["date"].to_numpy(), "x": x, "y": y,
                      "xy": x * y, "xx": x * x, "yy": y * y, "n": n})
    a = t.groupby("date", sort=True).agg(
        sxy=("xy", "sum"), sxx=("xx", "sum"), syy=("yy", "sum"), n=("n", "first"))
    mx = my = (a.n + 1) / 2
    cov = a.sxy / a.n - mx * my
    vx = a.sxx / a.n - mx ** 2
    vy = a.syy / a.n - my ** 2
    return (cov / np.sqrt((vx * vy).clip(lower=1e-12))).dropna()


def summarize(ic: pd.Series) -> dict:
    if len(ic) < 30:
        return {"n": int(len(ic)), "insufficient": True}
    m, sd = float(ic.mean()), float(ic.std(ddof=1))
    t = m / sd * np.sqrt(len(ic)) if sd > 0 else 0.0
    return {"n": int(len(ic)), "mean": round(m, 5), "t": round(float(t), 2),
            "pos_ratio": round(float((ic > 0).mean()), 3),
            "p": float(2 * stats.norm.sf(abs(t)))}


def period_slice(ic: pd.Series, a: str, b: str) -> pd.Series:
    return ic[(ic.index >= a) & (ic.index <= b)]


# ---------------------------------------------------------------- 个股面板
def load_year(y: str) -> pd.DataFrame:
    f = pd.read_parquet(cfg.FEATURES_DIR / f"features_{y}.parquet",
                        columns=["code", "date", "is_tradable", *SIGNALS])
    c = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                        columns=["code", "date", "nav", "pctChg", "industry_name"])
    df = f.merge(c[["code", "date", "nav", "pctChg", "industry_name"]],
                 on=["code", "date"], how="left", validate="one_to_one")

    # 下一年 warmup（算最长 60 日前瞻）
    ny = str(int(y) + 1)
    p = cfg.CLEAN_DIR / f"daily_{ny}.parquet"
    base = df[["code", "date", "nav"]].copy()
    if p.exists():
        nxt = pd.read_parquet(p, columns=["code", "date", "nav"])
        d65 = sorted(nxt["date"].unique())[:70]
        base = pd.concat([base, nxt[nxt["date"].isin(d65)]], ignore_index=True)
    base = base.sort_values(["code", "date"], kind="stable")
    for h in HORIZONS:
        base[f"fwd{h}"] = base.groupby("code", sort=False)["nav"].shift(-h) / base["nav"] - 1.0
    base = base[base["date"].str[:4] == y][["code", "date", *[f"fwd{h}" for h in HORIZONS]]]
    # features 按 (code,date) 排序，base 同样，直接按键 merge 更稳
    df = df.merge(base, on=["code", "date"], how="left", validate="one_to_one")
    return df[(df["is_tradable"] == 1)].reset_index(drop=True)


def main():
    t0 = time.time()
    years = sorted(f.stem.split("_")[1]
                   for f in cfg.FEATURES_DIR.glob("features_*.parquet"))
    LOG.info("机制重审开始：%d 年，4 项预注册检验", len(years))

    ic_parts = {(s, h): [] for s in SIGNALS for h in HORIZONS}
    start_parts, nonstart_parts = [], []
    top_parts = {k: [] for k in ("top5", "top20", "top1pct", "top20pct", "all")}
    rows_total = 0

    for y in years:
        t = time.time()
        df = load_year(y)
        rows_total += len(df)

        # ---- T1: 期限 ----
        for s in SIGNALS:
            for h in HORIZONS:
                ic_parts[(s, h)].append(daily_ic(df, s, f"fwd{h}").rename(y))

        # ---- T3: 趋势启动条件（定义预注册，不随结果调整）----
        g = df.groupby("code", sort=False)
        ma20 = g["nav"].transform(lambda x: x.rolling(20, min_periods=20).mean())
        above = df["nav"] > ma20
        # pandas 3.0: bool Series 的 groupby.shift 返回 object dtype，
        # 直接 ~ 会做按位取反产生 truthy 整数 → 必须先转回 bool
        prev_above = above.groupby(df["code"], sort=False).shift(1) \
                          .fillna(False).astype(bool)
        cross_above = above & ~prev_above
        start = cross_above & (df["ret_20"] > 0)
        for flag, bucket in ((start, start_parts), (~start, nonstart_parts)):
            s = df[flag]
            if len(s):
                bucket.append(pd.DataFrame({
                    "date": s["date"], "fwd5": s["fwd5"], "fwd20": s["fwd20"]}))
        n_start = int(start.sum())

        # ---- T4: 头部（按 ret_20 截面分位）----
        d = df[["date", "ret_20", "fwd5"]].dropna()
        pct = d.groupby("date", sort=False)["ret_20"].rank(pct=True)
        n_by_date = d.groupby("date", sort=False)["ret_20"].transform("size")
        for name, mask in {
            "top5": pct >= 1 - 5 / n_by_date,
            "top20": pct >= 1 - 20 / n_by_date,
            "top1pct": pct >= 0.99,
            "top20pct": pct >= 0.80,
        }.items():
            top_parts[name].append(pd.DataFrame({
                "date": d["date"][mask], "fwd5": d["fwd5"][mask],
                "all_fwd5": d.groupby("date", sort=False)["fwd5"].transform("mean")[mask]}))
        top_parts["all"].append(pd.DataFrame({
            "date": d["date"], "fwd5": d["fwd5"]}))

        LOG.info("  %s: %7d 行，启动信号 %5d 个 (%.2f%%)，耗时 %.1fs",
                 y, len(df), n_start, n_start / len(df) * 100, time.time() - t)

    # ---- T1 结果 ----
    t1 = {}
    for s in SIGNALS:
        t1[s] = {}
        for h in HORIZONS:
            ic = pd.concat(ic_parts[(s, h)]).sort_index()
            d = summarize(ic)
            d["by_period"] = {p: summarize(period_slice(ic, a, b))["mean"]
                              for p, (a, b) in PERIODS.items()}
            t1[s][f"fwd{h}"] = d
    t1_verdict = {
        "criterion": "IC 随 horizon 增长由负转正 → 期限错配成立",
        "observed": {s: [t1[s][f"fwd{h}"]["mean"] for h in HORIZONS] for s in SIGNALS},
    }
    t1_verdict["supported"] = any(
        v[0] < 0 and v[-1] > 0 for v in t1_verdict["observed"].values())

    # ---- T2: 行业级动量（独立算一次全历史，数据量小）----
    ind_rows = []
    for f in sorted(cfg.CLEAN_DIR.glob("daily_*.parquet")):
        c = pd.read_parquet(f, columns=["date", "pctChg", "industry_name", "is_tradable"])
        c = c[c["is_tradable"] == 1]
        g = c.groupby(["date", "industry_name"], sort=False)["pctChg"].mean() / 100.0
        ind_rows.append(g)
    ind_ret = pd.concat(ind_rows).sort_index()
    ind_nav = (1.0 + ind_ret).groupby(level="industry_name", sort=False).cumprod()
    wide = ind_nav.unstack("industry_name").sort_index()
    ind_mom = wide / wide.shift(20) - 1.0
    ind_fwd = {h: wide.shift(-h) / wide - 1.0 for h in (5, 20)}
    t2 = {}
    for h in (5, 20):
        x = ind_mom.stack().rename("sig")
        y = ind_fwd[h].stack().rename("fwd")
        z = pd.concat([x, y], axis=1).dropna()
        z = z.reset_index()
        z.columns = ["date", "industry", "sig", "fwd"]
        ic = daily_ic(z, "sig", "fwd")
        t2[f"fwd{h}"] = summarize(ic)
        t2[f"fwd{h}"]["by_period"] = {
            p: summarize(period_slice(ic, a, b))["mean"] for p, (a, b) in PERIODS.items()}
    t2_verdict = {
        "criterion": "行业级 ret_20 IC > 0 且 |t|>3 → 根基在板块级成立",
        "observed": {h: [t2[h]["mean"], t2[h]["t"]] for h in t2},
        "supported": any(t2[h]["mean"] > 0 and abs(t2[h]["t"]) > 3 for h in t2),
    }

    # ---- T3 结果 ----
    def group_stat(parts, label):
        a = pd.concat(parts, ignore_index=True)
        out = {}
        for h in (5, 20):
            s = a[f"fwd{h}"].dropna()
            out[f"fwd{h}"] = {
                "n": int(len(s)), "mean": round(float(s.mean()), 6),
                "t_vs_zero": round(float(s.mean() / s.std(ddof=1) * np.sqrt(len(s))), 2),
            }
        return out
    st, ns = group_stat(start_parts, "start"), group_stat(nonstart_parts, "nonstart")
    t3 = {"start": st, "nonstart": ns,
          "diff_fwd20": round(st["fwd20"]["mean"] - ns["fwd20"]["mean"], 6)}
    t3_verdict = {
        "criterion": "启动组 fwd20 均值显著高于非启动组 → 条件性延续成立",
        "observed": {"start_fwd20": st["fwd20"]["mean"],
                     "nonstart_fwd20": ns["fwd20"]["mean"],
                     "diff": t3["diff_fwd20"]},
        "supported": t3["diff_fwd20"] > 0 and st["fwd20"]["t_vs_zero"] > 3,
    }

    # ---- T4 结果 ----
    t4 = {}
    for name in ("top5", "top20", "top1pct", "top20pct", "all"):
        a = pd.concat(top_parts[name], ignore_index=True).dropna()
        excess = a["fwd5"] - a["all_fwd5"] if "all_fwd5" in a else a["fwd5"] * 0.0
        t4[name] = {"n": int(len(a)), "fwd5_mean": round(float(a["fwd5"].mean()), 6),
                    "excess_mean": round(float(excess.mean()), 6),
                    "excess_t": round(float(excess.mean() / excess.std(ddof=1) *
                                            np.sqrt(len(excess))), 2) if excess.std(ddof=1) > 0 else 0.0,
                    "excess_pos_ratio": round(float((excess > 0).mean()), 4)}
    t4_verdict = {
        "criterion": "Top5 组合 fwd5 相对全市场超额 > 0 → IC 悖论成立（头部与全局背离）",
        "observed": {k: [t4[k]["excess_mean"], t4[k]["excess_t"]]
                     for k in ("top5", "top20", "top1pct", "top20pct")},
        "supported": t4["top5"]["excess_mean"] > 0,
    }

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scope": {"years": years, "rows": int(rows_total),
                  "note": "4 项检验与判据在看数据前固定；OOS 仅观察不参与选择"},
        "T1_horizon": {"result": t1, "verdict": t1_verdict},
        "T2_industry_scale": {"result": t2, "verdict": t2_verdict},
        "T3_trend_start": {"result": t3, "verdict": t3_verdict},
        "T4_topk_paradox": {"result": t4, "verdict": t4_verdict},
        "summary": {
            "期限差异成立": t1_verdict["supported"],
            "尺度差异成立": t2_verdict["supported"],
            "条件性延续成立": t3_verdict["supported"],
            "头部悖论成立": t4_verdict["supported"],
        },
    }
    out = cfg.META_DIR / "mechanism_review.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 人可读
    lines = ["# 根基机制重审：四项预注册检验", "",
             f"生成时间：{report['generated_at']}　样本：{rows_total:,} 行 / {len(years)} 年", "",
             "> 检验与判据在看数据前固定；OOS 仅作观察，不参与选择。", ""]
    lines += ["## T1 期限差异", "",
              "| 信号 | fwd5 IC | fwd10 | fwd20 | fwd60 |", "|---|---:|---:|---:|---:|"]
    for s in SIGNALS:
        lines.append(f"| `{s}` | " + " | ".join(
            f"{t1[s][f'fwd{h}']['mean']:+.5f}" for h in HORIZONS) + " |")
    lines += ["", f"- 判据：{t1_verdict['criterion']}",
              f"- 结论：**{'成立' if t1_verdict['supported'] else '不成立'}**", "",
              "## T2 尺度差异（行业等权净值）", "",
              "| 前瞻 | IC 均值 | t 值 | Train | Val | OOS(观察) |", "|---|---:|---:|---:|---:|---:|"]
    for h in (5, 20):
        r = t2[f"fwd{h}"]
        lines.append(f"| fwd{h} | {r['mean']:+.5f} | {r['t']:+.2f} | "
                     f"{r['by_period']['train']:+.5f} | {r['by_period']['val']:+.5f} | "
                     f"{r['by_period']['oos_observation']:+.5f} |")
    lines += ["", f"- 判据：{t2_verdict['criterion']}",
              f"- 结论：**{'成立' if t2_verdict['supported'] else '不成立'}**", "",
              "## T3 条件性延续（nav 上穿 MA20 且 ret_20>0）", "",
              "| 分组 | fwd5 均值 | fwd20 均值 | fwd20 t 值 |", "|---|---:|---:|---:|"]
    for k, v in (("启动组", st), ("非启动组", ns)):
        lines.append(f"| {k} | {v['fwd5']['mean']*100:+.3f}% | "
                     f"{v['fwd20']['mean']*100:+.3f}% | {v['fwd20']['t_vs_zero']:+.2f} |")
    lines += ["", f"- 差值 fwd20 = {t3['diff_fwd20']*100:+.3f}pp",
              f"- 判据：{t3_verdict['criterion']}",
              f"- 结论：**{'成立' if t3_verdict['supported'] else '不成立'}**", "",
              "## T4 头部悖论（K=5 专项）", "",
              "| 组合 | 样本 | fwd5 均值 | 相对全市场超额 | 超额 t 值 | 为正占比 |",
              "|---|---:|---:|---:|---:|---:|"]
    for k in ("top5", "top20", "top1pct", "top20pct", "all"):
        v = t4[k]
        lines.append(f"| {k} | {v['n']:,} | {v['fwd5_mean']*100:+.3f}% | "
                     f"{v['excess_mean']*100:+.3f}% | {v['excess_t']:+.2f} | "
                     f"{v['excess_pos_ratio']:.3f} |")
    lines += ["", f"- 判据：{t4_verdict['criterion']}",
              f"- 结论：**{'成立' if t4_verdict['supported'] else '不成立'}**", "",
              "## 汇总", ""]
    for k, v in report["summary"].items():
        lines.append(f"- {k}: **{'成立' if v else '不成立'}**")
    md = cfg.LOGS_DIR / "mechanism_review.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    LOG.info("完成：T1=%s T2=%s T3=%s T4=%s，耗时 %.1fs",
             report["summary"]["期限差异成立"], report["summary"]["尺度差异成立"],
             report["summary"]["条件性延续成立"], report["summary"]["头部悖论成立"],
             time.time() - t0)
    LOG.info("报告 -> %s | %s", out, md)


if __name__ == "__main__":
    main()
