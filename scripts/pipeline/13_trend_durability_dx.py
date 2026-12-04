"""A 族优化方向诊断：区分「可持续趋势」与「拥挤反转」。

动机（2026-12-03 用户判断）：
    动量信号等价于拥挤，预示反转，这是普遍情况。
    A 族优化方向不是"更好的动量"，而是"找到可持续趋势的特征"。

诊断设计（不改符号、不入库、纯探索）：
    把样本按动量 ret_20 分成 5 组（动量分组）。
    在每个动量组内，再按每个候选指标分 5 个分位，算各分位的 fwd5 / fwd20 收益。

    若某指标在**所有**动量组内单调且方向一致 → 它携带独立于动量的信息（可用候选）。
    若某指标只在高动量组内单调 → 它是条件有效（动量 × 指标的交互），属于 C1 递减消融的配对候选。
    若某指标在动量组内单调但整体不显著 → 死信号。

候选指标分两类：
    拥挤度代理（预期与反转同向）：异常换手、量能放大、涨停频次、行业 beta、波动率
    趋势质量代理（预期与可持续延续同向）：上涨日占比、趋势拟合优度、幅度/波动效率、缩量上涨、距高点距离

输出：
    data/_meta/trend_durability_dx.json
    logs/trend_durability_dx.md
    data/_meta/dx_conditional.parquet   （逐样本的指标与未来收益，供复算）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("dx", "trend_durability_dx.log")

# 拥挤度代理：值越大越"拥挤"
CROWDED = [
    "turn_ratio_5_20",      # 换手率 5日均值 / 20日均值
    "amt_ratio_5_20",       # 成交额 5日均值 / 20日均值
    "limitup_cnt60",        # 近60交易日涨停次数
    "beta_ind_60",          # 行业 beta（高=板块拥挤嫌疑）
    "resid_vol20",          # 残差波动率
    "turn_z60",             # 当日换手率 / 过去60日中位数
]
# 趋势质量代理：值越大越"趋势可持续"
QUALITY = [
    "up_ratio_20",          # 近20日上涨日占比
    "ret20_over_vol20",     # 20日收益 / (20日波动*sqrt20)：幅度效率
    "vol_ratio_20_60",      # 20日波动 / 60日波动：<1 表示缩量
    "amt_trend_20",         # 成交额 20日线性斜率（量能配合）
    "r2_20",                # 20日趋势拟合优度
    "dist_high20",          # 距20日高点距离（负值大=离高点远）
    "streak20",             # 连续上涨天数（封顶20）
]
ALL_METRICS = CROWDED + QUALITY

CANDIDATE_FEATS = ["ret_20", "r2_20", "dist_high20", "beta_ind_60", "resid_vol20"]

PERIODS = {
    "train": ("2009-03-30", "2022-12-31"),
    "val": ("2023-01-01", "2024-12-31"),
    "oos_observation": ("2025-01-01", "2026-12-31"),
}
HORIZONS = (5, 20)


def add_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """df 需按 (code,date) 升序、含 pctChg/turnover_rate/amount/is_limit_up/nav。"""
    g = df.groupby("code", sort=False)

    df["ret_1"] = df["pctChg"] / 100.0

    # ---- 拥挤度代理 ----
    tr5 = g["turnover_rate"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    tr20 = g["turnover_rate"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["turn_ratio_5_20"] = tr5 / tr20.replace(0, np.nan)
    am5 = g["amount"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    am20 = g["amount"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["amt_ratio_5_20"] = am5 / am20.replace(0, np.nan)
    df["limitup_cnt60"] = g["is_limit_up"].transform(
        lambda s: s.rolling(60, min_periods=20).sum())
    tr_med60 = g["turnover_rate"].transform(lambda s: s.rolling(60, min_periods=30).median())
    df["turn_z60"] = df["turnover_rate"] / tr_med60.replace(0, np.nan)

    # ---- 趋势质量代理 ----
    df["up_ratio_20"] = g["ret_1"].transform(
        lambda s: (s > 0).rolling(20, min_periods=20).mean())
    vol20 = g["ret_1"].transform(lambda s: s.rolling(20, min_periods=20).std(ddof=0))
    vol60 = g["ret_1"].transform(lambda s: s.rolling(60, min_periods=40).std(ddof=0))
    df["vol_ratio_20_60"] = vol20 / vol60.replace(0, np.nan)
    # 幅度效率：20日累计收益（用对数累加避免除法口径问题） / 波动
    logc = np.log1p(df["ret_1"].clip(lower=-0.5)).groupby(df["code"], sort=False).cumsum()
    d20 = logc.groupby(df["code"], sort=False).diff(20)
    df["ret20_over_vol20"] = d20 / (vol20.replace(0, np.nan) * np.sqrt(20))
    # 成交额 20 日线性斜率（相对水平，尺度不变）
    amt_ma20 = g["amount"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    t = np.arange(20, dtype=float)
    t_c = t - t.mean()
    denom = float((t_c ** 2).sum())
    def _slope(s: pd.Series) -> float:
        v = s.to_numpy(dtype=float)
        if np.isnan(v).any():
            return np.nan
        return float((t_c * v).sum() / denom)
    df["amt_trend_20"] = g["amount"].transform(
        lambda s: s.rolling(20, min_periods=20).apply(_slope, raw=False))
    df["amt_trend_20"] = df["amt_trend_20"] / amt_ma20.replace(0, np.nan)
    # 连续上涨天数
    up = (df["ret_1"] > 0).astype(int)
    grp = (df["code"] != df["code"].shift(1)).cumsum()
    run = up.groupby([grp, up]).cumsum()
    df["streak20"] = run.where(up == 1, 0).clip(upper=20)
    return df


def add_forward_returns(df: pd.DataFrame) -> pd.DataFrame:
    """用 pctChg 复利累加算 fwd5 / fwd20。

    fwd_h[t] = prod_{k=1..h} (1 + ret[t+k]) - 1，逐 code 前向，无未来信息泄漏到特征侧
    （这里只是构造**评价标签**，不作为梯度来源）。
    """
    for h in HORIZONS:
        prod = pd.Series(1.0, index=df.index)
        for k in range(1, h + 1):
            prod = prod * (1.0 + df.groupby("code", sort=False)["ret_1"].shift(-k))
        df[f"fwd_{h}"] = prod - 1.0
    return df


def conditional_table(df: pd.DataFrame, metric: str, mom_col: str = "ret_20") -> dict:
    """在每个动量组内按 metric 分位算 fwd 收益。"""
    out = {"metric": metric, "groups": {}}
    d = df[["date", mom_col, metric, "fwd_5", "fwd_20", "is_tradable"]].copy()
    d = d[d["is_tradable"] == 1]
    d = d.dropna(subset=[mom_col, metric])
    if d.empty:
        return out
    # 动量分组：全样本 ret_20 分位
    d["mom_g"] = d.groupby("date")[mom_col].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    # 组内 metric 分位
    d["m_g"] = d.groupby(["date", "mom_g"])[metric].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=False))
    for mg in sorted(d["mom_g"].unique()):
        sub = d[d["mom_g"] == mg]
        grp = {}
        for k in range(5):
            s5 = sub[sub["m_g"] == k]
            grp[k] = {
                "n": int(len(s5)),
                "fwd5": round(float(s5["fwd_5"].mean()), 6) if len(s5) else None,
                "fwd20": round(float(s5["fwd_20"].mean()), 6) if len(s5) else None,
                "fwd5_t": round(float(t_stat(s5["fwd_5"])), 3) if len(s5) > 30 else None,
                "fwd20_t": round(float(t_stat(s5["fwd_20"])), 3) if len(s5) > 30 else None,
            }
        # 单调性：5 分位 fwd 序列与 0..4 的 spearman
        seq5 = [grp[k]["fwd5"] for k in range(5)]
        seq20 = [grp[k]["fwd20"] for k in range(5)]
        out["groups"][f"mom_g{int(mg)}"] = {
            "n": int(len(sub)),
            "buckets": grp,
            "monotonic_fwd5": round(spearman(seq5), 3),
            "monotonic_fwd20": round(spearman(seq20), 3),
        }
    return out


def spearman(seq) -> float:
    s = pd.Series(seq).astype(float)
    if s.isna().any() or s.std() == 0:
        return 0.0
    return float(s.rank().corr(pd.Series(range(len(s)), dtype=float).rank()))


def t_stat(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 3 or x.std(ddof=1) == 0:
        return 0.0
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", default=None)
    args = ap.parse_args()
    t0 = time.time()

    years = args.years or [f.stem.split("_")[1] for f in sorted(cfg.FEATURES_DIR.glob("features_*.parquet"))]
    LOG.info("诊断年份：%s ~ %s", years[0], years[-1])

    frames = []
    for y in years:
        fp = cfg.FEATURES_DIR / f"features_{y}.parquet"
        cp = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if not fp.exists() or not cp.exists():
            LOG.warning("跳过 %s（缺文件）", y)
            continue
        feat = pd.read_parquet(fp)
        cln = pd.read_parquet(cp, columns=["code", "date", "pctChg", "turnover_rate",
                                            "amount", "is_limit_up", "nav"])
        df = feat.merge(cln, on=["code", "date"], how="left", validate="one_to_one")
        df = df.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
        df = add_metric_columns(df)
        df = add_forward_returns(df)
        frames.append(df)
        LOG.info("  %s: %d 行", y, len(df))

    allf = pd.concat(frames, ignore_index=True)
    LOG.info("合并 %d 行", len(allf))

    # ---- 逐指标条件表 ----
    results = {}
    for m in ALL_METRICS:
        tbl = conditional_table(allf, m)
        # 整体（不分组）IC，作为基准
        d = allf[allf["is_tradable"] == 1].dropna(subset=[m, "fwd_20"])
        overall = {
            "ic_fwd5": round(float(d[m].corr(d["fwd_5"], method="spearman")), 5) if len(d) > 100 else None,
            "ic_fwd20": round(float(d[m].corr(d["fwd_20"], method="spearman")), 5) if len(d) > 100 else None,
            "t_fwd20": round(t_stat(d[m] * d["fwd_20"]), 2) if len(d) > 100 else None,
        }
        tbl["overall"] = overall
        results[m] = tbl
        LOG.info("指标 %-20s overall IC20=%s  各动量组单调 fwd20=%s",
                 m, overall["ic_fwd20"],
                 [tbl["groups"][g]["monotonic_fwd20"] for g in tbl["groups"]])

    # ---- 判定 ----
    verdict = {}
    for m, tbl in results.items():
        monos = [tbl["groups"][g]["monotonic_fwd20"] for g in tbl["groups"]]
        consistent = all((v > 0.5) for v in monos) or all((v < -0.5) for v in monos)
        same_sign = (min(monos) > 0) or (max(monos) < 0)
        verdict[m] = {
            "monotonic_by_mom_group": monos,
            "consistent_across_groups": bool(consistent),
            "same_sign_all_groups": bool(same_sign),
            "overall_ic_fwd20": tbl["overall"]["ic_fwd20"],
            "role": ("crowding_reversal_candidate" if consistent and same_sign and
                     (tbl["overall"]["ic_fwd20"] or 0) < 0 else
                     "sustainable_trend_candidate" if consistent and same_sign and
                     (tbl["overall"]["ic_fwd20"] or 0) > 0 else
                     "conditional_only" if abs(monos[0]) >= 0.6 else "dead"),
        }

    # ---- 落盘 ----
    keep = ["code", "date", "is_tradable", "fwd_5", "fwd_20"] + ALL_METRICS + CANDIDATE_FEATS
    keep = [c for c in dict.fromkeys(keep) if c in allf.columns]
    allf[keep].to_parquet(cfg.META_DIR / "dx_conditional.parquet",
                          engine="pyarrow", compression="zstd", index=False)

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "A族优化方向诊断：区分可持续趋势 vs 拥挤反转（纯探索，不入库）",
        "years": [years[0], years[-1]],
        "rows": int(len(allf)),
        "metric_groups": {"crowded": CROWDED, "quality": QUALITY},
        "results": results,
        "verdict": verdict,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (cfg.META_DIR / "trend_durability_dx.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    write_report(out)
    LOG.info("完成，用时 %.1fs", time.time() - t0)
    return 0


def write_report(out: dict) -> None:
    lines = [
        "# A 族优化方向诊断：可持续趋势 vs 拥挤反转",
        "",
        f"生成时间：{out['generated_at']}　年份：{out['years'][0]}~{out['years'][1]}　"
        f"样本：{out['rows']:,} 行",
        "",
        "设计：按 `ret_20` 动量分 5 组，组内再按候选指标分 5 分位，看 fwd5 / fwd20 收益。",
        "单调性 = 5 分位收益序列与 0~4 的 spearman（+1 完全递增，−1 完全递减）。",
        "",
        "## 一、整体 IC（不分组基准）",
        "",
        "| 指标 | 类别 | IC(fwd5) | IC(fwd20) | t(fwd20) |",
        "|---|---|---:|---:|---:|",
    ]
    for m, tbl in out["results"].items():
        cat = "拥挤度" if m in CROWDED else "趋势质量"
        o = tbl["overall"]
        lines.append(f"| `{m}` | {cat} | {o['ic_fwd5']} | {o['ic_fwd20']} | {o['t_fwd20']} |")

    lines += ["", "## 二、条件单调性（各动量组内，fwd20 的 5 分位 spearman）", "",
              "动量组 0 = 最低动量组，4 = 最高动量组。", "",
              "| 指标 | G0 | G1 | G2 | G3 | G4 | 跨组一致 | 同号 | 判定 |",
              "|---|---:|---:|---:|---:|---:|:--:|:--:|---|"]
    for m, v in out["verdict"].items():
        monos = v["monotonic_by_mom_group"]
        lines.append(
            f"| `{m}` | " + " | ".join(f"{x:+.2f}" for x in monos) +
            f" | {'✓' if v['consistent_across_groups'] else '✗'} |"
            f" {'✓' if v['same_sign_all_groups'] else '✗'} | {v['role']} |")

    lines += ["", "## 三、最高动量组（G4）内的分位收益明细", ""]
    for m in out["verdict"]:
        tbl = out["results"][m]
        g4 = tbl["groups"].get("mom_g4")
        if not g4:
            continue
        lines += [f"### `{m}`（n={g4['n']:,}）", "",
                  "| 分位 | n | fwd5 | fwd5 t | fwd20 | fwd20 t |",
                  "|---|---:|---:|---:|---:|---:|"]
        for k in range(5):
            b = g4["buckets"][k]
            lines.append(f"| Q{k+1} | {b['n']:,} | {b['fwd5']} | {b['fwd5_t']} | "
                         f"{b['fwd20']} | {b['fwd20_t']} |")
        lines.append("")

    lines += ["## 四、解读指引", "",
              "- `crowding_reversal_candidate`：跨动量组单调且方向一致、整体 IC 为负 → "
              "该指标独立于动量地刻画拥挤，适合作为**择时/回避**变量。",
              "- `sustainable_trend_candidate`：跨动量组单调且整体 IC 为正 → "
              "该指标刻画趋势可持续性，是 A 族真正的优化方向。",
              "- `conditional_only`：仅在部分动量组单调 → 属于交互型（动量 × 指标），"
              "须走 C1 递减消融曲线 Δ(k) 复核，不得单独入库。",
              "- `dead`：无信息。",
              "",
              "本报告为**探索性诊断**，不改变任何已入库特征、不翻转任何符号、不设阈值。",
              ""]
    (cfg.LOGS_DIR / "trend_durability_dx.md").write_text("\n".join(lines), encoding="utf-8")
    LOG.info("报告：%s", cfg.LOGS_DIR / "trend_durability_dx.md")


if __name__ == "__main__":
    sys.exit(main())
