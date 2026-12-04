"""根基重审 H2：长周期截面动量（fwd120/250）是否延续？

T1 只测到 fwd60，全部为负。本检验补测 120/250 日，回答两个问题：
  1. 截面反转是否只是短周期现象？
  2. 若长周期为正，L2 是否可能有自己的（长周期）趋势信号？

预注册判据（看数据前固定）：
  ret_20 / ret_60 对 fwd120 / fwd250 的截面 IC > 0 且 |t|>3 → 长周期截面延续成立。
  OOS 仅观察，不参与判据。

边界：不训练模型；前瞻收益仅作评价；不翻符号。

用法： python scripts/pipeline/09_long_horizon_check.py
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

LOG = common.get_logger("longhorizon", "long_horizon_check.log")
SIGNALS = ("ret_20", "ret_60")
HORIZONS = (120, 250)
PERIODS = {"train": ("2009-01-01", "2022-12-31"),
           "val": ("2023-01-01", "2024-12-31"),
           "oos_observation": ("2025-01-01", "2026-12-31")}


def daily_ic(sub: pd.DataFrame, sig: str, fwd: str) -> pd.Series:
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


def summary(ic: pd.Series) -> dict:
    if len(ic) < 30:
        return {"n": int(len(ic)), "insufficient": True}
    m, sd = float(ic.mean()), float(ic.std(ddof=1))
    t = m / sd * np.sqrt(len(ic)) if sd > 0 else 0.0
    return {"n": int(len(ic)), "mean": round(m, 5), "t": round(float(t), 2),
            "pos_ratio": round(float((ic > 0).mean()), 3),
            "p": float(2 * stats.norm.sf(abs(t)))}


def main():
    t0 = time.time()
    LOG.info("载入全历史 nav 与特征（只取必要列）")
    nav_parts, feat_parts = [], []
    for f in sorted(cfg.CLEAN_DIR.glob("daily_*.parquet")):
        nav_parts.append(pd.read_parquet(f, columns=["code", "date", "nav"]))
        y = f.stem.split("_")[1]
        feat_parts.append(pd.read_parquet(cfg.FEATURES_DIR / f"features_{y}.parquet",
                                          columns=["code", "date", *SIGNALS]))
    nav = pd.concat(nav_parts, ignore_index=True)
    feats = pd.concat(feat_parts, ignore_index=True)
    del nav_parts, feat_parts
    LOG.info("nav %d 行 / features %d 行", len(nav), len(feats))

    nav = nav.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    for h in HORIZONS:
        nav[f"fwd{h}"] = (nav.groupby("code", sort=False)["nav"].shift(-h) /
                          nav["nav"] - 1.0)
    nav = nav[["code", "date", *[f"fwd{h}" for h in HORIZONS]]]

    # features 也按 (code,date) 排序，按 key 合并避免顺序错配
    df = feats.merge(nav, on=["code", "date"], how="left", validate="one_to_one")
    del nav, feats

    result = {}
    for s in SIGNALS:
        result[s] = {}
        for h in HORIZONS:
            ic = daily_ic(df, s, f"fwd{h}")
            d = summary(ic)
            d["by_period"] = {}
            for p, (a, b) in PERIODS.items():
                sub = ic[(ic.index >= a) & (ic.index <= b)]
                d["by_period"][p] = summary(sub)["mean"]
            result[s][f"fwd{h}"] = d
            LOG.info("  %-8s fwd%-3d IC=%+.5f t=%+.2f (n=%d)", s, h, d["mean"], d["t"], d["n"])

    supported = any(result[s][f"fwd{h}"]["mean"] > 0 and
                    abs(result[s][f"fwd{h}"]["t"]) > 3
                    for s in SIGNALS for h in HORIZONS)
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "criterion": "ret_20/ret_60 对 fwd120/250 截面 IC > 0 且 |t|>3 → 长周期截面延续成立",
        "result": result,
        "verdict": {
            "supported": supported,
            "interpretation": ("长周期截面动量有效 → L2 可设独立长周期信号"
                               if supported else
                               "长周期截面亦为反转 → L2 不应使用动量类 alpha"),
        },
    }
    out = cfg.META_DIR / "long_horizon_check.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 根基重审 H2：长周期截面动量", "",
             f"生成时间：{report['generated_at']}", "",
             f"> 判据：{report['criterion']}", "",
             "| 信号 | fwd120 IC | t 值 | fwd250 IC | t 值 | Train(fwd250) | Val | OOS(观察) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in SIGNALS:
        a, b = result[s]["fwd120"], result[s]["fwd250"]
        l = b["by_period"]
        lines.append(f"| `{s}` | {a['mean']:+.5f} | {a['t']:+.2f} | "
                     f"{b['mean']:+.5f} | {b['t']:+.2f} | "
                     f"{l['train']:+.5f} | {l['val']:+.5f} | {l['oos_observation']:+.5f} |")
    lines += ["", f"- **H2：{'成立' if supported else '不成立'}**",
              f"- {report['verdict']['interpretation']}", ""]
    md = cfg.LOGS_DIR / "long_horizon_check.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    LOG.info("完成：H2=%s，耗时 %.1fs；报告 -> %s", supported, time.time() - t0, md)


if __name__ == "__main__":
    main()
