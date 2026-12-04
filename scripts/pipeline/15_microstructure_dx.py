"""微观结构特征能否区分「有序趋势」与「拥挤上涨」——并行实测。

用户提问（2026-12-03 04:00）：如何区分呢？换手率？振幅？引线？K线形态？

候选特征（全部同日比值，满足尺度不变，不受复权基准影响）：
    振幅      amp20 / amp5 / amp_expand(5/20)
    上影线    upper20 = (high - max(open,close))/close
    下影线    lower20 = (min(open,close) - low)/close
    实体占比  body20 = |close-open|/(high-low)
    跳空      gap20 = (open-preclose)/preclose
    换手放大  turn_ratio_5_20（对照，已测过）

检验设计（与 13 号同规格）：
    每日截面按 ret_20 切 G0~G4 五分位；组内再按候选特征切 Q1~Q5；
    看 fwd20 的组内单调性与 Q5−Q1 价差。
    判据：若某特征在 G0~G3 单调正、在 G4 单调负或显著退化 → 能区分有序趋势/拥挤。

并行：worker 粒度 = 一年，只读该年所需列，独立计算后返回聚合量（n, sum, sumsq），
      主进程汇总算均值与 t。避免整表复制到子进程。

纪律：探索性诊断，不入库、不翻符号、不设阈值。OOS 仅观察。
输出：data/_meta/microstructure_dx.json、logs/microstructure_dx.md
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("micro", "microstructure_dx.log")

CANDIDATES = ["amp20", "amp_expand", "upper20", "lower20",
              "body20", "gap20", "turn_ratio_5_20"]
FEAT_GROUP = {
    "amp20": "振幅", "amp_expand": "振幅扩张", "upper20": "上影线",
    "lower20": "下影线", "body20": "实体占比", "gap20": "跳空",
    "turn_ratio_5_20": "换手放大(对照)",
}
PERIODS = {
    "train": ("2009-03-30", "2022-12-31"),
    "val": ("2023-01-01", "2024-12-31"),
    "oos_observation": ("2025-01-01", "2026-12-31"),
}
NEED_CLEAN = ["code", "date", "open", "high", "low", "close", "preclose",
              "pctChg", "turnover_rate", "is_tradable"]


def qbin(s: pd.Series, date: pd.Series, k: int = 5) -> pd.Series:
    r = s.groupby(date).rank(method="first")
    n = r.groupby(date).transform("count")
    return (((r - 1) * k // n.replace(0, np.nan)).fillna(0).clip(0, k - 1)).astype("int64")


def worker(year: str) -> dict:
    cp = cfg.CLEAN_DIR / f"daily_{year}.parquet"
    fp = cfg.FEATURES_DIR / f"features_{year}.parquet"
    if not cp.exists() or not fp.exists():
        return {}
    cln = pd.read_parquet(cp, columns=NEED_CLEAN)
    feat = pd.read_parquet(fp, columns=["code", "date", "ret_20"])
    df = cln.merge(feat, on=["code", "date"], how="inner", validate="one_to_one")
    if df.empty:
        return {}
    df = df.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    g = df.groupby("code", sort=False)

    # ---- 微观结构特征（同日比值，尺度不变）----
    rng = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
    upper = (df["high"] - df[["open", "close"]].max(axis=1)) / df["close"].replace(0, np.nan)
    lower = (df[["open", "close"]].min(axis=1) - df["low"]) / df["close"].replace(0, np.nan)
    body = (df["close"] - df["open"]).abs() / (df["high"] - df["low"]).replace(0, np.nan)
    gap = (df["open"] - df["preclose"]) / df["preclose"].replace(0, np.nan)

    def roll20(s: pd.Series) -> np.ndarray:
        return s.groupby(df["code"], sort=False).rolling(
            20, min_periods=20).mean().reset_index(level=0, drop=True).to_numpy()

    def roll5(s: pd.Series) -> np.ndarray:
        return s.groupby(df["code"], sort=False).rolling(
            5, min_periods=5).mean().reset_index(level=0, drop=True).to_numpy()

    df["amp20"] = roll20(rng)
    df["amp5"] = roll5(rng)
    df["amp_expand"] = df["amp5"] / df["amp20"].replace(0, np.nan)
    df["upper20"] = roll20(upper)
    df["lower20"] = roll20(lower)
    df["body20"] = roll20(body)
    df["gap20"] = roll20(gap)
    tr5 = g["turnover_rate"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    tr20 = g["turnover_rate"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["turn_ratio_5_20"] = tr5 / tr20.replace(0, np.nan)

    # ---- 前瞻收益（评价标签，非梯度来源）----
    prod = pd.Series(1.0, index=df.index)
    for k in range(1, 21):
        prod = prod * (1.0 + g["pctChg"].shift(-k) / 100.0)
    df["fwd20"] = prod - 1.0

    df = df[df["is_tradable"] == 1].copy()
    df["date_s"] = df["date"].astype(str)
    df["mom_g"] = qbin(df["ret_20"], df["date_s"])
    out: dict = {}
    for feat_name in CANDIDATES:
        sub = df[["date_s", "mom_g", feat_name, "fwd20"]].dropna()
        if sub.empty:
            continue
        sub["q"] = qbin(sub[feat_name], sub["date_s"])
        agg = sub.groupby(["mom_g", "q"], observed=True)["fwd20"].agg(
            ["count", "sum", lambda s: float((s ** 2).sum())])
        agg.columns = ["n", "s", "ss"]
        for (mg, q), row in agg.iterrows():
            key = f"{year}|{feat_name}|mom_g{int(mg)}|q{int(q)}"
            out[key] = {"n": int(row["n"]), "sum": float(row["s"]), "ss": float(row["ss"])}
    return out


def main() -> int:
    t0 = time.time()
    years = [f.stem.split("_")[1] for f in sorted(cfg.CLEAN_DIR.glob("daily_*.parquet"))]
    workers = min(8, max(2, (os.cpu_count() or 4) - 2))
    LOG.info("年份 %s~%s，并行度 %d", years[0], years[-1], workers)

    acc: dict = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(worker, y): y for y in years}
        for fu, y in futs.items():
            r = fu.result()
            for k, v in r.items():
                if k not in acc:
                    acc[k] = {"n": 0, "sum": 0.0, "ss": 0.0}
                for f in ("n", "sum", "ss"):
                    acc[k][f] += v[f]
            LOG.info("  %s 完成（%.0fs）", y, time.time() - t0)

    # 期间归属按整年近似（train<=2022 / val 2023-24 / oos 2025-26）
    def period_of(y: str) -> str:
        if y <= "2022":
            return "train"
        if y <= "2024":
            return "val"
        return "oos_observation"

    by_period: dict = {p: {} for p in PERIODS}
    for k, v in acc.items():
        y, feat, mgq = k.split("|", 2)
        pk = period_of(y)
        kk = f"{feat}|{mgq}"
        if kk not in by_period[pk]:
            by_period[pk][kk] = {"n": 0, "sum": 0.0, "ss": 0.0}
        for f in ("n", "sum", "ss"):
            by_period[pk][kk][f] += v[f]
    LOG.info("期间切分按整年近似（train<=2022 / val 2023-24 / oos 2025-26）")

    # 结果：feature -> period -> mom_g -> {bucket means, mono, spread, t}
    result: dict = {}
    for feat in CANDIDATES:
        result[feat] = {}
        for pkey in PERIODS:
            result[feat][pkey] = {}
            for mg in range(5):
                seq, ns, tvals = [], [], []
                for q in range(5):
                    k = f"{feat}|mom_g{mg}|q{q}"
                    v = by_period[pkey].get(k)
                    if not v or v["n"] < 30:
                        seq.append(np.nan); ns.append(0); tvals.append(0.0)
                        continue
                    mean = v["sum"] / v["n"]
                    seq.append(round(float(mean), 6))
                    ns.append(v["n"])
                    var = max(v["ss"] / v["n"] - mean ** 2, 1e-16)
                    tvals.append(float(mean / np.sqrt(var / v["n"])))
                if not any(pd.isna(seq)):
                    mono = round(spearman(seq), 3)
                    spread_pp = round((seq[-1] - seq[0]) * 100, 4)
                else:
                    mono, spread_pp = None, None
                result[feat][pkey][f"mom_g{mg}"] = {
                    "n": int(sum(ns)), "bucket_means": seq, "bucket_n": ns,
                    "monotonic": mono, "spread_pp": spread_pp,
                    "t_q5_minus_q1": round(float(tvals[-1] - tvals[0]), 2),
                }

    out = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "purpose": "微观结构特征区分有序趋势 vs 拥挤（并行探索，不入库）",
           "years": [years[0], years[-1]], "workers": workers,
           "period_note": "期间按整年近似：train<=2022 / val 2023-24 / oos 2025-26",
           "results": result, "runtime_sec": round(time.time() - t0, 1)}
    (cfg.META_DIR / "microstructure_dx.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out)
    LOG.info("完成 %.0fs", time.time() - t0)
    return 0


def spearman(seq) -> float:
    s = pd.Series(list(seq)).astype(float)
    if s.isna().any() or len(s) < 3 or s.std() == 0:
        return 0.0
    return float(s.rank().corr(pd.Series(range(len(s)), dtype=float).rank()))


def write_report(out: dict) -> None:
    L = ["# 微观结构特征：有序趋势 vs 拥挤的区分力", "",
         f"生成：{out['generated_at']}　并行度 {out['workers']}　{out['years'][0]}~{out['years'][1]}",
         "", "候选：振幅、振幅扩张、上影线、下影线、实体占比、跳空、换手放大（对照）。",
         "判据：在 G0~G3 组内单调为正、在 G4 翻负或显著退化 → 能区分有序趋势/拥挤。",
         "", "## Train+Val 组内 fwd20 单调性（G0→G4）", "",
         "| 特征 | 类别 | G0 | G1 | G2 | G3 | **G4** | 判读 |",
         "|---|---|---:|---:|---:|---:|---:|---|"]
    for feat, r in out["results"].items():
        tr = r["train"]; va = r["val"]
        monos = []
        for mg in range(5):
            a = tr[f"mom_g{mg}"]["monotonic"]; b = va[f"mom_g{mg}"]["monotonic"]
            if a is None or b is None:
                monos.append(None)
            else:
                monos.append(round((a + b) / 2, 2))
        low = [m for m in monos[:4] if m is not None]
        hi = monos[4]
        if low and hi is not None:
            avg_low = np.mean(low)
            verdict = ("**区分器**" if avg_low > 0.4 and hi < avg_low - 0.4 else
                       "拥挤代理" if hi is not None and hi < -0.4 else
                       "无区分力")
        else:
            verdict = "数据不足"
        L.append(f"| `{feat}` | {FEAT_GROUP[feat]} | " +
                 " | ".join(f"{m:+.2f}" if m is not None else "n/a" for m in monos) +
                 f" | {verdict} |")

    L += ["", "## Train+Val 组内 Q5−Q1 价差（pp / 20日）", "",
          "| 特征 | G0 | G1 | G2 | G3 | **G4** |", "|---|---:|---:|---:|---:|---:|"]
    for feat, r in out["results"].items():
        vals = []
        for mg in range(5):
            a = r["train"][f"mom_g{mg}"]["spread_pp"]
            b = r["val"][f"mom_g{mg}"]["spread_pp"]
            vals.append(round((a + b) / 2, 3) if a is not None and b is not None else None)
        L.append(f"| `{feat}` | " + " | ".join(f"{v:+.3f}" if v is not None else "n/a"
                                              for v in vals) + " |")

    L += ["", "## OOS 观察（2025-26，仅观察不判据）", "",
          "| 特征 | G0 | G1 | G2 | G3 | G4 |", "|---|---:|---:|---:|---:|---:|"]
    for feat, r in out["results"].items():
        vals = [r["oos_observation"][f"mom_g{mg}"]["monotonic"] for mg in range(5)]
        L.append(f"| `{feat}` | " + " | ".join(f"{v:+.2f}" if v is not None else "n/a"
                                              for v in vals) + " |")

    L += ["", "## 判读说明", "",
          "- **区分器**：低动量区质量单调为正、高动量区翻转 → 该指标能把「有序趋势」与「拥挤上涨」分开。",
          "- **拥挤代理**：全动量区单调为负 → 可作为独立的拥挤/风险门控变量。",
          "- **无区分力**：不满足上述两条。",
          "- 全部为探索性诊断，未入库、未翻符号、未设阈值。", ""]
    (cfg.LOGS_DIR / "microstructure_dx.md").write_text("\n".join(L), encoding="utf-8")
    LOG.info("报告：%s", cfg.LOGS_DIR / "microstructure_dx.md")


if __name__ == "__main__":
    sys.exit(main())
