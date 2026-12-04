"""A 族优化方向二次分析：拥挤度门控下的趋势质量有效性。

回应用户判断（2026-12-03）：
    动量信号等价于拥挤，预示着反转，这是普遍情况。
    A 族优化方向是找到可持续趋势的特征。

首轮诊断（13_trend_durability_dx.py）的关键线索：
    所有"趋势质量"类指标在**低动量组 G0~G3 内单调性为正**（+0.3~+1.0），
    在**最高动量组 G4 内全部翻负**（-0.3~-0.7）。
    → 趋势质量并非"无效"，而是**在拥挤区失效**。

本脚本检验三项（并行）：
    T-A  拥挤度二分：按拥挤指标分位切高/低拥挤半区，各自内部看趋势质量的分位单调性。
    T-B  低拥挤×高质量 vs 高拥挤×高质量 的未来收益差（"可持续趋势"与"动量陷阱"对照）。
    T-C  质量×拥挤 交互项的截面 IC 与 t（交互型候选检测）。

并行设计（避免 spawn 整表复制爆内存）：
    worker 粒度 = **一个拥挤指标**。每个 worker 用 pyarrow 只读自己需要的列
    （date / 该拥挤列 / 7 个质量列 / fwd_5 / fwd_20 / ret_20），独立完成该拥挤指标下
    全部 quality 的 T-A/T-B/T-C。6 个拥挤指标 → 6 个 worker，并行度可更高。

纪律：探索性诊断，不入库、不翻转符号、不设阈值；门禁只用 Train+Val，OOS 仅观察。

输出：data/_meta/trend_quality_gate.json、logs/trend_quality_gate.md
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
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("gate", "trend_quality_gate.log")

QUALITY = ["up_ratio_20", "ret20_over_vol20", "vol_ratio_20_60",
           "r2_20", "dist_high20", "amt_trend_20", "streak20"]
CROWDING = ["turn_ratio_5_20", "amt_ratio_5_20", "limitup_cnt60",
            "turn_z60", "resid_vol20", "beta_ind_60"]

PERIODS = {
    "train": ("2009-03-30", "2022-12-31"),
    "val": ("2023-01-01", "2024-12-31"),
    "oos_observation": ("2025-01-01", "2026-12-31"),
}
NEED_COLS = ["date", "is_tradable", "fwd_5", "fwd_20", "ret_20"] + QUALITY


def spearman(seq) -> float:
    s = pd.Series(list(seq)).astype(float)
    if s.isna().any() or len(s) < 3 or s.std() == 0:
        return 0.0
    return float(s.rank().corr(pd.Series(range(len(s)), dtype=float).rank()))


def t_stat(x) -> float:
    x = pd.Series(x).dropna()
    if len(x) < 30 or x.std(ddof=1) == 0:
        return 0.0
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x)))


def qbin(s: pd.Series, date: pd.Series, k: int = 5) -> pd.Series:
    """按 date 分组，组内秩等分成 k 箱（0..k-1）。

    qcut 在样本极少或全 NaN 的日期会抛 "Bin edges must be unique"，
    改用秩 → 箱号映射，天然容错且结果等价（等频分箱）。
    """
    r = s.groupby(date).rank(method="first")
    n = r.groupby(date).transform("count")
    idx = ((r - 1) * k // n.replace(0, np.nan)).fillna(0).clip(0, k - 1)
    return idx.astype("int64")


def worker(crowding: str) -> dict:
    """一个拥挤指标 → 该指标下全部 quality 的 T-A / T-B / T-C。"""
    path = cfg.META_DIR / "dx_conditional.parquet"
    schema = pq.read_schema(path).names
    cols = [c for c in NEED_COLS + [crowding] if c in schema]
    df = pd.read_parquet(path, columns=cols)
    df = df[df["is_tradable"] == 1].copy()
    df["date"] = df["date"].astype(str)

    out: dict = {}
    for pkey, (lo, hi) in PERIODS.items():
        d = df[(df["date"] >= lo) & (df["date"] <= hi)]
        if d.empty:
            continue
        d = d.copy()
        # 拥挤分位（全截面，按日）
        d["cq"] = d.groupby("date")[crowding].rank(pct=True)
        d["half"] = (d["cq"] > 0.5).astype(np.int8)
        d["mom_g"] = qbin(d["ret_20"], d["date"])

        for quality in QUALITY:
            tag = f"{crowding}|{quality}"
            # ---------- T-A ----------
            for half, hname in ((0, "low_crowd"), (1, "high_crowd")):
                sub = d[d["half"] == half]
                if sub.empty:
                    continue
                qq = qbin(sub[quality], sub["date"])
                for h in (5, 20):
                    seq, ns = [], []
                    for k in range(5):
                        s5 = sub[qq == k]
                        ns.append(int(len(s5)))
                        seq.append(round(float(s5[f"fwd_{h}"].mean()), 6) if len(s5) else np.nan)
                    top = sub[qq == 4][f"fwd_{h}"]
                    bot = sub[qq == 0][f"fwd_{h}"]
                    out[f"T-A|{pkey}|{tag}|{hname}|fwd{h}"] = {
                        "n": int(len(sub)),
                        "bucket_n": ns,
                        "bucket_means": seq,
                        "monotonic": round(spearman(seq), 3),
                        "spread_pp": round(float((seq[-1] - seq[0]) * 100), 4)
                        if len(seq) == 5 and not any(pd.isna(seq)) else None,
                        "t_top_minus_bottom": round(t_stat(top - bot), 2),
                    }
            # ---------- T-B ----------
            qq_all = qbin(d[quality], d["date"])
            masks = {
                "lowcrowd_highqual": ((d["half"] == 0) & (qq_all >= 3)),
                "highcrowd_highqual": ((d["half"] == 1) & (qq_all >= 3)),
                "lowcrowd_lowqual": ((d["half"] == 0) & (qq_all < 1)),
                "highcrowd_lowqual": ((d["half"] == 1) & (qq_all < 1)),
            }
            comp = {}
            for name, mask in masks.items():
                s2 = d[mask]
                entry = {
                    "n": int(len(s2)),
                    "fwd5": round(float(s2["fwd_5"].mean()), 6) if len(s2) else None,
                    "fwd20": round(float(s2["fwd_20"].mean()), 6) if len(s2) else None,
                    "fwd5_t": round(t_stat(s2["fwd_5"]), 2) if len(s2) > 100 else None,
                    "fwd20_t": round(t_stat(s2["fwd_20"]), 2) if len(s2) > 100 else None,
                    "by_mom_group": {},
                }
                for mg in range(5):
                    s3 = s2[s2["mom_g"] == mg]
                    entry["by_mom_group"][f"mom_g{mg}"] = {
                        "n": int(len(s3)),
                        "fwd20": round(float(s3["fwd_20"].mean()), 6) if len(s3) else None,
                        "fwd20_t": round(t_stat(s3["fwd_20"]), 2) if len(s3) > 100 else None,
                    }
                comp[name] = entry
            a, b = comp["lowcrowd_highqual"], comp["highcrowd_highqual"]
            if a["fwd20"] is not None and b["fwd20"] is not None:
                comp["DIFF_lowcrowd_minus_highcrowd"] = {
                    "fwd20_diff_pp": round((a["fwd20"] - b["fwd20"]) * 100, 4),
                    "fwd5_diff_pp": round((a["fwd5"] - b["fwd5"]) * 100, 4),
                    "fwd20_t_a": a["fwd20_t"], "fwd20_t_b": b["fwd20_t"],
                }
            out[f"T-B|{pkey}|{tag}"] = comp
            # ---------- T-C ----------
            qz = d.groupby("date")[quality].rank(pct=True) - 0.5
            cz = d["cq"] - 0.5
            inter = qz * cz
            for h in (5, 20):
                col = f"fwd_{h}"
                tmp = pd.DataFrame({"date": d["date"].values,
                                    "inter": inter.values,
                                    col: d[col].values}).dropna()
                ics = tmp.groupby("date").apply(
                    lambda g: g["inter"].corr(g[col], method="spearman")
                    if len(g) > 30 else np.nan)
                ics = ics.dropna()
                out[f"T-C|{pkey}|{tag}|fwd{h}"] = {
                    "ic_mean": round(float(ics.mean()), 5) if len(ics) else None,
                    "icir": round(float(ics.mean() / ics.std(ddof=1) * np.sqrt(252)), 3)
                    if len(ics) > 30 and ics.std(ddof=1) > 0 else None,
                    "t_stat": round(t_stat(ics), 2) if len(ics) > 30 else None,
                    "ic_pos_ratio": round(float((ics > 0).mean()), 4) if len(ics) else None,
                    "n_days": int(len(ics)),
                }
    return out


def main() -> int:
    t0 = time.time()
    ncpu = os.cpu_count() or 4
    workers = min(len(CROWDING), max(2, ncpu - 2))
    LOG.info("并行度 %d（cpu=%d）", workers, ncpu)

    out: dict = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "purpose": "A族优化方向二次分析：拥挤度门控下的趋势质量有效性",
                 "periods": PERIODS, "workers": workers, "results": {}}

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(worker, c): c for c in CROWDING}
        merged: dict = {}
        for fu, c in futs.items():
            r = fu.result()
            merged.update(r)
            LOG.info("  拥挤指标 %-18s 完成（%.1fs）", c, time.time() - t0)
    out["results"] = merged

    # ---------- 汇总 ----------
    summary: dict = {}
    for c in CROWDING:
        for q in QUALITY:
            tag = f"{c}|{q}"
            row = {}
            for pkey in PERIODS:
                lo = merged.get(f"T-A|{pkey}|{tag}|low_crowd|fwd20", {})
                hi = merged.get(f"T-A|{pkey}|{tag}|high_crowd|fwd20", {})
                diff = merged.get(f"T-B|{pkey}|{tag}", {}).get(
                    "DIFF_lowcrowd_minus_highcrowd", {})
                ic = merged.get(f"T-C|{pkey}|{tag}|fwd20", {})
                row[pkey] = {
                    "low_crowd_mono": lo.get("monotonic"),
                    "high_crowd_mono": hi.get("monotonic"),
                    "low_crowd_spread_pp": lo.get("spread_pp"),
                    "high_crowd_spread_pp": hi.get("spread_pp"),
                    "low_crowd_t": lo.get("t_top_minus_bottom"),
                    "high_crowd_t": hi.get("t_top_minus_bottom"),
                    "diff_low_minus_high_pp": diff.get("fwd20_diff_pp"),
                    "inter_ic_fwd20": ic.get("ic_mean"),
                    "inter_t": ic.get("t_stat"),
                    "inter_icir": ic.get("icir"),
                }
            tr, va, oos = row["train"], row["val"], row["oos_observation"]
            gates = {
                "low_crowd_monotonic_both_periods":
                    bool((tr["low_crowd_mono"] or 0) > 0.5 and (va["low_crowd_mono"] or 0) > 0.5),
                "high_crowd_degraded":
                    bool((tr["high_crowd_mono"] or 0) < (tr["low_crowd_mono"] or 0) and
                         (va["high_crowd_mono"] or 0) < (va["low_crowd_mono"] or 0)),
                "interaction_significant":
                    bool(abs(tr["inter_t"] or 0) > 3 and abs(va["inter_t"] or 0) > 3 and
                         (tr["inter_ic_fwd20"] or 0) * (va["inter_ic_fwd20"] or 0) > 0),
            }
            gates["oos_consistent"] = bool(
                (oos["low_crowd_mono"] or 0) > 0.5 and
                (oos["high_crowd_mono"] or 0) < (oos["low_crowd_mono"] or 0))
            gates["verdict"] = (
                "GATE_WORTHY" if gates["low_crowd_monotonic_both_periods"]
                and gates["high_crowd_degraded"]
                else "INTERACTION_ONLY" if gates["interaction_significant"]
                else "REJECT")
            summary[tag] = {**row, "gates": gates}

    out["summary"] = summary
    out["runtime_sec"] = round(time.time() - t0, 1)
    (cfg.META_DIR / "trend_quality_gate.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out)
    LOG.info("完成，用时 %.1fs", time.time() - t0)
    return 0


def write_report(out: dict) -> None:
    L = [
        "# A 族优化方向二次分析：拥挤度门控下的趋势质量有效性",
        "",
        f"生成时间：{out['generated_at']}　并行度：{out['workers']}",
        "",
        "问题：动量=拥挤→反转是普遍情况；那「可持续趋势」的特征是否存在？",
        "",
        "T-A：按拥挤指标切高低拥挤半区，各自内部看趋势质量指标的分位单调性。",
        "T-B：低拥挤×高质量 vs 高拥挤×高质量的未来收益差。",
        "T-C：质量×拥挤交互项的截面 IC 与 t。",
        "",
        "## 结论表（门禁只用 Train+Val；OOS 仅观察）",
        "",
        "| 拥挤×质量 | 低拥挤单调 T/V | 高拥挤单调 T/V | 低拥挤价差pp T/V | "
        "高拥挤价差pp T/V | 低−高收益差pp T/V | 交互IC T/V | 交互t T/V | 判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for tag, r in out["summary"].items():
        tr, va = r["train"], r["val"]
        L.append(
            f"| `{tag}` | {tr['low_crowd_mono']}/{va['low_crowd_mono']} | "
            f"{tr['high_crowd_mono']}/{va['high_crowd_mono']} | "
            f"{tr['low_crowd_spread_pp']}/{va['low_crowd_spread_pp']} | "
            f"{tr['high_crowd_spread_pp']}/{va['high_crowd_spread_pp']} | "
            f"{tr['diff_low_minus_high_pp']}/{va['diff_low_minus_high_pp']} | "
            f"{tr['inter_ic_fwd20']}/{va['inter_ic_fwd20']} | "
            f"{tr['inter_t']}/{va['inter_t']} | **{r['gates']['verdict']}** |")

    L += ["", "## OOS 观察（不参与判据）", "",
          "| 拥挤×质量 | 低拥挤单调 | 高拥挤单调 | 交互IC | 交互t | 一致性 |",
          "|---|---:|---:|---:|---:|:--:|"]
    for tag, r in out["summary"].items():
        o = r["oos_observation"]
        L.append(f"| `{tag}` | {o['low_crowd_mono']} | {o['high_crowd_mono']} | "
                 f"{o['inter_ic_fwd20']} | {o['inter_t']} | "
                 f"{'✓' if r['gates']['oos_consistent'] else '✗'} |")

    n_gate = sum(1 for r in out["summary"].values()
                 if r["gates"]["verdict"] == "GATE_WORTHY")
    n_int = sum(1 for r in out["summary"].values()
                if r["gates"]["verdict"] == "INTERACTION_ONLY")
    n_rej = sum(1 for r in out["summary"].values()
                if r["gates"]["verdict"] == "REJECT")
    L += ["", "## 判定说明", "",
          f"- `GATE_WORTHY`：{n_gate} 个组合",
          f"- `INTERACTION_ONLY`：{n_int} 个组合",
          f"- `REJECT`：{n_rej} 个组合", "",
          "`GATE_WORTHY` 含义：趋势质量特征**有条件有效**，条件是低拥挤；"
          "A 族优化方向 = 把拥挤度作为门控/剔除条件，而非寻找'更强'的趋势特征。",
          "`INTERACTION_ONLY`：交互项显著但单独单调性不足 → C1 递减消融 Δ(k) 的配对候选。",
          "",
          "本报告为探索性诊断，不改变任何已入库特征、不翻转符号、不设阈值。", ""]
    (cfg.LOGS_DIR / "trend_quality_gate.md").write_text("\n".join(L), encoding="utf-8")
    LOG.info("报告：%s", cfg.LOGS_DIR / "trend_quality_gate.md")


if __name__ == "__main__":
    sys.exit(main())
