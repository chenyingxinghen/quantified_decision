"""Feature 层：按族增量扩展特征面板（S0 第一族 A 动量/趋势）。

设计依据：02 §1.2（S0 A 族）、§1.4（一次只加一族）、§1.5（工程约束）、
01 §8.1（尺度不变硬约束）。

关键实现约束
------------
* **按年带 warmup**：每年读当年 + 上一年全部（最长窗口 60 交易日），拼起来
  计算滚动特征后只取当年行写出。内存极省，且天然"不跨窗口累积"。
* **尺度不变**：全部特征基于 nav 的比值/归一化形式，满足 f(c·nav)=f(nav)。
  脚本对每个特征自动做乘常数重算校验，失败直接抛错。
* **截面分位归一化**：每个特征同时产出 `_cs` 列（按日截面 rank pct），
  per-date 计算、无未来信息、训练与推理共用同一函数。
* **按列增量扩展**：族列已存在则跳过（不原地改写语义）；`--force` 才重算。
  每列元数据写入 `data/_meta/features_manifest.json`。
* **不写训练标签**：本层只产特征；根基禁止的固定窗口收益只在证据卡里
  作为**评价用**前瞻收益出现，不作为模型梯度来源。

用法
----
    python scripts/pipeline/05_build_features.py --family A
    python scripts/pipeline/05_build_features.py --family A --years 2024 2025
    python scripts/pipeline/05_build_features.py --family A --force
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("features", "build_features.log")

# ---- 族注册表：一次只加一族，加新族时在这里追加（机制先行，看数据前定死）----
FAMILY_SPECS = {
    "A": {
        "name": "动量/趋势",
        "mechanism": "信息扩散滞后 → 方向延续；不预测拐点、不预测趋势剩余寿命",
        "source_cols": ["code", "date", "nav", "pctChg", "is_tradable"],
        "features": ["ret_5", "ret_10", "ret_20", "ret_60", "skip1_mom20",
                     "slope20", "r2_20", "dist_high20", "dist_high60"],
        "definitions": {
            "ret_5": "nav_t/nav_{t-5}-1（5 交易日动量）",
            "ret_10": "nav_t/nav_{t-10}-1",
            "ret_20": "nav_t/nav_{t-20}-1",
            "ret_60": "nav_t/nav_{t-60}-1",
            "skip1_mom20": "nav_{t-1}/nav_{t-21}-1（跳过最近 1 日，规避短期反转）",
            "slope20": "20 日 nav 对时间(0..19)的 OLS 斜率 ÷ 窗口 nav 均值（归一化，尺度不变）",
            "r2_20": "上述线性回归的 R²（趋势平滑度/强度）",
            "dist_high20": "nav_t / max(nav_{t-19..t}) - 1（距 20 日高点比例，≤0）",
            "dist_high60": "nav_t / max(nav_{t-59..t}) - 1（距 60 日高点比例，≤0）",
        },
        "window": 60,
    },
}


def compute_family_a(df: pd.DataFrame) -> pd.DataFrame:
    """计算 A 族 9 个特征。df 必须按 (code,date) 升序且含 nav 列。"""
    g = df.groupby("code", sort=False)["nav"]

    for k in (5, 10, 20, 60):
        df[f"ret_{k}"] = df["nav"] / g.shift(k) - 1.0

    df["skip1_mom20"] = g.shift(1) / g.shift(21) - 1.0

    # 20 日 OLS 斜率：x=0..19，w_i=(i-x̄)/Sxx，slope=Σ w_i·nav_{t-19+i}
    n = 20
    x = np.arange(n, dtype=float)
    w = x - x.mean()
    sxx = float((w ** 2).sum())
    w = w / sxx
    slope = np.zeros(len(df), dtype=float)
    for i in range(n):
        slope += w[i] * g.shift(n - 1 - i).to_numpy(dtype=float)
    mean20 = g.transform(lambda s: s.rolling(n, min_periods=n).mean())
    df["slope20"] = slope / mean20.to_numpy(dtype=float)

    # R² = slope²·Sxx / Syy，Syy = n·var(ddof=0)
    var20 = g.transform(lambda s: s.rolling(n, min_periods=n).var(ddof=0))
    syy = (var20 * n).to_numpy(dtype=float)
    df["r2_20"] = np.where(syy > 0, slope ** 2 * sxx / np.where(syy > 0, syy, 1.0), np.nan)
    df["r2_20"] = np.clip(df["r2_20"], 0.0, 1.0)

    for k in (20, 60):
        hi = g.transform(lambda s: s.rolling(k, min_periods=k).max())
        df[f"dist_high{k}"] = df["nav"] / hi.to_numpy(dtype=float) - 1.0
    return df


def check_scale_invariance(sample: pd.DataFrame, feats: list[str]) -> dict:
    """硬约束：nav 整体乘常数后所有特征值不变。失败抛错。"""
    a = compute_family_a(sample.copy())[feats]
    b_df = sample.copy()
    b_df["nav"] = b_df["nav"] * 7.3
    b = compute_family_a(b_df)[feats]
    rel = {}
    for c in feats:
        denom = float(np.nanmax(np.abs(a[c].to_numpy(dtype=float)))) or 1.0
        diff = float(np.nanmax(np.abs(a[c].to_numpy(dtype=float) -
                                      b[c].to_numpy(dtype=float))))
        rel[c] = diff / denom
        if rel[c] > 1e-8:
            raise AssertionError(f"尺度不变校验失败 {c}: rel={rel[c]:.3e}")
    return {c: float(f"{v:.2e}") for c, v in rel.items()}


def load_year_with_warmup(year: str, src_cols: list[str]) -> tuple[pd.DataFrame, int]:
    cur = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{year}.parquet", columns=src_cols)
    py = str(int(year) - 1)
    prev_path = cfg.CLEAN_DIR / f"daily_{py}.parquet"
    n_warm = 0
    if prev_path.exists():
        prev = pd.read_parquet(prev_path, columns=src_cols)
        n_warm = len(prev)
        df = pd.concat([prev, cur], ignore_index=True)
    else:
        df = cur.copy()
    df = df.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    return df, n_warm


def add_cs_columns(df: pd.DataFrame, feats: list[str]) -> list[str]:
    """按日截面分位归一化；训练与推理共用此函数，无全样本统计、无未来信息。"""
    out = []
    for c in feats:
        cs = f"{c}_cs"
        df[cs] = df.groupby("date", sort=False)[c].rank(pct=True)
        out.append(cs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="A", choices=list(FAMILY_SPECS))
    ap.add_argument("--years", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="已存在族列时强制重算覆盖")
    args = ap.parse_args()

    spec = FAMILY_SPECS[args.family]
    feats = spec["features"]
    t0 = time.time()
    cfg.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    LOG.info("族 %s（%s）：%d 个特征，窗口 %d 日",
             args.family, spec["name"], len(feats), spec["window"])

    all_years = sorted(f.stem.split("_")[1]
                       for f in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    years = args.years or all_years

    # 尺度不变校验（取最早有足够历史的一年，抽 12 只股票的完整序列）
    probe_year = years[-1] if years else all_years[-1]
    probe, _ = load_year_with_warmup(probe_year, spec["source_cols"])
    codes = probe["code"].drop_duplicates().head(12).tolist()
    sample = probe[probe["code"].isin(codes)].copy().reset_index(drop=True)
    scale_err = check_scale_invariance(sample, feats)
    LOG.info("尺度不变校验通过（12 只股票 × 全历史，c=7.3）：max_rel=%s",
             max(scale_err.values()))
    del probe, sample

    stats, scale_report = [], scale_err
    for y in years:
        t = time.time()
        df, n_warm = load_year_with_warmup(y, spec["source_cols"])
        df = compute_family_a(df)
        # 只保留当年行
        df = df[df["date"].str[:4] == y].copy()
        cs_cols = add_cs_columns(df, feats)
        keep = ["code", "date", "is_tradable"] + feats + cs_cols
        new = df[keep].reset_index(drop=True)

        out_path = cfg.FEATURES_DIR / f"features_{y}.parquet"
        existing_cols = pq.read_schema(out_path).names if out_path.exists() else []
        dup = [c for c in feats + cs_cols if c in existing_cols]
        if dup and not args.force:
            LOG.warning("  %s 已存在族列 %s...，跳过（已存在列语义不得原地改写；用 --force 重算）",
                        y, dup[:3])
            stats.append({"year": y, "status": "skipped", "existing": len(dup)})
            continue
        if out_path.exists():
            old = pd.read_parquet(out_path)
            # 键必须一致，否则拒绝合并（防止错行）
            if len(old) != len(new) or not (old["code"].values == new["code"].values).all() \
                    or not (old["date"].values == new["date"].values).all():
                raise AssertionError(f"{y}: 新旧面板键不一致，拒绝增量合并")
            for c in feats + cs_cols:
                if c in old.columns:
                    old = old.drop(columns=[c])
            merged = pd.concat([old.reset_index(drop=True), new[feats + cs_cols]], axis=1)
        else:
            merged = new
        merged.to_parquet(out_path, engine="pyarrow", compression="zstd", index=False)
        cov = {c: round(float(new[c].notna().mean()), 4) for c in feats}
        stats.append({
            "year": y, "rows": int(len(merged)), "columns": int(merged.shape[1]),
            "warmup_rows": int(n_warm), "coverage": cov,
            "size_mb": round(out_path.stat().st_size / 1024 ** 2, 2),
            "elapsed_s": round(time.time() - t, 1),
        })
        LOG.info("  %s: %7d 行 / %2d 列 / warmup %7d / ret_60覆盖 %.3f (%.1fs)",
                 y, len(merged), merged.shape[1], n_warm, cov["ret_60"],
                 time.time() - t)

    # 元数据（每列定义、窗口、依赖、证据卡路径、尺度不变校验）
    mf_path = cfg.META_DIR / "features_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}
    mf.setdefault("layers", {})
    mf["layers"][args.family] = {
        "name": spec["name"], "mechanism": spec["mechanism"],
        "window": spec["window"], "features": feats,
        "cs_columns": [f"{c}_cs" for c in feats],
        "definitions": spec["definitions"],
        "source_cols": spec["source_cols"],
        "scale_invariant_check": scale_report,
        "evidence_card": f"data/_meta/evidence_card_{args.family}.json",
        "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    mf["years"] = sorted({s["year"] for s in stats if s.get("status") != "skipped"} | set(mf.get("years", [])))
    mf["note"] = "面板按列增量扩展；已存在列不得原地改写语义。模型输入用 _cs 列。"
    mf_path.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")

    common.write_manifest("features", {
        "layer": "features", "family": args.family,
        "total_features": len(feats), "years": [s["year"] for s in stats],
        "scale_invariant": True, "schema_version": 1,
    })
    LOG.info("完成：族 %s / %d 年，耗时 %.1fs；manifest -> %s",
             args.family, len(stats), time.time() - t0, mf_path)
    (cfg.META_DIR / f"features_build_{args.family}.json").write_text(
        json.dumps({"family": args.family, "stats": stats,
                    "scale_invariant_max_rel": max(scale_report.values())},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
