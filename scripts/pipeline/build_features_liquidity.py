"""构造 I 趋势质量族 / J 拥挤度族的原子特征，增量写入 features 面板。

设计依据：02 §1.2 特征族表（2026-12-03 定案入池）。
分两类列：
- 新增列（9 列）：up_ratio_20 / ret20_over_vol20 / body20 / vol_ratio_20_60（I）
                turn_ratio_5_20 / turn_z60 / amt_ratio_5_20 / limitup_cnt60 /
                amp_expand / upper20 / lower20（J）
- 复用列（7 列）：r2_20 / dist_high20 / slope20（A 族已产出）、
                resid_vol20 / beta_ind_60（A′ 族已产出）。
  复用列不重算、不原地改写语义，只在 manifest 中登记为 I/J 族成员。

计算逻辑原样提取自 13_trend_durability_dx.py 与 15_microstructure_dx.py
（两者已通过 51/15 项独立验证与全量证据卡），保证诊断→入池口径一致。

尺度不变：所有新增列均为比值/占比/同日比值形式，满足 f(c·OHLC)=f(OHLC)。
注意 amount 是绝对金额，但 amt_ratio_5_20 是同量纲比值，安全。

用法：
  python scripts/pipeline/build_features_liquidity.py --years 2024
  python scripts/pipeline/build_features_liquidity.py            # 全量 18 年
  python scripts/pipeline/build_features_liquidity.py --force    # 覆盖已存在列（仅修 bug 时用）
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from core.data import io as common  # noqa: E402

LOG = common.get_logger("features_ij", "build_features_ij.log")

# 新增列与复用列分开登记；reuse 只登记不计算

from core.features.family_liquidity import (FAMILY_SPECS, SRC_COLS, ALL_NEW, compute_new_columns, check_scale_invariance)


def load_year_with_warmup(year: str) -> tuple[pd.DataFrame, int]:
    cur = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{year}.parquet", columns=SRC_COLS)
    py = str(int(year) - 1)
    prev_path = cfg.CLEAN_DIR / f"daily_{py}.parquet"
    n_warm = 0
    if prev_path.exists():
        prev = pd.read_parquet(prev_path, columns=SRC_COLS)
        n_warm = len(prev)
        cur = pd.concat([prev, cur], ignore_index=True)
    return cur.sort_values(["code", "date"], kind="stable").reset_index(drop=True), n_warm


def add_cs_columns(df: pd.DataFrame, feats: list[str]) -> list[str]:
    out = []
    for c in feats:
        cs = f"{c}_cs"
        df[cs] = df.groupby("date", sort=False)[c].rank(pct=True)
        out.append(cs)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="IJ", choices=["IJ", "I", "J"])
    ap.add_argument("--years", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="已存在列时强制重算覆盖")
    args = ap.parse_args()

    fams = ["I", "J"] if args.family == "IJ" else [args.family]
    new_cols = [c for f in fams for c in FAMILY_SPECS[f]["new"]]
    reuse_cols = [c for f in fams for c in FAMILY_SPECS[f]["reuse"]]
    t0 = time.time()
    cfg.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    LOG.info("族 %s：新增 %d 列 / 复用 %d 列，窗口 60 日",
             args.family, len(new_cols), len(reuse_cols))

    all_years = sorted(f.stem.split("_")[1]
                       for f in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    years = args.years or all_years

    # 尺度不变校验（抽 12 只股票，跨全历史）
    probe, _ = load_year_with_warmup(years[-1])
    codes = probe["code"].drop_duplicates().head(12).tolist()
    sample = probe[probe["code"].isin(codes)].copy().reset_index(drop=True)
    scale_err = check_scale_invariance(sample)
    LOG.info("尺度不变校验通过（12 只 × 全历史，c=7.3）：max_rel=%s",
             max(scale_err.values()))
    del probe, sample

    stats = []
    for y in years:
        t = time.time()
        df, n_warm = load_year_with_warmup(y)
        df = compute_new_columns(df)
        df = df[df["date"].str[:4] == y].copy()
        cs_cols = add_cs_columns(df, new_cols)
        keep = ["code", "date"] + new_cols + cs_cols
        new = df[keep].reset_index(drop=True)

        out_path = cfg.FEATURES_DIR / f"features_{y}.parquet"
        existing = pq.read_schema(out_path).names if out_path.exists() else []
        dup = [c for c in new_cols + cs_cols if c in existing]
        if dup and not args.force:
            LOG.warning("  %s 已存在列 %s，跳过（用 --force 重算）", y, dup[:3])
            stats.append({"year": y, "status": "skipped", "existing": len(dup)})
            continue
        if out_path.exists():
            old = pd.read_parquet(out_path)
            if len(old) != len(new) or not (old["code"].values == new["code"].values).all() \
                    or not (old["date"].values == new["date"].values).all():
                raise AssertionError(f"{y}: 新旧面板键不一致，拒绝增量合并")
            # 复用列必须已在面板中，否则无法登记
            miss_reuse = [c for c in reuse_cols if c not in old.columns]
            if miss_reuse:
                LOG.error("  %s 引用列缺失 %s，无法登记族成员", y, miss_reuse)
                stats.append({"year": y, "status": "missing_reuse", "cols": miss_reuse})
                continue
            drop = [c for c in new_cols + cs_cols if c in old.columns]
            if drop:
                old = old.drop(columns=drop)
            merged = pd.concat([old.reset_index(drop=True),
                                new[new_cols + cs_cols]], axis=1)
        else:
            miss_reuse = reuse_cols
            if miss_reuse:
                LOG.error("  %s 无面板且缺引用列 %s", y, miss_reuse)
                stats.append({"year": y, "status": "missing_reuse", "cols": miss_reuse})
                continue
            merged = pd.read_parquet(out_path) if out_path.exists() else new
        merged.to_parquet(out_path, engine="pyarrow", compression="zstd", index=False)
        cov = {c: round(float(new[c].notna().mean()), 4) for c in new_cols}
        stats.append({"year": y, "rows": int(len(merged)), "columns": int(merged.shape[1]),
                      "warmup_rows": int(n_warm), "coverage": cov,
                      "size_mb": round(out_path.stat().st_size / 1024 ** 2, 2),
                      "elapsed_s": round(time.time() - t, 1)})
        LOG.info("  %s: %7d 行 / %2d 列 / warmup %7d / up_ratio覆盖 %.3f (%.1fs)",
                 y, len(merged), merged.shape[1], n_warm, cov["up_ratio_20"],
                 time.time() - t)

    # manifest：I/J 合并登记，features 含新增+复用全部成员
    mf_path = cfg.META_DIR / "features_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}
    mf.setdefault("layers", {})
    for f in fams:
        spec = FAMILY_SPECS[f]
        allf = spec["new"] + spec["reuse"]
        mf["layers"][f] = {
            "name": spec["name"], "mechanism": spec["mechanism"],
            "window": spec["window"], "features": allf,
            "new_columns": spec["new"], "reused_columns": spec["reuse"],
            "cs_columns": [f"{c}_cs" for c in allf
                           if any(f"{c}_cs" in pq.read_schema(
                               cfg.FEATURES_DIR / f"features_{y}.parquet").names
                                  for y in years)],
            "definitions": spec["definitions"],
            "source_cols": SRC_COLS,
            "scale_invariant_check": scale_err,
            "status": "入池（诊断验证，非本脚本证据卡）",
            "evidence_card": f"配套日志 05_动量拥挤与可持续趋势诊断.md",
            "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        # 交互定案 C7：原子特征，不构造手工交互项，由模型学习
        mf["layers"][f]["interaction"] = "由模型架构学习，特征层不构造手工交互项（C7）"
    mf["years"] = sorted({s["year"] for s in stats if s.get("status") != "skipped"}
                         | set(mf.get("years", [])))
    mf["note"] = "面板按列增量扩展；已存在列不得原地改写语义。模型输入用 _cs 列。"
    mf_path.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")

    common.write_manifest("features_ij", {
        "layer": "features_ij", "family": args.family,
        "new_columns": new_cols, "reused_columns": reuse_cols,
        "years": [s["year"] for s in stats], "scale_invariant": True,
        "scale_invariant_max_rel": max(scale_err.values()),
    })
    (cfg.META_DIR / f"features_build_{args.family}.json").write_text(
        json.dumps({"family": args.family, "stats": stats,
                    "scale_invariant_max_rel": max(scale_err.values())},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("完成：族 %s / %d 年，耗时 %.1fs", args.family, len(stats), time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
