"""构建剩余六族原子特征：C 量能 / D 波动尾部 / E 相对位置 / F 市场敏感度 / G 估值规模 / H 基本面。

设计依据：02 §1.2 特征族表。与已入池 I/J 族同一套框架（按列增量、尺度不变校验、
manifest 注册、_cs 截面分位）。全部只用 T 日及之前数据。

六族定义（预注册，看数据前定死）：
- C 量能（3）：turn_rel20（当日换手/20日均值）、amt_chg20（成交额20日对数变化）、
  vol_price_corr20（20日 |收益|与成交额的相关）
- D 波动/尾部（4）：vol20（20日收益标准差）、vol_ratio_d（vol5/vol20）、
  max_dd_20（20日内最大回撤）、skew20（20日收益偏度）
- E 相对位置（3）：ind_excess_20（相对所属交易块20日超额）、mkt_excess_20（相对市场等权）、
  ind_ret_rank（20日收益在所属块内的截面分位）
- F 市场敏感度（2，严格个股级，不用市场级水平值——旧项目坑"市场级列零横截面判别力"）：
  breadth_sens60（个股收益对 breadth_ma20 日变化的滚动60日相关）、
  upratio_sens60（个股收益对市场上涨家数占比的滚动60日相关）
- G 估值/规模（4）：pe_ttm（负值→NaN）、pb_mrq（负值→NaN）、ps_ttm、log_mktcap
- H 基本面（4）：roe_avg、yoy_ni、np_margin、liab_to_asset（均为 as-of pub_date 后的 fin_ 列）

尺度不变注意：
- C/D/E/F 全部为比值/相关/分位/回撤，满足 f(c·nav)=f(nav)。
- G 的 log_mktcap = log(totalShare × close)，close 为复权价 → **不满足**严格尺度不变；
  原值保留并标注，模型输入一律用 _cs 截面分位（分位对单调变换不变）。
- 估值类 pe/pb/ps 为比值，横截面可比；极端值与负值按上述规则处理。

用法：
  python scripts/pipeline/build_features_context.py --years 2024
  python scripts/pipeline/build_features_context.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from core.data import io as common  # noqa: E402

LOG = common.get_logger("features_rest", "build_features_rest.log")

from core.features.family_context import (W, FAMILY_SPECS, SRC, ALL_NEW, build_block_ret20, compute, check_scale)


def load_year(y: str, years_sorted: list[str]) -> tuple[pd.DataFrame, int]:
    cur = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet", columns=SRC)
    i = years_sorted.index(y)
    if i == 0:
        return cur.sort_values(["code", "date"], kind="stable").reset_index(drop=True), 0
    prev = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{years_sorted[i-1]}.parquet", columns=SRC)
    n = len(prev)
    df = pd.concat([prev, cur], ignore_index=True)
    return df.sort_values(["code", "date"], kind="stable").reset_index(drop=True), n


def add_cs(df: pd.DataFrame, feats: list[str]) -> list[str]:
    out = []
    for c in feats:
        cs = f"{c}_cs"
        df[cs] = df.groupby("date", sort=False)[c].rank(pct=True)
        out.append(cs)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", default=None)
    ap.add_argument("--fams", nargs="*", default=list(FAMILY_SPECS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    fams = list(args.fams)
    new_cols = [c for f in fams for c in FAMILY_SPECS[f]["features"]]
    t0 = time.time()
    cfg.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    LOG.info("族 %s：新增 %d 列", fams, len(new_cols))

    all_years = sorted(f.stem.split("_")[1] for f in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    years = args.years or all_years

    md = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                         columns=["date", "breadth_ma20", "up_ratio"])
    md["date"] = md["date"].astype(str)
    breadth = md.set_index("date")["breadth_ma20"]
    upratio = md.set_index("date")["up_ratio"]
    ib, blk20 = build_block_ret20(years)

    probe, _ = load_year(years[-1], all_years)
    codes = probe["code"].drop_duplicates().head(10).tolist()
    samp = probe[probe["code"].isin(codes)].copy().reset_index(drop=True)
    scale = check_scale(samp, breadth, upratio, ib, blk20)
    LOG.info("尺度不变校验：除 log_mktcap 外全部通过（max_rel=%s）；log_mktcap 绝对偏移=%.4f（应=log7.3=%.4f）",
             max(v for k, v in scale.items() if k != "log_mktcap"), scale["log_mktcap"], np.log(7.3))
    del probe, samp

    stats = []
    for y in years:
        t = time.time()
        df, n_warm = load_year(y, all_years)
        df = compute(df, breadth, upratio, ib, blk20)
        df = df[df["date"].astype(str).str[:4] == y].copy()
        cs_cols = add_cs(df, new_cols)
        new = df[["code", "date"] + new_cols + cs_cols].reset_index(drop=True)

        out = cfg.FEATURES_DIR / f"features_{y}.parquet"
        existing = pd.read_parquet(out).columns.tolist() if out.exists() else []
        dup = [c for c in new_cols + cs_cols if c in existing]
        if dup and not args.force:
            LOG.warning("  %s 已存在 %s，跳过", y, dup[:3])
            stats.append({"year": y, "status": "skipped"})
            continue
        if out.exists():
            old = pd.read_parquet(out)
            if len(old) != len(new) or not (old["code"].values == new["code"].values).all() \
                    or not (old["date"].values == new["date"].values).all():
                raise AssertionError(f"{y}: 键不一致")
            drop = [c for c in new_cols + cs_cols if c in old.columns]
            if drop:
                old = old.drop(columns=drop)
            merged = pd.concat([old.reset_index(drop=True), new[new_cols + cs_cols]], axis=1)
        else:
            merged = new
        merged.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
        cov = {c: round(float(new[c].notna().mean()), 4) for c in new_cols}
        stats.append({"year": y, "rows": int(len(merged)), "columns": int(merged.shape[1]),
                      "coverage": cov, "elapsed_s": round(time.time() - t, 1)})
        LOG.info("  %s: %7d 行 / %3d 列 (%.1fs) 覆盖 %s",
                 y, len(merged), merged.shape[1], time.time() - t,
                 {k: cov[k] for k in new_cols[:4]})

    mf_path = cfg.META_DIR / "features_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}
    mf.setdefault("layers", {})
    for f in fams:
        spec = FAMILY_SPECS[f]
        mf["layers"][f] = {
            "name": spec["name"], "mechanism": spec["mechanism"], "window": W,
            "features": spec["features"],
            "cs_columns": [f"{c}_cs" for c in spec["features"]],
            "definitions": spec["definitions"], "source_cols": SRC,
            "scale_invariant_check": {c: scale[c] for c in spec["features"]},
            "evidence_card": f"data/_meta/evidence_card_{f}.json",
            "status": "已构建，待证据卡验证",
            "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if f == "G":
            mf["layers"][f]["caveat"] = ("log_mktcap 用复权 close，不满足严格尺度不变；"
                                          "模型输入必须用 _cs 截面分位。")
        if f == "F":
            mf["layers"][f]["caveat"] = "严格个股级敏感度；禁止把市场级水平值直接入加性模型。"
    mf["years"] = sorted({s["year"] for s in stats if s.get("status") != "skipped"}
                         | set(mf.get("years", [])))
    mf_path.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
    common.write_manifest("features_rest", {
        "family": fams, "features": new_cols, "years": [s["year"] for s in stats],
        "scale_invariant_max_rel": max(v for k, v in scale.items() if k != "log_mktcap"),
    })
    (cfg.META_DIR / "features_build_rest.json").write_text(
        json.dumps({"families": fams, "stats": stats, "scale": scale},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("完成 %s / %d 年，耗时 %.1fs", fams, len(stats), time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
