"""构造 B 趋势年龄族（trend_age / age_since_local_low），增量写入 features 面板。

预注册定义见 02 §1.2（2026-12-03，看数据前定死）：
- trend_age：连续同向天数带符号（涨+跌-），变向重置为 ±1，|·|≤20 截断。纯因果。
- age_since_local_low：距过去 60 日窗口内 nav 最低点的交易日数（每日重算，
  低点随窗口滚动漂移，因果近似；非事后 zigzag 确认点）。窗口不足 60 日 NaN。

不训练模型、不构造前瞻标签。帧只含 T 日及之前信息。

用法： python scripts/pipeline/build_features_age.py [--years 2024] [--force]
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

LOG = common.get_logger("features_b", "build_features_b.log")

from core.features.family_age import (DEF, FEATS, SRC, WINDOW, compute, check_scale_invariance)


def load_year_with_warmup(year: str) -> tuple[pd.DataFrame, int]:
    cur = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{year}.parquet", columns=SRC)
    py = str(int(year) - 1)
    pp = cfg.CLEAN_DIR / f"daily_{py}.parquet"
    if pp.exists():
        prev = pd.read_parquet(pp, columns=SRC)
        n = len(prev)
        cur = pd.concat([prev, cur], ignore_index=True)
    else:
        n = 0
    return cur.sort_values(["code", "date"], kind="stable").reset_index(drop=True), n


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
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    all_years = sorted(f.stem.split("_")[1]
                       for f in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    years = args.years or all_years
    t0 = time.time()
    LOG.info("B 族：%d 特征，窗口 %d 日", len(FEATS), WINDOW)

    probe, _ = load_year_with_warmup(years[-1])
    codes = probe["code"].drop_duplicates().head(12).tolist()
    sample = probe[probe["code"].isin(codes)].copy().reset_index(drop=True)
    scale_err = check_scale_invariance(sample)
    LOG.info("尺度不变校验通过（12 只，c=7.3）：max_rel=%s", max(scale_err.values()))
    del probe, sample

    stats = []
    for y in years:
        t = time.time()
        df, n_warm = load_year_with_warmup(y)
        df = compute(df)
        df = df[df["date"].str[:4] == y].copy()
        cs_cols = add_cs(df, FEATS)
        new = df[["code", "date"] + FEATS + cs_cols].reset_index(drop=True)

        out = cfg.FEATURES_DIR / f"features_{y}.parquet"
        existing = pq.read_schema(out).names if out.exists() else []
        dup = [c for c in FEATS + cs_cols if c in existing]
        if dup and not args.force:
            LOG.warning("  %s 已存在 %s，跳过", y, dup)
            stats.append({"year": y, "status": "skipped"})
            continue
        if out.exists():
            old = pd.read_parquet(out)
            if len(old) != len(new) or not (old["code"].values == new["code"].values).all() \
                    or not (old["date"].values == new["date"].values).all():
                raise AssertionError(f"{y}: 键不一致，拒绝合并")
            drop = [c for c in FEATS + cs_cols if c in old.columns]
            if drop:
                old = old.drop(columns=drop)
            merged = pd.concat([old.reset_index(drop=True),
                                new[FEATS + cs_cols]], axis=1)
        else:
            merged = new
        merged.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
        cov = {c: round(float(new[c].notna().mean()), 4) for c in FEATS}
        stats.append({"year": y, "rows": int(len(merged)), "columns": int(merged.shape[1]),
                      "coverage": cov, "elapsed_s": round(time.time() - t, 1)})
        LOG.info("  %s: %7d 行 / %2d 列 / trend_age覆盖 %.3f / age覆盖 %.3f (%.1fs)",
                 y, len(merged), merged.shape[1], cov["trend_age"],
                 cov["age_since_local_low"], time.time() - t)

    mf_path = cfg.META_DIR / "features_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}
    mf.setdefault("layers", {})
    mf["layers"]["B"] = {
        "name": "趋势年龄", "mechanism": "阶段感知（目标3降级版），不做拐点预测",
        "window": WINDOW, "features": FEATS,
        "cs_columns": [f"{c}_cs" for c in FEATS],
        "definitions": DEF, "source_cols": SRC,
        "scale_invariant_check": scale_err,
        "evidence_card": "data/_meta/evidence_card_B.json",
        "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    mf["years"] = sorted({s["year"] for s in stats if s.get("status") != "skipped"}
                         | set(mf.get("years", [])))
    mf_path.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
    common.write_manifest("features_b", {
        "layer": "features_b", "family": "B", "features": FEATS,
        "years": [s["year"] for s in stats], "scale_invariant": True,
    })
    (cfg.META_DIR / "features_build_B.json").write_text(
        json.dumps({"family": "B", "stats": stats,
                    "scale_invariant_max_rel": max(scale_err.values())},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("完成 B 族 / %d 年，耗时 %.1fs", len(stats), time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
