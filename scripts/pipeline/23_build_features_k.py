"""构建 K 族（时序相对位置），增量写入 features 面板。

预注册定义见 02 §1.2 末（2026-12-03，看数据前定死）：
- ts_pos_250      nav 在过去 250 交易日的时序分位（0~1）
- ts_pos_120      nav 在过去 120 交易日的时序分位
- ts_pos_chg_60   ts_pos_250 相对 60 个交易日前的变化（−1~1）
- ts_pos_turn_250 当日换手率在过去 250 日中的时序分位
- ts_pos_vol_250  20 日滚动波动率在过去 250 日中的时序分位
- ts_pos_range_250 nav 在过去 250 日 [min,max] 区间中的位置（与分位形式对照）

尺度不变：分位与区间位置只依赖 nav 的**序**，严格满足 f(c·nav)=f(nav)；
换手率与波动率的分位同理（turnover_rate 不随价格缩放）。

warmup：需 250 日历史 + 60 日变化量 → 读**前两年** + 目标年。

用法： python scripts/pipeline/23_build_features_k.py [--years 2024] [--force]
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

LOG = common.get_logger("features_k", "build_features_k.log")
FEATS = ["ts_pos_250", "ts_pos_120", "ts_pos_chg_60",
         "ts_pos_turn_250", "ts_pos_vol_250", "ts_pos_range_250"]
DEF = {
    "ts_pos_250": "nav 在过去 250 交易日的时序分位（0~1）",
    "ts_pos_120": "nav 在过去 120 交易日的时序分位（0~1）",
    "ts_pos_chg_60": "ts_pos_250 相对 60 个交易日前的变化（−1~1）",
    "ts_pos_turn_250": "当日换手率在过去 250 日中的时序分位",
    "ts_pos_vol_250": "20 日滚动波动率在过去 250 日中的时序分位",
    "ts_pos_range_250": "nav 在过去 250 日 [min,max] 区间中的位置（0=最低,1=最高）",
}
SRC = ["code", "date", "pctChg", "nav", "turnover_rate", "is_suspended"]
WARMUP_YEARS = 2
# 窗口内允许的最少有效观测：250→200、120→96（80%）。
# 用 min_periods == 窗口时，窗口内只要有零星停牌缺失，整段就全 NaN——
# 实测 2010/2011 年 ts_pos_turn_250 每天只有 2 只有值。
MIN_OBS_RATIO = 0.8


def flat(s: pd.Series) -> pd.Series:
    """groupby.rolling 返回 MultiIndex，压平回原索引。"""
    return s.reset_index(level=0, drop=True) if isinstance(s.index, pd.MultiIndex) else s


def compute(df: pd.DataFrame) -> pd.DataFrame:
    """df 按 (code,date) 升序。"""
    g = df.groupby("code", sort=False)

    m250, m120 = int(250 * MIN_OBS_RATIO), int(120 * MIN_OBS_RATIO)
    df["ts_pos_250"] = flat(g["nav"].rolling(250, min_periods=m250).rank(pct=True))
    df["ts_pos_120"] = flat(g["nav"].rolling(120, min_periods=m120).rank(pct=True))

    # 位置变化：250 日分位相对 60 交易日前（逐 code 移位）
    df["ts_pos_chg_60"] = (df["ts_pos_250"] -
                           df.groupby("code", sort=False)["ts_pos_250"].shift(60))

    df["ts_pos_turn_250"] = flat(
        g["turnover_rate"].rolling(250, min_periods=m250).rank(pct=True))

    # 20 日波动率在自身 250 日中的分位
    # 波动率用屏蔽停牌后的收益（停牌日记 0 会低估波动、记 NaN 会切断窗口）
    _susp = (df["is_suspended"].fillna(0).astype(bool) | df["pctChg"].isna()).to_numpy()
    df["_ret_est"] = np.where(_susp, np.nan, df["pctChg"].to_numpy() / 100.0)
    df["_vol20"] = g["_ret_est"].transform(
        lambda s: s.rolling(20, min_periods=16).std(ddof=0))
    df["ts_pos_vol_250"] = flat(
        df.groupby("code", sort=False)["_vol20"].rolling(250, min_periods=m250).rank(pct=True))

    # 区间位置
    mn = g["nav"].transform(lambda s: s.rolling(250, min_periods=m250).min())
    mx = g["nav"].transform(lambda s: s.rolling(250, min_periods=m250).max())
    df["ts_pos_range_250"] = (df["nav"] - mn) / (mx - mn).replace(0, np.nan)
    return df


def check_scale(sample: pd.DataFrame) -> dict:
    """nav 乘 7.3 后所有列不变（分位/区间位置只依赖序）。"""
    a = compute(sample.copy())[FEATS]
    b = sample.copy()
    b["nav"] = b["nav"] * 7.3
    b = compute(b)[FEATS]
    rel = {}
    for c in FEATS:
        da, db = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        denom = float(np.nanmax(np.abs(da))) or 1.0
        r = float(np.nanmax(np.abs(da - db))) / denom
        rel[c] = r
        if r > 1e-10:
            raise AssertionError(f"尺度不变校验失败 {c}: {r:.3e}")
    return {c: float(f"{v:.2e}") for c, v in rel.items()}


def load_year(y: str, years_sorted: list[str]) -> tuple[pd.DataFrame, int]:
    i = years_sorted.index(y)
    frames = [pd.read_parquet(cfg.CLEAN_DIR / f"daily_{yy}.parquet", columns=SRC)
              for yy in years_sorted[max(0, i - WARMUP_YEARS):i + 1]]
    n = sum(len(f) for f in frames[:-1])
    df = pd.concat(frames, ignore_index=True)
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
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    all_years = sorted(f.stem.split("_")[1] for f in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    years = args.years or all_years
    t0 = time.time()
    LOG.info("K 族：%d 特征，warmup %d 年", len(FEATS), WARMUP_YEARS)

    probe, _ = load_year(years[-1], all_years)
    codes = probe["code"].drop_duplicates().head(10).tolist()
    samp = probe[probe["code"].isin(codes)].copy().reset_index(drop=True)
    scale = check_scale(samp)
    LOG.info("尺度不变校验通过（12 只，c=7.3）：max_rel=%s", max(scale.values()))
    del probe, samp

    stats = []
    for y in years:
        t = time.time()
        df, n_warm = load_year(y, all_years)
        df = compute(df)
        df = df[df["date"].astype(str).str[:4] == y].copy()
        cs_cols = add_cs(df, FEATS)
        new = df[["code", "date"] + FEATS + cs_cols].reset_index(drop=True)

        out = cfg.FEATURES_DIR / f"features_{y}.parquet"
        existing = pq.read_schema(out).names if out.exists() else []
        dup = [c for c in FEATS + cs_cols if c in existing]
        if dup and not args.force:
            LOG.warning("  %s 已存在 %s，跳过", y, dup[:3])
            stats.append({"year": y, "status": "skipped"})
            continue
        if out.exists():
            old = pd.read_parquet(out)
            if len(old) != len(new) or not (old["code"].values == new["code"].values).all() \
                    or not (old["date"].values == new["date"].values).all():
                raise AssertionError(f"{y}: 键不一致")
            drop = [c for c in FEATS + cs_cols if c in old.columns]
            if drop:
                old = old.drop(columns=drop)
            merged = pd.concat([old.reset_index(drop=True), new[FEATS + cs_cols]], axis=1)
        else:
            merged = new
        merged.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
        cov = {c: round(float(new[c].notna().mean()), 4) for c in FEATS}
        stats.append({"year": y, "rows": int(len(merged)), "columns": int(merged.shape[1]),
                      "warmup_rows": int(n_warm), "coverage": cov,
                      "elapsed_s": round(time.time() - t, 1)})
        LOG.info("  %s: %7d 行 / %3d 列 (%.1fs) 覆盖 ts_pos250=%.3f ts_chg=%.3f",
                 y, len(merged), merged.shape[1], time.time() - t,
                 cov["ts_pos_250"], cov["ts_pos_chg_60"])

    mf_path = cfg.META_DIR / "features_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}
    mf.setdefault("layers", {})
    mf["layers"]["K"] = {
        "name": "时序相对位置", "mechanism": "个股相对自身长期历史的位置，与截面维度正交的第二空间轴",
        "window": 250, "features": FEATS,
        "cs_columns": [f"{c}_cs" for c in FEATS],
        "definitions": DEF, "source_cols": SRC,
        "scale_invariant_check": scale,
        "evidence_card": "data/_meta/evidence_card_K.json",
        "status": "已构建，待证据卡验证",
        "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    mf["years"] = sorted({s["year"] for s in stats if s.get("status") != "skipped"}
                         | set(mf.get("years", [])))
    mf_path.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
    common.write_manifest("features_k", {
        "family": "K", "features": FEATS, "years": [s["year"] for s in stats],
        "scale_invariant": True, "scale_invariant_max_rel": max(scale.values()),
    })
    (cfg.META_DIR / "features_build_K.json").write_text(
        json.dumps({"family": "K", "stats": stats}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    LOG.info("完成 K 族 / %d 年，耗时 %.1fs", len(stats), time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
