"""A′ 族特征：残差动量（剥离市场与行业 beta 后的动量）。

为什么需要这一族（外部证据，见 docs/archive/2026-12-05/工作日志/01_外部证据调研与根基修订依据.md）
-----------------------------------------------------------------------------------
BigQuant（2015–2025 全 A，5487 只含退市）独立发现：价格动量最优参数 IC 均值 −0.032、
ICIR −0.244（显著反转），**但剥离市场/行业 Beta 后残差动量 ICIR 反转为 +0.15**，
与原始动量方向相反，"揭示 A 股的系统性收益驱动了表观的'反转'信号"。

本项目的 `01` §1.3 原始设计本来就是「L2 目标 = 剥离市场与交易块 beta 的残差收益」，
但 S0 第一族（A 原始动量）用**未剥离的原始动量**做检验，因此方向必然为负。
**A 族的证伪不能推论到残差动量**，本族补上这一步。

构造（固定，不因结果调整）
------------------------
两步滚动 OLS（用矩公式而非除法，保留个股 alpha——旧项目教训 #32）：
  step1: r_i = a + beta_mkt·r_mkt + e1，beta_mkt 为滚动 60 日协方差/方差
  step2: e1 = a' + beta_ind·r_ind + e2，beta_ind 为滚动 60 日协方差/方差
  残差序列 e2 = r_i − beta_mkt·r_mkt − beta_ind·r_ind
残差动量：对 (1+e2) 的对数累加序列做 k 期差分（等价于比值，尺度不变）。
beta 用**普通滚动窗口**而非滚动回归截距，残差不含 alpha 剥离。

字段
----
beta_mkt_60, beta_ind_60, mom5_resid_bi, mom20_resid_bi, mom60_resid_bi,
mom20_resid_mkt, resid_vol20

尺度不变：全部由比值/无量纲构成，满足 f(c·nav)=f(nav)；脚本自动校验。

用法： python scripts/pipeline/build_features_residual.py [--years ...] [--force]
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

LOG = common.get_logger("aprime", "build_features_a_prime.log")

from core.features.family_residual import (FEATS, BETA_WIN, BETA_MIN_OBS, WARMUP_DAYS, load_market_ret, load_industry_ret, compute, daily_stats, check_scale_invariance)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    mkt = load_market_ret()
    ind = load_industry_ret()
    ind_stack = ind.stack(future_stack=True)
    LOG.info("市场序列 %d 日；行业矩阵 %d 日 × %d", len(mkt), ind.shape[0], ind.shape[1])

    years = args.years or sorted(f.stem.split("_")[1]
                                 for f in cfg.FEATURES_DIR.glob("features_*.parquet"))
    stats, scale_report = [], None

    for y in years:
        t = time.time()
        # warmup：读本年 + 上一年（若上一年不足 WARMUP_DAYS 天则再往前一年）
        frames, need = [], WARMUP_DAYS
        yy = int(y) - 1          # warmup 只取更早的年份，当前年单独读
        while need > 0 and yy >= 2009:
            p = cfg.CLEAN_DIR / f"daily_{yy}.parquet"
            if p.exists():
                c = pd.read_parquet(p, columns=["code", "date", "pctChg",
                                                "is_suspended", "industry_name"])
                frames.append(c)
                need -= len(c)
            yy -= 1
        cur = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                              columns=["code", "date", "pctChg",
                                       "is_suspended", "industry_name"])
        frames.append(cur)
        raw = pd.concat(frames, ignore_index=True)
        raw = raw.copy()
        # 停牌日 pctChg 可能记 0（旧年份）或 NaN（新年份），统一成「连续序列记 0 +
        # 估计序列屏蔽」：ret 用于残差累计与净值连续，ret_est 只用于 beta/波动估计。
        raw["susp"] = (raw["is_suspended"].fillna(0).astype(bool) |
                       raw["pctChg"].isna()).to_numpy()
        raw["ret"] = raw["pctChg"].mask(raw["susp"], 0.0) / 100.0
        raw["rm"] = raw["date"].map(mkt).fillna(0.0)
        key = pd.MultiIndex.from_arrays([raw["date"], raw["industry_name"]])
        raw["ri"] = ind_stack.reindex(key).to_numpy()
        raw = raw.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
        raw["ri"] = raw["ri"].fillna(0.0)
        raw["ret_est"] = np.where(raw["susp"], np.nan, raw["ret"])
        raw["rm_est"] = np.where(raw["susp"], np.nan, raw["rm"])
        raw["ri_est"] = np.where(raw["susp"], np.nan, raw["ri"])

        if scale_report is None:
            codes = raw["code"].drop_duplicates().head(10).tolist()
            samp = raw[raw["code"].isin(codes)].copy().reset_index(drop=True)
            scale_report = check_scale_invariance(samp)
            LOG.info("尺度不变校验通过（10 只股票 × %d 行，nav×7.3 链路）：max_rel=%.2e",
                     len(samp), max(scale_report.values()))

        df = compute(raw)
        df = df[df["date"].str[:4] == y].copy()
        out_path = cfg.FEATURES_DIR / f"features_{y}.parquet"
        existing = pq.read_schema(out_path).names if out_path.exists() else []
        dup = [c for c in FEATS if c in existing]
        if dup and not args.force:
            LOG.warning("  %s 已存在 A′ 列 %s，跳过（用 --force 重算）", y, dup[:3])
            continue
        if out_path.exists():
            old = pd.read_parquet(out_path)
            for c in FEATS:
                if c in old.columns:
                    old = old.drop(columns=[c])
            merged = old.merge(df[["code", "date"] + FEATS], on=["code", "date"],
                               how="left", validate="one_to_one")
        else:
            merged = df[["code", "date"] + FEATS]
        merged.to_parquet(out_path, engine="pyarrow", compression="zstd", index=False)
        cov = {c: round(float(df[c].notna().mean()), 4) for c in FEATS}
        stats.append({"year": y, "rows": int(len(merged)),
                      "columns": int(merged.shape[1]), "coverage": cov,
                      "size_mb": round(out_path.stat().st_size / 1024 ** 2, 2),
                      "elapsed_s": round(time.time() - t, 1)})
        LOG.info("  %s: %7d 行 / %2d 列 / mom20_resid_bi 覆盖 %.3f / mom60 覆盖 %.3f (%.1fs)",
                 y, len(merged), merged.shape[1], cov["mom20_resid_bi"],
                 cov["mom60_resid_bi"], time.time() - t)

    mf_path = cfg.META_DIR / "features_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8")) if mf_path.exists() else {}
    mf.setdefault("layers", {})
    mf["layers"]["A_prime"] = {
        "name": "残差动量（剥市场+行业 beta）",
        "mechanism": ("A 股表观反转很大程度由系统性 beta 驱动；剥离后剩余的动量"
                      "可能才是信息扩散的真实体现（BigQuant 2015-2025 残差动量 ICIR +0.15）"),
        "window": BETA_WIN, "features": FEATS,
        "definitions": {
            "beta_mkt_60": "个股对市场等权收益的滚动 60 日 OLS beta",
            "beta_ind_60": "在剥离市场后，个股对所属行业等权收益的滚动 60 日 OLS beta",
            "mom5_resid_bi": "残差收益序列(剥市场+行业) 5 期累乘比值",
            "mom20_resid_bi": "同上 20 期",
            "mom60_resid_bi": "同上 60 期",
            "mom20_resid_mkt": "仅剥市场 beta 的残差 20 期动量",
            "resid_vol20": "残差收益 20 日滚动标准差",
        },
        "scale_invariant_check": scale_report,
        "evidence_card": "data/_meta/evidence_card_A_prime.json",
        "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    mf_path.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
    (cfg.META_DIR / "features_build_A_prime.json").write_text(
        json.dumps({"family": "A_prime", "stats": stats,
                    "scale_invariant_max_rel": max(scale_report.values()) if scale_report else None},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("完成 A′：%d 年，耗时 %.1fs", len(stats), time.time() - t0)


if __name__ == "__main__":
    main()
