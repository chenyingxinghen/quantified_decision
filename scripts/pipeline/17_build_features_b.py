"""构造 B 趋势年龄族（trend_age / age_since_local_low），增量写入 features 面板。

预注册定义见 02 §1.2（2026-12-03，看数据前定死）：
- trend_age：连续同向天数带符号（涨+跌-），变向重置为 ±1，|·|≤20 截断。纯因果。
- age_since_local_low：距过去 60 日窗口内 nav 最低点的交易日数（每日重算，
  低点随窗口滚动漂移，因果近似；非事后 zigzag 确认点）。窗口不足 60 日 NaN。

不训练模型、不构造前瞻标签。帧只含 T 日及之前信息。

用法： python scripts/pipeline/17_build_features_b.py [--years 2024] [--force]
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

LOG = common.get_logger("features_b", "build_features_b.log")

FEATS = ["trend_age", "age_since_local_low"]
DEF = {
    "trend_age": "连续同向天数带符号（收盘涨+ / 跌-），变向重置 ±1，|·|≤20（run-length，纯因果）",
    "age_since_local_low": "距过去 60 日窗口内 nav 最低交易日的天数（每日重算，因果近似，非事后确认点）",
}
SRC = ["code", "date", "pctChg", "nav"]
WINDOW = 60


def compute(df: pd.DataFrame) -> pd.DataFrame:
    """df 按 (code,date) 升序，返回含两列的 df。"""
    g = df.groupby("code", sort=False)

    # --- trend_age：连续同向 run-length ---
    up = (df["pctChg"] > 0).astype(np.int8)
    dn = (df["pctChg"] < 0).astype(np.int8)
    # 每次符号改变（含由0/持平转同向）视作新 run 起点
    sign = np.sign(df["pctChg"].to_numpy())
    prev_sign = pd.Series(sign, index=df.index).groupby(df["code"], sort=False).shift(1).fillna(0)
    # 与前一日符号不同 → 新 run 起点
    new_run = pd.Series(sign != prev_sign.to_numpy(), index=df.index)
    grp = (df["code"] != df["code"].shift(1)).cumsum()
    run_id = new_run.groupby(grp).cumsum()
    # 在每个 code × run 内累计同号天数；用 sign 的正负给符号
    run_len = pd.Series(1, index=df.index).groupby(
        [df["code"], run_id], sort=False).cumsum().clip(upper=20)
    df["trend_age"] = (run_len * np.where(sign != 0, sign, 0)).astype(np.float64)
    df.loc[sign == 0, "trend_age"] = 0.0

    # --- age_since_local_low：距滚动 60 日最低点天数 ---
    # 逐 code 计算：argmin 位置相对当前行的距离。用 rolling.apply(raw=True) 得
    # 当前窗口内最低值的相对位置，再换算天数 = 59 - argmin。
    def argmin_age(arr: np.ndarray) -> float:
        v = arr[-1]
        if np.isnan(v):
            return np.nan
        a = arr[~np.isnan(arr)]
        if len(a) == 0:
            return np.nan
        # 最低值可能并列，取最靠后的（最新低点，更保守）
        k = len(a) - 1 - int(np.argmin(a[::-1]))
        return float(len(a) - 1 - k)

    age = g["nav"].rolling(WINDOW, min_periods=WINDOW).apply(argmin_age, raw=True) \
        .reset_index(level=0, drop=True)
    df["age_since_local_low"] = age.to_numpy(dtype=float)
    return df


def check_scale_invariance(sample: pd.DataFrame) -> dict:
    """nav 乘常数后两列不变（均为计数/相对位置，与 nav 尺度无关）。"""
    a = compute(sample.copy())[FEATS]
    b = sample.copy()
    b["nav"] = b["nav"] * 7.3
    b = compute(b)[FEATS]
    rel = {}
    for c in FEATS:
        da, db = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
        denom = float(np.nanmax(np.abs(da))) or 1.0
        diff = float(np.nanmax(np.abs(da - db)))
        rel[c] = diff / denom
        if rel[c] > 1e-9:
            raise AssertionError(f"尺度不变校验失败 {c}: {rel[c]:.3e}")
    return {c: float(f"{v:.2e}") for c, v in rel.items()}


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
