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
  python scripts/pipeline/20_build_features_rest.py --years 2024
  python scripts/pipeline/20_build_features_rest.py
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
from scripts import common  # noqa: E402

LOG = common.get_logger("features_rest", "build_features_rest.log")
W = 60

FAMILY_SPECS = {
    "C": {
        "name": "量能",
        "mechanism": "信息扩散需要成交配合；量价配合度是扩散强度的直接观测。",
        "features": ["turn_rel20", "amt_chg20", "vol_price_corr20"],
        "definitions": {
            "turn_rel20": "当日换手率 / 20 日换手率均值（相对水平，非 5/20 比）",
            "amt_chg20": "log(成交额20日均值 / 成交额60日均值)（放量程度，同量纲比值）",
            "vol_price_corr20": "|日收益| 与成交额的 20 日滚动相关（量价配合）",
        },
    },
    "D": {
        "name": "波动/尾部",
        "mechanism": "突变不可测，但脆弱性可观测：波动水平、波动扩张、回撤深度、收益偏度是脆弱性的代理。",
        "features": ["vol20", "vol_ratio_d", "max_dd_20", "skew20"],
        "definitions": {
            "vol20": "20 日 pctChg 标准差",
            "vol_ratio_d": "5 日收益标准差 / 20 日收益标准差（波动扩张）",
            "max_dd_20": "过去 20 日内最大回撤（窗口内 nav 相对其运行最高点的最深跌幅）",
            "skew20": "20 日收益偏度",
        },
    },
    "E": {
        "name": "相对位置",
        "mechanism": "残差收益的直接输入：剥离所属交易块与市场后的个股相对强弱。",
        "features": ["ind_excess_20", "mkt_excess_20", "ind_ret_rank"],
        "definitions": {
            "ind_excess_20": "个股 20 日收益 − 所属交易块 20 日等权收益",
            "mkt_excess_20": "个股 20 日收益 − 全市场等权 20 日收益",
            "ind_ret_rank": "个股 20 日收益在所属交易块内的当日截面分位（0~1）",
        },
    },
    "F": {
        "name": "市场敏感度",
        "mechanism": "市场状态对个股的作用是异质的，因此只能用个股级敏感度，不能用市场级水平值"
                     "（后者每天对所有股票同值，加性模型里只贡献常数，零横截面判别力）。",
        "features": ["breadth_sens60", "upratio_sens60"],
        "definitions": {
            "breadth_sens60": "个股日收益对 breadth_ma20 日变化的 60 日滚动相关",
            "upratio_sens60": "个股日收益对市场上涨家数占比的 60 日滚动相关",
        },
    },
    "G": {
        "name": "估值/规模",
        "mechanism": "控制风格暴露：估值与规模是横截面上最稳定的风格维度。",
        "features": ["pe_ttm", "pb_mrq", "ps_ttm", "log_mktcap"],
        "definitions": {
            "pe_ttm": "市盈率 TTM，负值（亏损）置 NaN；原值保留，模型用 _cs",
            "pb_mrq": "市净率 MRQ，负值置 NaN",
            "ps_ttm": "市销率 TTM",
            "log_mktcap": "log(fin_totalShare × close)；close 为复权价，**不满足严格尺度不变**，模型输入用 _cs",
        },
    },
    "H": {
        "name": "基本面",
        "mechanism": "低频质量暴露；按 pub_date as-of 取用，防前视。",
        "features": ["roe_avg", "yoy_ni", "np_margin", "liab_to_asset"],
        "definitions": {
            "roe_avg": "净资产收益率（fin_roeAvg，as-of pub_date）",
            "yoy_ni": "净利润同比增速（fin_YOYNI）",
            "np_margin": "净利率（fin_npMargin）",
            "liab_to_asset": "资产负债率（fin_liabilityToAsset）",
        },
    },
    "L": {
        "name": "流动性与风险状态",
        "mechanism": "停牌与 ST 是可观测的流动性/风险状态，设计明确列为模型输入；"
                     "它们不是收益预测源，而是让模型区分「价格信号在不可交易状态下失效」。",
        "features": ["stale_days", "is_st"],
        "definitions": {
            "stale_days": "连续停牌交易日数（全历史累计，当日停牌则 ≥1）",
            "is_st": "当日是否 ST（0/1，来自涨跌停限价表的 as-of 记录）",
        },
    },
}
ALL_NEW = [c for s in FAMILY_SPECS.values() for c in s["features"]]

SRC = ["code", "date", "pctChg", "turnover_rate", "amount", "close", "high", "low",
       "industry_name", "peTTM", "pbMRQ", "psTTM", "fin_totalShare",
       "fin_roeAvg", "fin_YOYNI", "fin_npMargin", "fin_liabilityToAsset",
       "is_suspended", "stale_days", "is_st"]


def roll_corr(df: pd.DataFrame, code_col: str, xcol: str, ycol: str,
              w: int, minp: int) -> np.ndarray:
    """按 code 分组的两列滚动相关（矩公式）。

    先按「成对有效」屏蔽：任一侧缺失时两侧同时置 NaN，使均值/方差/协方差
    取自**同一个样本**；否则各统计量各自 min_periods，协方差不再是同一个
    样本上的协方差（缺失多时相关系数会失真）。
    """
    x = pd.Series(np.where(df[xcol].notna() & df[ycol].notna(),
                           df[xcol], np.nan), index=df.index)
    y = pd.Series(np.where(df[xcol].notna() & df[ycol].notna(),
                           df[ycol], np.nan), index=df.index)
    gx = x.groupby(df[code_col], sort=False)
    gy = y.groupby(df[code_col], sort=False)
    mx = gx.transform(lambda s: s.rolling(w, min_periods=minp).mean())
    my = gy.transform(lambda s: s.rolling(w, min_periods=minp).mean())
    sxx = gx.transform(lambda s: s.rolling(w, min_periods=minp).var(ddof=0))
    syy = gy.transform(lambda s: s.rolling(w, min_periods=minp).var(ddof=0))
    sxy = (x * y).groupby(df[code_col], sort=False).transform(
        lambda s: s.rolling(w, min_periods=minp).mean())
    denom = np.sqrt(sxx.to_numpy() * syy.to_numpy())
    return (sxy.to_numpy() - mx.to_numpy() * my.to_numpy()) / np.where(
        denom == 0, np.nan, denom)


def fast_maxdd(arr: np.ndarray, w: int = 20) -> np.ndarray:
    """窗口内最大回撤（nav/运行最高 - 1 的最小值）。向量化：sliding_window_view。"""
    n = len(arr)
    out = np.full(n, np.nan)
    if n < w:
        return out
    logv = np.log(np.clip(arr, 1e-12, None))
    sw = np.lib.stride_tricks.sliding_window_view(logv, w)      # (n-w+1, w)
    run_max = np.maximum.accumulate(sw, axis=1)
    out[w - 1:] = np.expm1((sw - run_max).min(axis=1))
    return out


def build_block_ret20(years: list[str]):
    """返回 (ib 块归属, blk20: _d/_block/block_ret20)。

    块 20 日收益 = 行业 20 日等权收益按**当日**块归属聚合。
    不依赖 block_id 跨期编号连续（聚类每周重编号，跨期 pivot 会错配）。
    """
    ib = pd.read_parquet(cfg.BLOCKS_DIR / "industry_block.parquet")
    ib["date"] = ib["date"].astype(str)
    frames = []
    for y in years:
        d = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{y}.parquet",
                            columns=["date", "industry_name", "pctChg", "is_tradable"])
        d = d[(d["is_tradable"] == 1) & d["industry_name"].notna() & d["pctChg"].notna()]
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["ret"] = d["pctChg"] / 100.0
    ind = d.groupby(["date", "industry_name"], sort=False)["ret"] \
        .mean().unstack("industry_name").sort_index()
    ind.index = ind.index.astype(str)
    ind20 = (1.0 + ind).rolling(20, min_periods=20).apply(np.prod, raw=True) - 1.0

    mapw = ib.pivot_table(index="date", columns="industry_name",
                          values="block_id", aggfunc="first")
    all_d = sorted(ind.index)
    mapw = mapw.reindex(all_d).ffill()

    long = ind20.stack(future_stack=True).rename("r20").reset_index()
    long.columns = ["_d", "industry_name", "r20"]
    mp = mapw.stack(future_stack=True).rename("_block").reset_index()
    mp.columns = ["_d", "industry_name", "_block"]
    m = long.merge(mp, on=["_d", "industry_name"], how="left")
    m["_block"] = pd.to_numeric(m["_block"], errors="coerce").astype(float)
    blk20 = m.groupby(["_d", "_block"], sort=False)["r20"].mean().reset_index()
    blk20 = blk20.rename(columns={"r20": "block_ret20"})
    return ib, blk20


def compute(df: pd.DataFrame, breadth: pd.Series, upratio: pd.Series,
            ib: pd.DataFrame, blk20: pd.DataFrame) -> pd.DataFrame:
    """df 按 (code,date) 升序。返回含六族新列的面板。"""
    g = df.groupby("code", sort=False)
    df["ret_1"] = df["pctChg"] / 100.0
    # 估计用收益：停牌日置 NaN，避免旧年份记 0、新年份记 NaN 造成的口径差
    _susp = (df["is_suspended"].fillna(0).astype(bool) | df["pctChg"].isna()).to_numpy()
    df["_ret_est"] = pd.Series(np.where(_susp, np.nan, df["ret_1"]), index=df.index)
    df["nav"] = (1.0 + df["ret_1"].mask(_susp, 0.0)).groupby(df["code"], sort=False).cumprod()
    g = df.groupby("code", sort=False)          # nav 赋值后重建，避免取不到新列

    # ---------- C 量能 ----------
    tr20 = g["turnover_rate"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["turn_rel20"] = df["turnover_rate"] / tr20.replace(0, np.nan)
    am20 = g["amount"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    am60 = g["amount"].transform(lambda s: s.rolling(60, min_periods=40).mean())
    ratio_amt = am20 / am60.replace(0, np.nan)
    df["amt_chg20"] = np.log(ratio_amt.where(ratio_amt > 0))
    df["_absret"] = df["_ret_est"].abs()
    df["vol_price_corr20"] = roll_corr(df, "code", "_absret", "amount", 20, 16)

    # ---------- D 波动/尾部 ----------
    df["vol20"] = g["_ret_est"].transform(lambda s: s.rolling(20, min_periods=16).std(ddof=0))
    v5 = g["_ret_est"].transform(lambda s: s.rolling(5, min_periods=4).std(ddof=0))
    df["vol_ratio_d"] = v5 / df["vol20"].replace(0, np.nan)
    df["skew20"] = g["_ret_est"].transform(lambda s: s.rolling(20, min_periods=16).skew())
    # max_dd_20：逐股票向量化
    dd = np.full(len(df), np.nan)
    nav_arr = df["nav"].to_numpy(dtype=float)
    for idx in g.indices.values():          # 位置索引，不依赖 RangeIndex
        dd[idx] = fast_maxdd(nav_arr[idx], 20)
    df["max_dd_20"] = dd

    # ---------- E 相对位置 ----------
    # 个股 20 日收益
    df["_ret20"] = df["nav"] / g["nav"].shift(20) - 1.0
    # 块归属（as-of ffill）：(date, industry) → block_id，用 merge 避免重复键 reindex 扩展
    ib_s = ib.copy()
    ib_s["date"] = ib_s["date"].astype(str)
    df["_d"] = df["date"].astype(str)
    all_d = sorted(df["_d"].unique())
    mapw = ib_s.pivot_table(index="date", columns="industry_name",
                            values="block_id", aggfunc="first")
    mapw = mapw.reindex(all_d).ffill()
    map_long = mapw.stack(future_stack=True).rename("block_id").reset_index()
    map_long.columns = ["_d", "industry_name", "block_id"]
    df = df.merge(map_long, on=["_d", "industry_name"], how="left", sort=False)
    df = df.rename(columns={"block_id": "_block"}).reset_index(drop=True)

    # 块 20 日收益：按当日块归属聚合（不依赖跨期编号）
    df["_block"] = pd.to_numeric(df["_block"], errors="coerce").astype(float)
    df = df.merge(blk20, on=["_d", "_block"], how="left", sort=False).reset_index(drop=True)
    df["ind_excess_20"] = df["_ret20"] - df["block_ret20"]

    # 市场等权 20 日收益
    mkt = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet",
                          columns=["date", "mkt_ret_ew"])
    mkt["date"] = mkt["date"].astype(str)
    ms = mkt.set_index("date")["mkt_ret_ew"].reindex(all_d).fillna(0.0)
    mnav20 = (1.0 + ms).rolling(20, min_periods=20).apply(np.prod, raw=True) - 1.0
    df["mkt_excess_20"] = df["_ret20"].to_numpy() - df["_d"].map(mnav20).to_numpy()

    # 块内截面分位
    df["ind_ret_rank"] = df.groupby(["_d", "_block"], sort=False)["_ret20"] \
        .rank(pct=True).to_numpy()

    # ---------- F 市场敏感度（统一走 roll_corr，个股级）----------
    df["_br"] = df["_d"].map(breadth.diff()).to_numpy()
    df["_up"] = df["_d"].map(upratio).to_numpy()
    df["breadth_sens60"] = roll_corr(df, "code", "_ret_est", "_br", 60, 40)
    df["upratio_sens60"] = roll_corr(df, "code", "_ret_est", "_up", 60, 40)

    # ---------- G 估值/规模 ----------
    df["pe_ttm"] = pd.to_numeric(df["peTTM"], errors="coerce").where(lambda s: s > 0)
    df["pb_mrq"] = pd.to_numeric(df["pbMRQ"], errors="coerce").where(lambda s: s > 0)
    df["ps_ttm"] = pd.to_numeric(df["psTTM"], errors="coerce")
    ts = pd.to_numeric(df["fin_totalShare"], errors="coerce")
    mc = ts * df["close"]
    df["log_mktcap"] = np.log(mc.where(mc > 0))

    # ---------- H 基本面 ----------
    df["roe_avg"] = pd.to_numeric(df["fin_roeAvg"], errors="coerce")
    df["yoy_ni"] = pd.to_numeric(df["fin_YOYNI"], errors="coerce")
    df["np_margin"] = pd.to_numeric(df["fin_npMargin"], errors="coerce")
    df["liab_to_asset"] = pd.to_numeric(df["fin_liabilityToAsset"], errors="coerce")

    # ---------- L 流动性与风险状态 ----------
    df["stale_days"] = pd.to_numeric(df["stale_days"], errors="coerce").astype("float64")
    df["is_st"] = pd.to_numeric(df["is_st"], errors="coerce").fillna(0).astype("float64")

    return df


def check_scale(sample: pd.DataFrame, breadth: pd.Series, upratio: pd.Series,
                ib: pd.DataFrame, blk20: pd.DataFrame) -> dict:
    """OHLC/amount 乘常数后，除 log_mktcap 外所有列不变。"""
    scale_cols = ["close", "high", "low", "amount"]
    a = compute(sample.copy(), breadth, upratio, ib, blk20)
    b_df = sample.copy()
    for c in scale_cols:
        b_df[c] = b_df[c] * 7.3
    b = compute(b_df, breadth, upratio, ib, blk20)
    rel = {}
    for c in ALL_NEW:
        da = a[c].to_numpy(dtype=float)
        db = b[c].to_numpy(dtype=float)
        if c == "log_mktcap":
            # 已知不满足：log(c×mktcap) = log(mktcap) + log(c)，绝对偏移应为 log(7.3)
            absdiff = float(np.nanmax(np.abs(da - db)))
            if not (0.99 * np.log(7.3) <= absdiff <= 1.01 * np.log(7.3)):
                raise AssertionError(
                    f"log_mktcap 缩放偏移异常: abs={absdiff:.4f}, 期望 log(7.3)={np.log(7.3):.4f}")
            rel[c] = round(absdiff, 4)   # 绝对偏移，应等于 log(7.3)
            continue
        denom = float(np.nanmax(np.abs(da))) or 1.0
        r = float(np.nanmax(np.abs(da - db))) / denom
        rel[c] = r
        if r > 1e-8:
            raise AssertionError(f"尺度不变校验失败 {c}: {r:.3e}")
    return rel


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
