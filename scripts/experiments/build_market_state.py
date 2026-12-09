"""市场状态日频特征候选池（诊断用，先落盘缓存）。

全部来自日频、随日更新的 baostock 派生数据：
- clean/daily_{year}.parquet 的个股当日字段（当日收盘即可得）
- clean/market_daily.parquet 的广度/指数字段
- 月度 M0/M1/M2（as-of 月末，随月更新）

不引入任何需要停更表（margin / basis / 行业快照）的字段。
产物：data/experiments/market_state.parquet（date × 候选特征）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg

COLS = ["date", "code", "open", "high", "low", "close", "preclose", "pctChg", "amount",
        "turnover_rate", "nav", "is_suspended", "is_new", "is_tradable",
        "is_limit_up", "is_limit_down", "is_one_word", "limit_pct", "is_outlier"]


def _daily_agg(year: int) -> pd.DataFrame:
    p = cfg.CLEAN_DIR / f"daily_{year}.parquet"
    d = pd.read_parquet(p, columns=COLS)
    d["date"] = d["date"].astype(str)
    d = d[d["is_tradable"].astype(bool) & ~d["is_new"].astype(bool)]
    r = d["pctChg"].astype(float) / 100.0
    d = d.assign(r=r, ret_ok=r.notna() & ~d["is_suspended"].astype(bool))
    d = d[d["ret_ok"]]

    # 个股 60 日新高（用 nav 的滚动最大值，T 日收盘已知）
    d = d.sort_values(["code", "date"], kind="stable")
    nav = d["nav"].astype(float)
    hi60 = nav.groupby(d["code"], sort=False).transform(
        lambda s: s.rolling(60, min_periods=40).max())
    lo60 = nav.groupby(d["code"], sort=False).transform(
        lambda s: s.rolling(60, min_periods=40).min())
    d = d.assign(new_high60=(nav >= hi60).astype(float).where(hi60.notna()),
                 new_low60=(nav <= lo60).astype(float).where(lo60.notna()))

    pre = d["preclose"].astype(float)
    open_, high, low, close = (d[c].astype(float) for c in ("open", "high", "low", "close"))
    lim = d["limit_pct"].astype(float) / 100.0
    touched = (high / pre - 1.0) >= (lim - 0.002)
    broken = touched & ~d["is_limit_up"].astype(bool)
    d = d.assign(gap=open_ / pre - 1.0, intraday=close / open_ - 1.0,
                 rng=(high - low) / pre,
                 close_pos=((close - low) / (high - low).replace(0, np.nan)).clip(0, 1),
                 one_word=d["is_one_word"].astype(float),
                 broken=broken.astype(float), touched=touched.astype(float))

    g = d.groupby("date", sort=False)
    agg = g.agg(
        disp_ret=("r", "std"),
        iqr_ret=("r", lambda x: x.quantile(.75) - x.quantile(.25)),
        tail5=("r", lambda x: float((x.abs() > .05).mean())),
        skew_ret=("r", "skew"),
        new_high60=("new_high60", "mean"),
        new_low60=("new_low60", "mean"),
        gap_mean=("gap", "mean"),
        intraday_mean=("intraday", "mean"),
        rng_mean=("rng", "mean"),
        close_pos=("close_pos", "mean"),
        one_word_share=("one_word", "mean"),
        broken_share=("broken", "mean"),
        touched_share=("touched", "mean"),
        turn_med=("turnover_rate", "median"),
        amt_sum=("amount", "sum"),
        n=("code", "size"),
    ).reset_index()
    return agg


def build() -> pd.DataFrame:
    years = sorted(int(p.stem.split("_")[1]) for p in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    daily = pd.concat([_daily_agg(y) for y in years], ignore_index=True).sort_values("date")

    m = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet")
    m["date"] = m["date"].astype(str)
    out = m.merge(daily, on="date", how="left").sort_values("date").reset_index(drop=True)

    ew = out["mkt_ret_ew"].astype(float)
    hs300 = out["idx_sh_000300_ret"].astype(float)
    zz500 = out["idx_sh_000905_ret"].astype(float)
    zz50 = out["idx_sh_000016_ret"].astype(float)
    cyb = out["idx_sz_399006_ret"].astype(float)

    def cum(x, k):
        return (1 + x).rolling(k, min_periods=int(k * .8)).apply(np.prod, raw=True) - 1

    for k in (5, 20, 60):
        out[f"vol{k}"] = ew.rolling(k, min_periods=int(k * .8)).std()
        out[f"mom{k}"] = cum(ew, k)
    out["vol_ratio_5_20"] = out["vol5"] / out["vol20"]
    out["vol_ratio_20_60"] = out["vol20"] / out["vol60"]
    neg = ew.clip(upper=0.0)
    out["down_vol_share"] = np.sqrt((neg ** 2).rolling(20, min_periods=16).mean()) / out["vol20"]

    close = out["idx_sh_000300_close"].astype(float)
    out["dd_250"] = close / close.rolling(250, min_periods=200).max() - 1
    out["ma_dist60"] = close / close.rolling(60, min_periods=48).mean() - 1
    out["ma_dist20"] = close / close.rolling(20, min_periods=16).mean() - 1

    out["small_large_5"] = cum(zz500, 5) - cum(hs300, 5)
    out["small_large_20"] = cum(zz500, 20) - cum(hs300, 20)
    out["growth_value_20"] = cum(cyb, 20) - cum(zz50, 20)

    out["up_ratio_chg5"] = out["up_ratio"].astype(float) - out["up_ratio"].astype(float).shift(5)
    out["breadth_chg5"] = out["breadth_ma20"].astype(float) - out["breadth_ma20"].astype(float).shift(5)
    out["strong_chg5"] = out["strong_up_ratio"].astype(float) - out["strong_up_ratio"].astype(float).shift(5)
    amt = out["amt_sum"].astype(float)
    out["amt_z20"] = (np.log(amt) - np.log(amt).rolling(20, min_periods=16).mean()) / \
                     np.log(amt).rolling(20, min_periods=16).std()
    out["amt_chg5"] = amt / amt.shift(5) - 1
    out["turn_z20"] = (out["turn_med"] - out["turn_med"].rolling(20, min_periods=16).mean()) / \
                      out["turn_med"].rolling(20, min_periods=16).std()

    # 投机热度：涨停占比、炸板率、打板溢价的 250 日分位
    for c in ("limit_up_ratio", "broken_share", "touched_share", "disp_ret"):
        out[f"{c}_pct250"] = out[c].astype(float).rolling(250, min_periods=150).rank(pct=True)

    # 月度货币：M1-M2 剪刀差（as-of 月末，随月更新），按月映射到日
    import sqlite3
    con = sqlite3.connect(f"file:{cfg.DB_PATHS['meta'].as_posix()}?mode=ro", uri=True)
    mm = pd.read_sql("select statMonth,m1YOY,m2YOY from macro_money_supply order by statMonth", con)
    con.close()
    mm["gap"] = mm["m1YOY"].astype(float) - mm["m2YOY"].astype(float)
    mm["gap_chg3"] = mm["gap"] - mm["gap"].shift(3)
    mm["month"] = mm["statMonth"].str[:7]
    out["month"] = out["date"].str[:7]
    # as-of：只用到上月为止已公布的月度数据
    mm["month"] = (pd.to_datetime(mm["month"] + "-01") + pd.offsets.MonthBegin(1)).dt.strftime("%Y-%m")
    out = out.merge(mm[["month", "gap", "gap_chg3"]].rename(
        columns={"gap": "m1_m2_gap", "gap_chg3": "m1_m2_gap_chg3"}), on="month", how="left")
    return out.drop(columns=["month"])


if __name__ == "__main__":
    import time
    t0 = time.time()
    df = build()
    p = cfg.DATA_DIR / "experiments"
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / "market_state.parquet", index=False)
    print(f"rows={len(df)} cols={len(df.columns)} sec={time.time()-t0:.1f}")
    print(df.tail(2).T)
