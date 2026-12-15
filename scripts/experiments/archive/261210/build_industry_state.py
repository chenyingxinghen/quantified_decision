"""industry 模型候选特征：估值 / 基本面 / 长周期动量 / 分化 / 拥挤变化。

全部由日频、随日更新的数据构造（clean 的 as-of 财务列 + 个股当日行情），
不依赖停更的 margin / basis。产物 data/experiments/industry_state.parquet。

口径：每 (date, 16 类) 聚合，只用 T 日及之前数据。
  ep / bp            中位数 1/peTTM、1/pbMRQ（仅取正值），估值低=分数高
  roe_med / yoyni_med / yoyeps_med   as-of 财务中位数
  rps{20,60,120,250} 行业净值动量在 16 类中的截面分位（0~1）
  mom{120,250}       行业净值长周期动量（剔除市场等权）
  disp_ind           行业内个股收益的截面标准差
  high_share / low_share  行业内 60 日新高/新低个股占比
  amt_share_chg5     成交额占比的 5 日变化
  turn_rel_chg5      相对换手（行业/全市场）的 5 日变化
  herding            行业等权收益与市场等权收益的 60 日相关
  beta_ind           行业等权收益对市场等权收益的 60 日 beta
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.data.industry import load_industry_map, UNCLASSIFIED

COLS = ["date", "code", "industry_name", "pctChg", "amount", "turnover_rate", "nav",
        "peTTM", "pbMRQ", "is_suspended", "is_new", "is_tradable", "close", "high", "low",
        "fin_roeAvg", "fin_YOYNI", "fin_YOYEPSBasic"]


def _median(x):
    v = x[np.isfinite(x)]
    return float(np.median(v)) if len(v) else np.nan


def _year(year: int, mapping: dict[str, str]) -> pd.DataFrame:
    d = pd.read_parquet(cfg.CLEAN_DIR / f"daily_{year}.parquet", columns=COLS)
    d["date"] = d["date"].astype(str)
    d["industry"] = d["industry_name"].map(lambda x: mapping.get(x or "", UNCLASSIFIED))
    d = d[d["industry"] != UNCLASSIFIED]
    tr = d["is_tradable"].astype(bool) & ~d["is_new"].astype(bool)
    r = pd.to_numeric(d["pctChg"], errors="coerce").mask(d["is_suspended"].astype(bool)) / 100.0
    d = d.assign(r=r.where(tr))
    # 60 日新高/新低（nav 滚动极值，T 日收盘已知）
    d = d.sort_values(["code", "date"], kind="stable")
    nav = d["nav"].astype(float)
    hi = nav.groupby(d["code"], sort=False).transform(lambda s: s.rolling(60, min_periods=40).max())
    lo = nav.groupby(d["code"], sort=False).transform(lambda s: s.rolling(60, min_periods=40).min())
    d = d.assign(new_high=(nav >= hi).astype(float).where(hi.notna()),
                 new_low=(nav <= lo).astype(float).where(lo.notna()))

    pe = pd.to_numeric(d["peTTM"], errors="coerce")
    pb = pd.to_numeric(d["pbMRQ"], errors="coerce")
    d = d.assign(ep=np.where(pe > 0, 1.0 / pe, np.nan), bp=np.where(pb > 0, 1.0 / pb, np.nan))

    g = d.groupby(["date", "industry"], sort=False)
    agg = g.agg(
        industry_return=("r", "mean"),
        n_stocks=("code", "size"),
        disp_ind=("r", "std"),
        amt_sum=("amount", "sum"),
        turn_mean=("turnover_rate", "mean"),
        high_share=("new_high", "mean"),
        low_share=("new_low", "mean"),
        ep=("ep", _median),
        bp=("bp", _median),
        roe_med=("fin_roeAvg", _median),
        yoyni_med=("fin_YOYNI", _median),
        yoyeps_med=("fin_YOYEPSBasic", _median),
    ).reset_index()
    mkt = d.groupby("date", sort=False).agg(mkt_ret=("r", "mean"), mkt_amt=("amount", "sum"),
                                            mkt_turn=("turnover_rate", "mean")).reset_index()
    return agg.merge(mkt, on="date", how="left")


def build() -> pd.DataFrame:
    mapping = load_industry_map()
    years = sorted(int(p.stem.split("_")[1]) for p in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    panel = pd.concat([_year(y, mapping) for y in years], ignore_index=True)
    panel = panel.sort_values(["industry", "date"]).reset_index(drop=True)

    g = panel.groupby("industry", sort=False)
    panel["nav"] = g["industry_return"].transform(lambda x: (1.0 + x.fillna(0.0)).cumprod())
    market = panel.drop_duplicates("date").sort_values("date").set_index("date")["mkt_ret"]
    market = market.fillna(0.0)
    mnav = (1.0 + market).cumprod()

    gi = panel.groupby("industry", sort=False)
    for h in (20, 60, 120, 250):
        mom = panel["nav"] / gi["nav"].shift(h) - 1.0
        mkt_mom = panel["date"].map(mnav / mnav.shift(h) - 1.0)
        panel[f"mom{h}"] = mom - mkt_mom
        panel[f"rps{h}"] = mom.groupby(panel["date"]).rank(pct=True)

    panel["amt_share"] = panel["amt_sum"] / panel["mkt_amt"].replace(0, np.nan)
    panel["turn_rel"] = panel["turn_mean"] / panel["mkt_turn"].replace(0, np.nan)
    panel["amt_share_chg5"] = panel["amt_share"] - panel.groupby("industry")["amt_share"].shift(5)
    panel["turn_rel_chg5"] = panel["turn_rel"] - panel.groupby("industry")["turn_rel"].shift(5)

    # beta / 相关：按行业逐日滚动
    def _roll_beta(s: pd.Series) -> pd.Series:
        m = panel.loc[s.index, "mkt_ret"]
        cov = s.rolling(60, min_periods=48).cov(m)
        var = m.rolling(60, min_periods=48).var()
        return cov / var.replace(0, np.nan)

    panel["beta_ind"] = gi["industry_return"].transform(_roll_beta)
    panel["corr_ind"] = gi["industry_return"].transform(
        lambda s: s.rolling(60, min_periods=48).corr(panel.loc[s.index, "mkt_ret"]))

    keep = ["date", "industry", "industry_return", "n_stocks", "mom20", "mom60", "mom120", "mom250",
            "rps20", "rps60", "rps120", "rps250", "ep", "bp", "roe_med", "yoyni_med", "yoyeps_med",
            "disp_ind", "high_share", "low_share", "amt_share", "amt_share_chg5", "turn_rel",
            "turn_rel_chg5", "beta_ind", "corr_ind"]
    return panel[keep]


if __name__ == "__main__":
    t0 = time.time()
    df = build()
    out = cfg.DATA_DIR / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "industry_state.parquet", index=False)
    print(f"rows={len(df)} cols={len(df.columns)} sec={time.time()-t0:.1f}")
    print(df.groupby("industry").size().head())
