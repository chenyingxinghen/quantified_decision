from __future__ import annotations

import numpy as np
import pandas as pd

import config.models as mcfg
from config import pipeline as cfg


MARKET_FEATURES = mcfg.MARKET_BASE_FEATURES + mcfg.MARKET_EXTRA_FEATURES
SRC_COLS = ["date", "up_ratio", "strong_up_ratio", "down_ratio",
            "limit_up_ratio", "limit_down_ratio", "breadth_ma20",
            "mkt_ret_ew", "is_macro_stale",
            "idx_sh_000300_ret", "idx_sh_000905_ret"]
XS_COLS = ["date", "code", "pctChg", "amount", "is_limit_up", "is_one_word",
           "is_suspended", "is_tradable", "is_new"]


def cross_section(years: list[int]) -> pd.DataFrame:
    """个股层聚合的市场状态量（逐日）：分化度 / 宽度 / 涨停封板 / 成交集中度。"""
    frames = []
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=XS_COLS)
        d["date"] = d["date"].astype(str)
        tr = (d["is_tradable"].astype(bool) & ~d["is_new"].astype(bool)
              & ~d["is_suspended"].astype(bool))
        d["r"] = (pd.to_numeric(d["pctChg"], errors="coerce") / 100.0).where(tr)
        d["amt"] = pd.to_numeric(d["amount"], errors="coerce").where(tr)
        d["lu_open"] = (d["is_limit_up"].astype(bool) & d["is_one_word"].astype(bool)) \
            .astype(float).where(tr)

        f = pd.read_parquet(cfg.FEATURES_DIR / f"factors_{y}.parquet",
                            columns=["date", "code", "s_pctb20", "near_high250"])
        d = d.merge(f, on=["date", "code"], how="left")
        d["above20"] = (d["s_pctb20"] > 0).astype(float).where(tr & d["s_pctb20"].notna())
        d["high250"] = (d["near_high250"] >= 0.999).astype(float).where(
            tr & d["near_high250"].notna())
        d["up_amt"] = d["amt"].where(d["r"] > 0)
        d["dn_amt"] = d["amt"].where(d["r"] < 0)
        d["amt_sq"] = d["amt"] ** 2

        g = d[d["amt"].notna()].groupby("date", sort=True)
        agg = g.agg(
            disp_cs=("r", "std"),
            amt_sum=("amt", "sum"),
            amt_sq=("amt_sq", "sum"),
            up_amt=("up_amt", "sum"),
            dn_amt=("dn_amt", "sum"),
            limit_open_share=("lu_open", "mean"),
            above_ma20_share=("above20", "mean"),
            new_high250_share=("high250", "mean"),
        ).reset_index()
        agg["amt_hhi"] = agg["amt_sq"] / (agg["amt_sum"] ** 2).replace(0, np.nan)
        agg["up_amt_ratio20"] = (agg["up_amt"] / agg["dn_amt"].replace(0, np.nan)) \
            .rolling(20, min_periods=16).mean()
        frames.append(agg[["date", "disp_cs", "above_ma20_share", "new_high250_share",
                           "limit_open_share", "amt_hhi", "up_amt_ratio20", "amt_sum"]])
    return pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)


def limitup_premium(years: list[int]) -> pd.Series:
    """打板溢价：T-1 涨停股在 T 日的平均 pctChg（%）。按年流式处理，跨年用上一年补 warmup。"""
    frames = []
    prev = None
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["date", "code", "pctChg", "is_limit_up"])
        if prev is not None:
            d = pd.concat([prev, d], ignore_index=True)
        d["date"] = d["date"].astype(str)
        d = d.sort_values(["code", "date"], kind="stable")
        d["prev_lu"] = d.groupby("code", sort=False)["is_limit_up"].shift(1).fillna(False)
        cur = d[d["date"].str.startswith(str(y))]
        hit = cur[cur["prev_lu"].astype(bool)]
        prem = hit.groupby("date")["pctChg"].mean() / 100.0
        frames.append(prem.rename("limitup_premium"))
        prev = pd.read_parquet(p, columns=["date", "code", "pctChg", "is_limit_up"])
    return pd.concat(frames).sort_index()


def build(years: list[int] | None = None) -> pd.DataFrame:
    filters = None
    if years:
        filters = [("date", ">=", f"{min(years)}-01-01"), ("date", "<=", f"{max(years)}-12-31")]
    m = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=SRC_COLS, filters=filters)
    m["date"] = m["date"].astype(str)
    m = m.sort_values("date").reset_index(drop=True)
    if years:
        m = m[m["date"].str.slice(0, 4).astype(int).isin(years)].reset_index(drop=True)
    all_years = sorted(m["date"].str.slice(0, 4).astype(int).unique().tolist())
    xs = cross_section(years or all_years)
    return market_features(m, limitup_premium(years or all_years), xs)


def market_features(m: pd.DataFrame, prem: pd.Series, xs: pd.DataFrame | None = None) -> pd.DataFrame:
    out = pd.DataFrame({"date": m["date"]})
    out["breadth_ma20"] = m["breadth_ma20"].astype(float)
    out["up_ratio_ma20"] = m["up_ratio"].astype(float).rolling(20, min_periods=16).mean()
    out["strong_minus_down"] = (m["strong_up_ratio"] - m["down_ratio"]).astype(float)
    out["limit_net"] = (m["limit_up_ratio"] - m["limit_down_ratio"]).astype(float)

    ew = m["mkt_ret_ew"].astype(float)
    for k in (20, 60):
        out[f"mom{k}"] = (1.0 + ew).rolling(k, min_periods=int(k * 0.8)).apply(
            np.prod, raw=True) - 1.0
    out["vol20"] = ew.rolling(20, min_periods=16).std()
    downside = np.sqrt((ew.clip(upper=0.0) ** 2).rolling(20, min_periods=16).mean())
    out["down_share"] = downside / out["vol20"].replace(0.0, np.nan)
    out["is_macro_stale"] = m["is_macro_stale"].astype(int)

    out = out.merge(prem, left_on="date", right_index=True, how="left")

    if xs is not None and len(xs):
        out = out.merge(xs, on="date", how="left")
        out["turnover_z20"] = (out["amt_sum"] - out["amt_sum"].rolling(20, min_periods=16).mean()) / \
            out["amt_sum"].rolling(20, min_periods=16).std().replace(0, np.nan)
        small = (1.0 + m["idx_sh_000905_ret"].astype(float)).rolling(20, min_periods=16).apply(np.prod, raw=True) - 1.0
        large = (1.0 + m["idx_sh_000300_ret"].astype(float)).rolling(20, min_periods=16).apply(np.prod, raw=True) - 1.0
        out["size_spread20"] = small - large
    return out[["date"] + MARKET_FEATURES + ["is_macro_stale"]]
