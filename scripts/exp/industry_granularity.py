"""行业粒度对截面可预测性的影响（诊断用）。

假设：16 类截面 + 424 个验证日，日均 IC 的抽样噪声约 1/sqrt(424)≈0.049，
真 IC=0.05 的行业信号在这个粒度上几乎不可能被检出（检验功效不足）。
做法：把 434 个证监会行业按二级代码（A/B/C39… 两位）重新分组，小类合并，
      得到更宽的截面，再用同一套 cs_demean + Ridge 与同一标签口径比较。

用法：python scripts/exp/industry_granularity.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from config import pipeline as cfg
from core.data.industry import UNCLASSIFIED
from core.labels.industry import industry_excess_return
from scripts.models.common import date_masks
from scripts.panels import build_industry_panel as bip

MIN_MEMBERS = 10
FEATS = ["resid_mom20", "resid_mom60", "dbcd", "surge_amp", "surge_slope", "amt_share",
         "turn_mean", "excess_vol_pct", "up_ratio_ind", "limit_touch"]


def coarse_map(min_members: int = MIN_MEMBERS) -> dict[str, str]:
    import sqlite3
    con = sqlite3.connect(f"file:{cfg.DB_PATHS['meta'].as_posix()}?mode=ro", uri=True)
    d = pd.read_sql("select industry, count(distinct code) n from stock_industry "
                    "where update_date=(select max(update_date) from stock_industry) group by 1", con)
    con.close()
    d["key"] = d["industry"].map(lambda s: (re.match(r"^([A-Z]\d{2})", s or "") or [None, "其他"])[1]
                                 if re.match(r"^([A-Z]\d{2})", s or "") else "其他")
    big = set(d.loc[d["n"] >= min_members, "key"])
    return {r.industry: (r.key if r.key in big else "其他") for r in d.itertuples()}


def build(mapping: dict[str, str], years) -> pd.DataFrame:
    aggs = [bip._aggregate_year(y, mapping)[0] for y in years]
    panel = pd.concat([a for a in aggs if len(a)], ignore_index=True)
    panel = bip._rolling_features(panel)
    keep = ["date", "industry", "industry_return", "n_stocks"] + bip.INDUSTRY_FEATURES
    return panel[keep]


def daily_ic(p, y):
    out = {}
    for d in p.index:
        a, b = p.loc[d].to_numpy(dtype=float), y.loc[d].to_numpy(dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= max(8, p.shape[1] * .7) and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
            out[d] = spearmanr(a[ok], b[ok]).statistic
    return pd.Series(out, dtype=float)


def evaluate(panel: pd.DataFrame, market: pd.Series, h: int, tag: str) -> dict:
    lab = industry_excess_return(panel[["date", "industry", "industry_return"]], market, horizon=h)
    df = panel.merge(lab, on=["date", "industry"], how="inner").sort_values(["date", "industry"])
    masks = date_masks(df["date"])
    cols = [c for c in FEATS if c in df.columns]
    g = df.groupby("date")
    X = (df[cols] - g[cols].transform("mean")).to_numpy(dtype=float)
    mu, sd = np.nanmedian(X[masks["train"]], axis=0), np.nanstd(X[masks["train"]], axis=0)
    Z = np.clip((np.where(np.isfinite(X), X, mu) - mu) / np.where(sd > 1e-12, sd, 1), -10, 10)
    m = Ridge(alpha=10.0).fit(Z[masks["train"]], df.loc[masks["train"], "label"])
    pred = m.predict(Z[masks["val"]])
    sub = df.loc[masks["val"], ["date", "industry", "label"]].assign(pred=pred)
    p = sub.pivot(index="date", columns="industry", values="pred")
    y = sub.pivot(index="date", columns="industry", values="label").reindex_like(p)
    ic = daily_ic(p, y)
    n = p.shape[1]
    k_top = max(1, int(round(n * 0.2)))
    top = np.argsort(-p.to_numpy(), axis=1, kind="stable")[:, :k_top]
    bot = np.argsort(p.to_numpy(), axis=1, kind="stable")[:, :k_top]
    exc = float(np.take_along_axis(y.to_numpy(), top, axis=1).mean())
    exc_bot = float(np.take_along_axis(y.to_numpy(), bot, axis=1).mean())
    top5 = np.argsort(-p.to_numpy(), axis=1, kind="stable")[:, :5]
    exc5 = float(np.take_along_axis(y.to_numpy(), top5, axis=1).mean())
    yearly = {k: round(float(ic[ic.index.str[:4] == k].mean()), 4) for k in ("2023", "2024")}
    se = float(ic.std() / np.sqrt(len(ic)))
    print(f"  {tag:14s} 类数={n:2d} h={h:2d} 日均IC={ic.mean():+.4f}±{se:.4f}(SE) 年均={yearly}\n"
          f"                 Top20%超额={exc:+.5f} Bottom20%={exc_bot:+.5f} 多空={exc - exc_bot:+.5f} "
          f"Top5超额={exc5:+.5f}")
    return {"n": int(n), "ic": float(ic.mean()), "se": se, "yearly": yearly,
            "top20": exc, "bottom20": exc_bot, "spread": exc - exc_bot, "top5": exc5}


def main() -> None:
    years = sorted(int(p.stem.split("_")[1]) for p in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    market = pd.read_parquet(cfg.CLEAN_DIR / "market_daily.parquet", columns=["date", "mkt_ret_ew"],
                             filters=[("date", "<=", cfg.SPLIT["val_end"])]
                             ).set_index("date")["mkt_ret_ew"].sort_index()
    fine = build(coarse_map(), years)
    print(f"二级代码分组：类数={fine['industry'].nunique()} rows={len(fine)}")
    for h in (5, 20):
        evaluate(fine, market, h, "二级代码")
    orig = pd.read_parquet(cfg.FEATURES_DIR / "industry_panel_dev.parquet")
    orig["date"] = orig["date"].astype(str)
    for h in (5, 20):
        evaluate(orig, market, h, "现状16类")


if __name__ == "__main__":
    main()
