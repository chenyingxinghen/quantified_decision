"""阶段 A：industry head 特征面板（date × N 类，N 由粒度决定）。

完整默认样本产物：`data/features/industry_panel_dev.parquet` 与 `data/_meta/panel_industry.json`。

粒度（`--scheme`，默认取 `config.pipeline.INDUSTRY_SCHEME`）：
  coarse  证监会二级代码聚合 61 类（默认）：截面够宽，日均 IC 的标准误从 0.018 降到 0.012
  broad   旧的 16 大类，保留对照
「未分类」与 coarse 的小类汇总「其他」（仅覆盖 96 只股票）都不进面板。

特征（29 列，全部 T 日及之前可得）：
  残差动量  resid_mom20 / resid_mom60（剔市场等权）
  长周期    mom120 / mom250
  有界重参数化  rps20/60/120/250 = mom 的逐日截面分位。与 momK 的截面秩等价，
            不是新信息；保留是因为动量族厚尾，分位形式对线性/树模型是有效的 winsorize
  趋势质量  dbcd / surge_amp / surge_days / surge_slope
  拥挤度    amt_share / turn_mean / excess_vol_pct（滚动 250 日分位）
            amt_share_chg5 / turn_rel_chg5
  情绪扩散  up_ratio_ind / limit_touch / disp_ind / high_share / low_share
  估值      ep / bp（中位数 1/peTTM、1/pbMRQ，仅取正值）
  基本面    roe_med / yoyni_med / yoyeps_med（as-of 财务中位数）
  风险      beta_ind / corr_ind（对全市场等权收益的 60 日 beta / 相关）

截面 affine 等价的列已移除（日志 39）：`rdsi / ritc / irt` 只是逐日减/除一个当日常数，
与 `up_ratio_ind / amt_share / turn_mean` 对任何模型都等价，只放大共线方差。

无前视：全部为滚动量 + as-of 财务；`industry_return` 保留供标签层算未来 h 日超额。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import config.models as mcfg
from config import pipeline as cfg
from core.data.io import get_logger
from core.data.industry import load_industry_map, UNCLASSIFIED, OTHER
from core.data.panels import feature_panel_output

LOG = get_logger("panel_industry", "panel_industry.log")

AGG_COLS = ["date", "code", "industry_name", "pctChg", "amount", "turnover_rate", "nav",
            "peTTM", "pbMRQ", "is_suspended", "is_new", "is_tradable", "is_limit_up",
            "fin_roeAvg", "fin_YOYNI", "fin_YOYEPSBasic"]

INDUSTRY_FEATURES = [
    "resid_mom20", "resid_mom60", "mom120", "mom250",
    "rps20", "rps60", "rps120", "rps250",
    "dbcd", "surge_amp", "surge_days", "surge_slope",
    "amt_share", "turn_mean", "excess_vol_pct", "amt_share_chg5", "turn_rel_chg5",
    "up_ratio_ind", "limit_touch", "disp_ind", "high_share", "low_share",
    "ep", "bp", "roe_med", "yoyni_med", "yoyeps_med",
    "beta_ind", "corr_ind",
] + mcfg.INDUSTRY_EXTRA_FEATURES


def _median(x) -> float:
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else np.nan


def _aggregate_year(year: int, mapping: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    p = cfg.CLEAN_DIR / f"daily_{year}.parquet"
    if not p.exists():
        return pd.DataFrame(), {}
    d = pd.read_parquet(p, columns=AGG_COLS)
    d["date"] = d["date"].astype(str)
    d["industry"] = d["industry_name"].map(lambda x: mapping.get(x or "", UNCLASSIFIED))
    n_unclassified = int((d["industry"] == UNCLASSIFIED).sum())
    n_other = int((d["industry"] == OTHER).sum())
    d = d[(d["industry"] != UNCLASSIFIED) & (d["industry"] != OTHER)]

    tr = d["is_tradable"].astype(bool) & ~d["is_new"].astype(bool)
    r = pd.to_numeric(d["pctChg"], errors="coerce").mask(d["is_suspended"].astype(bool)) / 100.0
    d = d.assign(r=r.where(tr))

    # 个股 60 日新高/新低（nav 滚动极值，T 日收盘已知）
    d = d.sort_values(["code", "date"], kind="stable")
    nav = d["nav"].astype(float)
    hi = nav.groupby(d["code"], sort=False).transform(lambda s: s.rolling(60, min_periods=40).max())
    lo = nav.groupby(d["code"], sort=False).transform(lambda s: s.rolling(60, min_periods=40).min())
    d = d.assign(new_high=(nav >= hi).astype(float).where(hi.notna()),
                 new_low=(nav <= lo).astype(float).where(lo.notna()))
    pe, pb = pd.to_numeric(d["peTTM"], errors="coerce"), pd.to_numeric(d["pbMRQ"], errors="coerce")
    d = d.assign(ep=np.where(pe > 0, 1.0 / pe, np.nan), bp=np.where(pb > 0, 1.0 / pb, np.nan))

    # 个股层状态量（因子面板已有 250 日窗口口径，直接复用避免重复滚动）
    fpath = cfg.FEATURES_DIR / f"factors_{year}.parquet"
    if fpath.exists():
        f = pd.read_parquet(fpath, columns=["date", "code", "s_pctb20",
                                            "near_high250", "fc_score"])
        d = d.merge(f, on=["date", "code"], how="left")
        tr2 = (d["is_tradable"].astype(bool) & ~d["is_new"].astype(bool)
               & ~d["is_suspended"].astype(bool))
        d["above20"] = (d["s_pctb20"] > 0).astype(float).where(tr2 & d["s_pctb20"].notna())
        d["high250"] = (d["near_high250"] >= 0.999).astype(float).where(
            tr2 & d["near_high250"].notna())
        d["fc_pos"] = (d["fc_score"] > 0).astype(float).where(d["fc_score"].notna())
    else:
        d["above20"] = d["high250"] = d["fc_pos"] = np.nan

    g = d.groupby(["date", "industry"], sort=False)
    agg = g.agg(
        industry_return=("r", "mean"), n_stocks=("code", "size"),
        up_ratio_ind=("r", lambda x: float(np.nanmean(np.asarray(x) > 0))),
        limit_touch=("is_limit_up", "mean"),
        disp_ind=("r", "std"),
        high_share=("new_high", "mean"), low_share=("new_low", "mean"),
        amt_sum=("amount", "sum"), turn_mean=("turnover_rate", "mean"),
        ep=("ep", _median), bp=("bp", _median),
        roe_med=("fin_roeAvg", _median), yoyni_med=("fin_YOYNI", _median),
        yoyeps_med=("fin_YOYEPSBasic", _median),
        ind_breadth_ma20=("above20", "mean"),
        ind_high250_share=("high250", "mean"),
        ind_forecast_pos=("fc_pos", "mean"),
        ind_roe_disp=("fin_roeAvg", "std"),
    ).reset_index()
    mkt = d.groupby("date", sort=False).agg(
        mkt_ret=("r", "mean"), mkt_amt=("amount", "sum"),
        mkt_turn=("turnover_rate", "mean")).reset_index()
    return agg.merge(mkt, on="date", how="left"), {
        "year": year, "rows": int(len(agg)),
        "unclassified_rows": n_unclassified, "other_rows": n_other}


def _rolling_features(panel: pd.DataFrame) -> pd.DataFrame:
    d = panel.sort_values(["industry", "date"], kind="stable").reset_index(drop=True)
    d["nav"] = d.groupby("industry", sort=False)["industry_return"].transform(
        lambda x: (1.0 + x.fillna(0.0)).cumprod())
    market = d.drop_duplicates("date").sort_values("date").set_index("date")["mkt_ret"].fillna(0.0)
    mnav = (1.0 + market).cumprod()

    gi = d.groupby("industry", sort=False)
    for h in (20, 60, 120, 250):
        mom = d["nav"] / gi["nav"].shift(h) - 1.0
        mkt_mom = d["date"].map(mnav / mnav.shift(h) - 1.0)
        resid = mom - mkt_mom
        if h in (20, 60):
            d[f"resid_mom{h}"] = resid
        else:
            d[f"mom{h}"] = resid
        d[f"rps{h}"] = mom.groupby(d["date"]).rank(pct=True)

    ma20 = gi["nav"].rolling(20, min_periods=16).mean().reset_index(level=0, drop=True)
    bias = d["nav"] / ma20 - 1.0
    d["dbcd"] = bias - bias.groupby(d["industry"], sort=False).shift(5)

    lo20 = gi["nav"].rolling(20, min_periods=16).min().reset_index(level=0, drop=True)
    d["surge_amp"] = d["nav"] / lo20 - 1.0
    pos = gi["nav"].rolling(20, min_periods=16).apply(np.argmin, raw=True).reset_index(level=0, drop=True)
    d["surge_days"] = 19.0 - pos
    d["surge_slope"] = d["surge_amp"] / (d["surge_days"] + 1.0)

    d["amt_share"] = d["amt_sum"] / d["mkt_amt"].replace(0, np.nan)
    d["turn_rel"] = d["turn_mean"] / d["mkt_turn"].replace(0, np.nan)
    d["amt_share_chg5"] = d["amt_share"] - d.groupby("industry")["amt_share"].shift(5)
    d["ind_amt_share_chg20"] = d["amt_share"] - d.groupby("industry")["amt_share"].shift(20)
    turn_mean = d["turn_mean"]
    t_mu = d.groupby("industry", sort=False)["turn_mean"].transform(
        lambda s: s.rolling(250, min_periods=200).mean())
    t_sd = d.groupby("industry", sort=False)["turn_mean"].transform(
        lambda s: s.rolling(250, min_periods=200).std())
    d["ind_turn_z250"] = (turn_mean - t_mu) / t_sd.replace(0, np.nan)
    d["turn_rel_chg5"] = d["turn_rel"] - d.groupby("industry")["turn_rel"].shift(5)

    d["ind_disp_chg20"] = d["disp_ind"] - d.groupby("industry", sort=False)["disp_ind"].shift(20)
    d["ind_value_pct"] = d.groupby("date", sort=False)["ep"].rank(pct=True)
    excess = d["industry_return"] - d["mkt_ret"]
    ex_vol = excess.groupby(d["industry"], sort=False).rolling(
        20, min_periods=16).std().reset_index(level=0, drop=True)
    d["excess_vol_pct"] = ex_vol.groupby(d["industry"], sort=False).rolling(
        250, min_periods=200).rank(pct=True).reset_index(level=0, drop=True)

    def _beta(s: pd.Series) -> pd.Series:
        m = d.loc[s.index, "mkt_ret"]
        return s.rolling(60, min_periods=48).cov(m) / m.rolling(60, min_periods=48).var().replace(0, np.nan)

    d["beta_ind"] = gi["industry_return"].transform(_beta)
    d["corr_ind"] = gi["industry_return"].transform(
        lambda s: s.rolling(60, min_periods=48).corr(d.loc[s.index, "mkt_ret"]))
    return d


def build(years: list[int] | None = None, scheme: str | None = None) -> tuple[pd.DataFrame, list[dict]]:
    mapping = load_industry_map(scheme=scheme)
    years = years or sorted(int(p.stem.split("_")[1]) for p in cfg.CLEAN_DIR.glob("daily_*.parquet"))
    aggs, stats = [], []
    for y in years:
        a, s = _aggregate_year(y, mapping)
        if len(a):
            aggs.append(a)
        if s:
            stats.append(s)
        LOG.info("聚合 %d: rows=%s", y, s.get("rows"))
    panel = _rolling_features(pd.concat(aggs, ignore_index=True))
    keep = ["date", "industry", "industry_return", "n_stocks"] + INDUSTRY_FEATURES
    return panel[keep], stats


def main() -> None:
    ap = argparse.ArgumentParser(description="构造 industry head 特征面板")
    years = list(range(2009, int(cfg.SPLIT["val_end"][:4]) + 1))
    ap.add_argument("--years", nargs="+", type=int, choices=years, help="实验：只处理指定年份")
    ap.add_argument("--scheme", choices=["broad", "coarse"], default=cfg.INDUSTRY_SCHEME)
    ap.add_argument("--out", help=f"输出路径，完整默认样本写入 {cfg.INDUSTRY_FEATURE_PANEL}")
    args = ap.parse_args()
    experiment = args.years is not None or args.scheme != cfg.INDUSTRY_SCHEME
    try:
        out = feature_panel_output(cfg.INDUSTRY_FEATURE_PANEL, args.out, experiment=experiment)
    except ValueError as exc:
        ap.error(str(exc))

    t0 = time.time()
    panel, stats = build(args.years or years, args.scheme)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
    LOG.info("写出 %s rows=%d sec=%.1f", out, len(panel), time.time() - t0)

    cov = {c: round(float(panel[c].notna().mean()), 4) for c in INDUSTRY_FEATURES}
    LOG.info("classes=%s coverage=%s", panel["industry"].nunique(), cov)
    if out != cfg.INDUSTRY_FEATURE_PANEL:
        return
    meta = {
        "panel": "industry", "scheme": args.scheme, "rows": int(len(panel)),
        "n_industries": int(panel["industry"].nunique()),
        "industries": sorted(panel["industry"].unique().tolist()),
        "date_min": str(panel["date"].min()), "date_max": str(panel["date"].max()),
        "features": INDUSTRY_FEATURES, "coverage": cov,
        "per_year": stats,
        "unclassified_rows_total": int(sum(s["unclassified_rows"] for s in stats)),
        "other_rows_total": int(sum(s["other_rows"] for s in stats)),
        "note": "未分类与小类汇总「其他」均不进面板；industry_return 供 core.labels.industry 算未来 h 日超额",
        "seconds": round(time.time() - t0, 1),
    }
    raw = load_industry_map(scheme=args.scheme)
    audit = {}
    for grp, g in panel.groupby("industry"):
        members = sorted({k for k, v in raw.items() if v == grp and isinstance(k, str)})
        audit[grp] = {"native_industries": len(members), "names": members,
                      "members_last_date": int(g.sort_values("date")["n_stocks"].iloc[-1])}
    cfg.META_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.META_DIR / "industry_map_audit.json").write_text(
        json.dumps({"scheme": args.scheme, "groups": audit}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (cfg.META_DIR / "panel_industry.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
