"""阶段 A：market head 特征面板（日级）。

完整样本产物：`data/features/market_panel_dev.parquet` 与 `data/_meta/panel_market.json`。

特征清单（01 §4.3 market 行，2026-12-05 校正为等权口径）：
  广度      breadth_ma20 / up_ratio_ma20 / strong_minus_down
  情绪涨停  limit_net / limitup_premium
  趋势可靠  mom20 / mom60 / vol20 / down_share（全池等权市场收益）
  杠杆      宏观停更（2026-08-24），数值列剔除，只留 is_macro_stale（01 §4.2-5）

口径说明：标签是**全池等权**事件的赚钱效应，特征若用沪深300 会带大盘/小盘基差噪声。
诊断（日志 39）显示等权口径的动量和波动与标签的池化 IC 分别为 +0.124 / −0.198，
沪深300 版本只有 +0.027 / −0.150，故换成 `mkt_ret_ew` 派生。

无前视：所有滚动量只用 T 日及之前；打板溢价 = 昨日涨停股在 T 日的平均收益，T 日收盘已知。
标签不在本面板，由 `core.data.panels.load_market_labels` 从 labels 层取事件级 energy_label。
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
from core.data.panels import feature_panel_output

LOG = get_logger("panel_market", "panel_market.log")

MARKET_FEATURES = mcfg.MARKET_BASE_FEATURES + mcfg.MARKET_EXTRA_FEATURES
SRC_COLS = ["date", "up_ratio", "strong_up_ratio", "down_ratio",
            "limit_up_ratio", "limit_down_ratio", "breadth_ma20",
            "mkt_ret_ew", "is_macro_stale",
            "idx_sh_000300_ret", "idx_sh_000905_ret"]
XS_COLS = ["date", "code", "pctChg", "amount", "is_limit_up", "is_one_word",
           "is_suspended", "is_tradable", "is_new"]


def _cross_section(years: list[int]) -> pd.DataFrame:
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


def _limitup_premium(years: list[int]) -> pd.Series:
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
    xs = _cross_section(years or all_years)
    return market_features(m, _limitup_premium(years or all_years), xs)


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


def main() -> None:
    ap = argparse.ArgumentParser(description="构造 market head 特征面板")
    years = list(range(2009, int(cfg.SPLIT["val_end"][:4]) + 1))
    ap.add_argument("--years", nargs="+", type=int, choices=years, help="实验：只处理指定年份")
    ap.add_argument("--out", help=f"输出路径，完整样本默认 {cfg.MARKET_FEATURE_PANEL}")
    args = ap.parse_args()
    try:
        out = feature_panel_output(cfg.MARKET_FEATURE_PANEL, args.out, experiment=args.years is not None)
    except ValueError as exc:
        ap.error(str(exc))

    t0 = time.time()
    panel = build(args.years or years)
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
    LOG.info("写出 %s rows=%d sec=%.1f", out, len(panel), time.time() - t0)

    cov = {c: round(float(panel[c].notna().mean()), 4) for c in MARKET_FEATURES}
    meta = {
        "panel": "market", "rows": int(len(panel)),
        "date_min": str(panel["date"].min()), "date_max": str(panel["date"].max()),
        "features": MARKET_FEATURES, "coverage": cov,
        "is_macro_stale_share": round(float(panel["is_macro_stale"].mean()), 4),
        "note": "标签不在本面板；宏观数值列已按 01 §4.2-5 剔除，仅留 is_macro_stale",
        "seconds": round(time.time() - t0, 1),
    }
    if out == cfg.MARKET_FEATURE_PANEL:
        cfg.META_DIR.mkdir(parents=True, exist_ok=True)
        (cfg.META_DIR / "panel_market.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("coverage=%s", cov)


if __name__ == "__main__":
    main()
