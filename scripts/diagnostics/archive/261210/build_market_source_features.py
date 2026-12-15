"""market 层数据源扩展：从现役只读地基构造候选特征（不写 clean/features 权威面板）。

数据源全部是项目内已入库的表：
  M1 估值锚  data/clean/daily_{year}.parquet 的 peTTM / pbMRQ（原始库同源）
  M2 利率    database/stock_meta.db :: market_macro_daily
  M2b 杠杆   database/stock_meta.db :: market_macro_daily
  M6 货币    database/stock_meta.db :: macro_money_supply

as-of 约定（保守，全部滞后一个交易日）：
  M1 收盘后估值 → t+1 才可用于决策；
  M2/M2b 日频宏观 → t+1；
  M6 月频货币供应 → 统计月末 +15 天视为发布日，再滞后一个交易日。

产物落在 data/experiments/market_source_features/，清单落 _meta/market_source_manifest.json。
源新鲜度（G2）只告警不静默通过：某条链停更时记录天数，门禁按链单独判定。
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg

CANDIDATES = [
    "m1_pe_med", "m1_pb_med", "m1_erp", "m1_pb_pct250",
    "m2_cn10y", "m2_shibor3m", "m2_term_spread",
    "m2b_margin_chg20", "m2b_fin_buy_share",
    "m6_m1yoy", "m6_m2yoy", "m6_m1m2_gap",
]
# 门禁预注册常数（与 72_market_source_gate.py 保持一致）
ASOF_LAG_TRADING_DAYS = 1
MONTHLY_RELEASE_OFFSET_DAYS = 15
G2_MAX_STALE_DAYS = 30


def ro_connect(name: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{cfg.DB_PATHS[name]}?mode=ro", uri=True)


def _valuation(years: list[int], dates: pd.Series) -> tuple[pd.DataFrame, str | None]:
    frames = []
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p, columns=["date", "peTTM", "pbMRQ", "is_tradable"])
        d = d[d["is_tradable"].astype(bool)]
        d["date"] = d["date"].astype(str)
        pe = d["peTTM"].where(d["peTTM"] > 0)
        pb = d["pbMRQ"].where(d["pbMRQ"] > 0)
        frames.append(d.assign(pe=pe, pb=pb).groupby("date")[["pe", "pb"]].median())
    with closing(ro_connect("daily")) as con:
        last = con.execute("SELECT MAX(date) FROM daily_data").fetchone()[0]
    if not frames:
        return pd.DataFrame(index=dates.values), last
    med = pd.concat(frames).sort_index().reindex(dates.values)
    out = pd.DataFrame(index=dates.values)
    out["m1_pe_med"] = np.log(med["pe"])
    out["m1_pb_med"] = np.log(med["pb"])
    out["m1_pb_pct250"] = out["m1_pb_med"].rolling(250, min_periods=180).rank(pct=True)
    return out, last


def _macro_daily(dates: pd.Series) -> tuple[pd.DataFrame, str | None]:
    with closing(ro_connect("meta")) as con:
        raw = pd.read_sql("select * from market_macro_daily order by date", con)
        last = str(raw["date"].dropna().max()) if len(raw) else None
    raw["date"] = raw["date"].astype(str)
    d = raw.set_index("date").reindex(dates.values).ffill().shift(ASOF_LAG_TRADING_DAYS)
    out = pd.DataFrame(index=dates.values)
    out["m2_cn10y"] = pd.to_numeric(d["cn10y"], errors="coerce")
    out["m2_shibor3m"] = pd.to_numeric(d["shibor_3m"], errors="coerce")
    out["m2_term_spread"] = out["m2_cn10y"] - out["m2_shibor3m"]
    mb = pd.to_numeric(d["margin_balance"], errors="coerce")
    out["m2b_margin_chg20"] = mb.pct_change(20)
    out["m2b_fin_buy_share"] = pd.to_numeric(d["margin_fin_buy"], errors="coerce") / mb
    return out, last


def _money(dates: pd.Series) -> tuple[pd.DataFrame, str | None]:
    with closing(ro_connect("meta")) as con:
        raw = pd.read_sql("select statMonth,m1YOY,m2YOY from macro_money_supply", con)
    raw = raw[raw["m1YOY"].notna() & raw["m2YOY"].notna()].copy()
    release = (pd.to_datetime(raw["statMonth"] + "-01")
               + pd.offsets.MonthEnd(0)
               + pd.Timedelta(days=MONTHLY_RELEASE_OFFSET_DAYS))
    raw.index = pd.Index(release.astype(str), name="date")
    raw = raw.sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    last = str(raw.index.max()) if len(raw) else None
    aligned = raw.reindex(dates.values).ffill().shift(ASOF_LAG_TRADING_DAYS)
    out = pd.DataFrame(index=dates.values)
    out["m6_m1yoy"] = pd.to_numeric(aligned["m1YOY"], errors="coerce")
    out["m6_m2yoy"] = pd.to_numeric(aligned["m2YOY"], errors="coerce")
    out["m6_m1m2_gap"] = out["m6_m1yoy"] - out["m6_m2yoy"]
    return out, last


def build() -> tuple[pd.DataFrame, dict]:
    panel = pd.read_parquet(cfg.MARKET_FEATURE_PANEL, columns=["date"])
    dates = panel["date"].astype(str).reset_index(drop=True)
    years = sorted({int(x[:4]) for x in dates})
    val, valuation_last = _valuation(years, dates)
    mac, macro_last = _macro_daily(dates)
    mon, money_last = _money(dates)
    out = val.join(mac).join(mon)
    out["m1_erp"] = 1.0 / np.exp(out["m1_pe_med"]) - out["m2_cn10y"] / 100.0
    out.insert(0, "date", dates.values)
    out = out[["date", *CANDIDATES]]

    today = datetime.now(timezone.utc).date()
    fresh = {
        "valuation": {"last": str(valuation_last),
                      "stale_days": (today - pd.Timestamp(valuation_last).date()).days if valuation_last else None},
        "market_macro_daily": {"last": macro_last,
                               "stale_days": (today - pd.Timestamp(macro_last).date()).days if macro_last else None},
        "macro_money_supply": {"last": money_last,
                               "stale_days": (today - pd.Timestamp(money_last).date()).days if money_last else None},
    }
    manifest = {
        "kind": "market_source_features",
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_tables": ["data/clean/daily_{year}.parquet", "stock_meta.market_macro_daily",
                          "stock_meta.macro_money_supply"],
        "fields": CANDIDATES,
        "asof": {"trading_lag_days": ASOF_LAG_TRADING_DAYS,
                 "monthly_release_offset_days": MONTHLY_RELEASE_OFFSET_DAYS},
        "g2_max_stale_days": G2_MAX_STALE_DAYS,
        "source_freshness": fresh,
        "note": "实验派生，不写 clean/features 权威面板；停更链由 72 门禁按链判定",
    }
    return out, manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="market 层候选源特征（实验派生）")
    ap.add_argument("--out", default=str(cfg.DATA_DIR / "experiments" / "market_source_features"),
                    help="实验输出目录，不得指向 clean/features")
    args = ap.parse_args()
    out_dir = Path(args.out).resolve()
    if out_dir == cfg.CLEAN_DIR or out_dir == cfg.FEATURES_DIR or out_dir.is_relative_to(cfg.CLEAN_DIR):
        raise SystemExit("禁止写入 clean/features 权威目录")
    t0 = time.time()
    panel, manifest = build()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for y, g in panel.groupby(panel["date"].str[:4]):
        p = out_dir / f"features_{y}.parquet"
        g.to_parquet(p, engine="pyarrow", compression="zstd", index=False)
        rows[y] = {"rows": int(len(g)), "date_min": str(g["date"].min()),
                   "date_max": str(g["date"].max())}
    manifest["years"] = rows
    manifest["seconds"] = round(time.time() - t0, 1)
    cfg.META_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.META_DIR / "market_source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    stale = {k: v["stale_days"] for k, v in manifest["source_freshness"].items()}
    print(f"rows={len(panel)} years={len(rows)} sec={manifest['seconds']} stale_days={stale}")


if __name__ == "__main__":
    main()
