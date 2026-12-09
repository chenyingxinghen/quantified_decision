"""业绩预告补充源：东方财富批量接口 → data/supplement/forecast_eastmoney.parquet。

背景（日志 41 §2）：baostock 的 `performance_forecast` 只按单票查询，实测 36 s/票，
全市场补齐不可行；且本项目硬链接库的同步停在 2026-08-14，缺 2026Q3/Q4 预告。
东财 datacenter 批量接口无需 key，一页 50 条，可按公告日区间拉全市场，作为
**补充源**（长期免费、公开、历史可回溯），不改写原始只读库。

用法：
    python scripts/data/fetch_forecast_supplement.py --start 2026-07-01
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import requests

from config import pipeline as cfg

URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
BASE = {
    "sortColumns": "NOTICE_DATE", "sortTypes": "-1", "pageSize": "50",
    "reportName": "RPT_PUBLIC_OP_NEWPREDICT", "columns": "ALL",
}
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _get(page: int, start: str, end: str) -> dict:
    flt = f"(NOTICE_DATE>='{start}')(NOTICE_DATE<='{end}')"
    q = dict(BASE, pageNumber=str(page), filter=flt)
    for attempt in range(3):
        try:
            r = requests.get(URL, params=q, headers=HEADERS, timeout=30)
            j = r.json()
            if j.get("result"):
                return j
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1.0 + attempt)
    return {}


def fetch(start: str, end: str) -> pd.DataFrame:
    first = _get(1, start, end)
    pages = int((first.get("result") or {}).get("pages", 0) or 0)
    rows = list((first.get("result") or {}).get("data", []) or [])
    for p in range(2, pages + 1):
        j = _get(p, start, end)
        rows.extend((j.get("result") or {}).get("data", []) or [])
        time.sleep(0.15)
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    if "PREDICT_FINANCE" in d.columns:
        prio = {"归属于上市公司股东的净利润": 0, "净利润": 1}
        d["_prio"] = d["PREDICT_FINANCE"].map(prio).fillna(2)
        d = d[d["_prio"] < 2]
    d["code"] = d["SECURITY_CODE"].astype(str).str.zfill(6)
    d["pub_date"] = pd.to_datetime(d["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    d["stat_date"] = pd.to_datetime(d["REPORT_DATE"]).dt.strftime("%Y-%m-%d")
    d["ftype"] = d["PREDICT_TYPE"]
    d["chg_up"] = pd.to_numeric(d.get("ADD_AMP_UPPER"), errors="coerce")
    d["chg_dn"] = pd.to_numeric(d.get("ADD_AMP_LOWER"), errors="coerce")
    keep = ["code", "pub_date", "stat_date", "ftype", "chg_up", "chg_dn"]
    out = d[keep].dropna(subset=["code", "pub_date", "stat_date"])
    out = out[out["code"].str.match(r"^(00|30|60|68)")]
    if "_prio" in out.columns:
        out = out.sort_values(["code", "stat_date", "pub_date", "_prio"], kind="stable")
        out = out.drop_duplicates(["code", "stat_date", "pub_date"], keep="first")
    else:
        out = out.sort_values(["code", "stat_date", "pub_date", "ftype"], kind="stable")
        out = out.drop_duplicates(["code", "stat_date", "pub_date", "ftype"], keep="first")
    return out.sort_values(["pub_date", "code"], kind="stable").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-07-01")
    ap.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    args = ap.parse_args()
    t0 = time.time()
    d = fetch(args.start, args.end)
    out = cfg.ROOT / "data" / "supplement" / "forecast_eastmoney.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
    meta = {"source": URL, "window": [args.start, args.end], "rows": int(len(d)),
            "codes": int(d["code"].nunique()) if len(d) else 0,
            "stat_dates": sorted(d["stat_date"].unique().tolist()) if len(d) else [],
            "seconds": round(time.time() - t0, 1)}
    (out.parent / "forecast_eastmoney.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
