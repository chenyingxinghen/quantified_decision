"""市场日频面板（Stage 0 规则基线的 L0 输入）。

落地顺序：Clean 层之后的补充。原设计把 index_daily / market_sentiment /
market_macro_daily 留给 L0 按需加载，本脚本把它们落成一份对齐到交易日历的
日频面板，供 L0 门控、beta 剥离、F 族个股级敏感度计算共用。

定案约束
--------
* B6：`market_macro_daily` 停更（2026-08-24）→ **数值列一律剔除**，只保留
  `is_macro_stale` 知情标记。绝不静默 ffill（旧项目第 9 条坑）。
* F 族红线（02 §1.3）：市场级列每天对全部股票同值，在加性模型里零截面
  判别力。本面板**仅供** L0 门控 / beta 基准 / 构造个股级敏感度，不得直接
  拼进 L2 特征。
* 原始库只读；现役构建和 `--development` 的行情均截至 Val 末。
* 默认输出 `data/clean/market_daily.parquet`。

用法：python scripts/pipeline/build_market_daily.py [--development]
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from core.data import io as common  # noqa: E402

LOG = common.get_logger("market", "build_market_panel.log")

SENTIMENT_COLS = [
    "up_ratio", "strong_up_ratio", "down_ratio", "limit_up_ratio",
    "limit_down_ratio", "mean_return", "total_volume", "adv_vol_ratio",
    "breadth_ma20",
]


def market_breadth_from_clean(*, end: str | None = None) -> pd.DataFrame:
    """从 clean 面板按日算全市场等权收益 / 上涨家数占比 / 有效股票数。

    只读 date / pctChg / is_suspended 三列，不载入全表面板。
    """
    rows = []
    filters = None if end is None else [("date", "<=", end)]
    for f in sorted(cfg.CLEAN_DIR.glob("daily_*.parquet")):
        year = f.stem.removeprefix("daily_")
        if end is not None and (not year.isdecimal() or int(year) > int(end[:4])):
            continue
        d = pd.read_parquet(f, columns=["date", "pctChg", "is_suspended"], filters=filters)
        d = d[d["is_suspended"] == 0]
        g = d.groupby("date")["pctChg"]
        rows.append(pd.DataFrame({
            "mkt_ret_ew": g.mean() / 100.0,
            "mkt_breadth": d.assign(up=(d["pctChg"] > 0).astype(np.int8))
                            .groupby("date")["up"].mean(),
            "mkt_n_stocks": g.size(),
        }).reset_index())
    out = pd.concat(rows, ignore_index=True).sort_values("date").reset_index(drop=True)
    LOG.info("  全市场等权口径：%d 交易日，%s ~ %s",
             len(out), out["date"].min(), out["date"].max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--development", action="store_true", help="只读截至 Val 末的行情（现役默认）")
    args = ap.parse_args()
    bounded = args.development or cfg.DATA_DIR == cfg.ACTIVE_DATA_DIR
    end = cfg.SPLIT["val_end"] if bounded else None
    t0 = time.time()
    daily_con = common.ro_connect("daily")
    meta_con = common.ro_connect("meta")
    try:
        where = " WHERE date<=?" if end is not None else ""
        params = None if end is None else (end,)
        idx = pd.read_sql("SELECT code, date, close, pctChg FROM index_daily" + where, daily_con, params=params)
        cal = pd.read_sql("SELECT DISTINCT date FROM daily_data" + where + " ORDER BY date", daily_con, params=params)
        sent = pd.read_sql(f"SELECT date, {', '.join(SENTIMENT_COLS)} FROM market_sentiment" + where,
                           meta_con, params=params)
        macro_max = meta_con.execute(
            "SELECT MAX(date) FROM market_macro_daily").fetchone()[0]
        ind_max = meta_con.execute(
            "SELECT MAX(update_date) FROM stock_industry").fetchone()[0]
    finally:
        daily_con.close()
        meta_con.close()

    LOG.info("指数 %d 行 / %d 代码；情绪 %d 行；macro 最晚 %s；行业最晚 %s",
             len(idx), idx["code"].nunique(), len(sent), macro_max, ind_max)

    # 指数宽表：6 个代码各出 close / pctChg 两列
    idx["pctChg"] = pd.to_numeric(idx["pctChg"], errors="coerce")
    idx["close"] = pd.to_numeric(idx["close"], errors="coerce")
    wide_c = idx.pivot(index="date", columns="code", values="close")
    wide_r = idx.pivot(index="date", columns="code", values="pctChg")
    wide_c.columns = [f"idx_{c.replace('.', '_')}_close" for c in wide_c.columns]
    wide_r.columns = [f"idx_{c.replace('.', '_')}_ret" for c in wide_r.columns]
    wide = wide_c.join(wide_r, how="outer").reset_index()

    # sentiment 去重（该表无唯一约束）
    sent = (sent.drop_duplicates("date", keep="last")
            .sort_values("date").reset_index(drop=True))

    panel = cal.merge(wide, on="date", how="left") \
               .merge(sent, on="date", how="left") \
               .merge(market_breadth_from_clean(), on="date", how="left")

    # 知情标记：停更区间显式标 1，不填数值
    panel["is_macro_stale"] = (panel["date"] > str(macro_max)).astype(np.int8)
    panel["is_industry_stale"] = (panel["date"] > str(ind_max)).astype(np.int8)
    panel["macro_last_date"] = str(macro_max)
    panel["industry_last_date"] = str(ind_max)

    # 指数收益单位转为小数（与 mkt_ret_ew 一致）
    for c in wide_r.columns:
        panel[c] = panel[c] / 100.0

    # 排序与覆盖率检查
    panel = panel.sort_values("date").reset_index(drop=True)
    cov = {c: round(float(panel[c].notna().mean()), 4)
           for c in panel.columns if c.startswith("idx_") or c in SENTIMENT_COLS}

    out = cfg.CLEAN_DIR / "market_daily.parquet"
    panel.to_parquet(out, engine="pyarrow", compression="zstd", index=False)

    meta = {
        "layer": "clean/market", "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rows": int(len(panel)), "date_min": str(panel["date"].min()),
        "date_max": str(panel["date"].max()), "columns": int(panel.shape[1]),
        "macro_excluded": True,
        "macro_last_date": str(macro_max), "industry_last_date": str(ind_max),
        "coverage": cov,
        "note": "市场级列仅供 L0 门控 / beta 基准 / 个股级敏感度构造，不得直接进 L2",
    }
    rp = cfg.META_DIR / "market_panel_manifest.json"
    rp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG.info("输出 %s：%d 行 / %d 列，耗时 %.1fs", out, len(panel),
             panel.shape[1], time.time() - t0)
    LOG.info("manifest -> %s", rp)
    for c, v in cov.items():
        if v < 0.95:
            LOG.warning("  覆盖率偏低 %s = %.3f", c, v)


if __name__ == "__main__":
    main()
