"""Clean 层：原始日线 -> 清洗后面板（Parquet 按年分片）。

落地顺序第 1~2 步（01 §6 / 02 §6）：
  1. 数据指纹（B5 护栏）
  2. 过滤/标注规则、as-of join、nav 构造、数据质量与新鲜度报告

设计要点
--------
* 原始库一律 mode=ro；现役产物与日志只写入 data/。
* **保留全量行 + 打标志位**，不物理删除。理由：nav 需要连续交易日历、
  停牌日须填 0 收益而非跳过；下游需要知道"哪天不可交易"。
  逻辑过滤在 Sample 层按 is_tradable 执行。
* as-of join 三处：财务按 pub_date、行业按 update_date、
  涨跌停限价按 (date, board, is_st)。全部带 as-of 日期列，供前视自检。
* nav = cumprod(1 + pctChg/100)，全历史连续、按 code 分组；停牌日收益记 0。
  下游所有基于 nav 的特征必须满足尺度不变 f(c*nav) = f(nav)。

用法
----
    python scripts/pipeline/01_build_clean.py                # 现役数据截至 Val 末
    python scripts/pipeline/01_build_clean.py --years 2023 2024
    python scripts/pipeline/01_build_clean.py --dry-run       # 只比对指纹

`--development` 显式启用同一边界，也可用于隔离复现目录。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

LOG = common.get_logger("clean", "build_clean.log")


# ---------------------------------------------------------------- 轻量全历史表
def load_nav_frame(con, *, end: str | None = None) -> tuple[pd.DataFrame, list[str], dict]:
    """读全历史 (code, date, pctChg, tradestatus)，构造 nav / stale_days / 交易日历。

    只取 4 列，约 1500 万行；nav 必须全历史连续，不能按年重置。
    """
    t0 = time.time()
    LOG.info("读取轻量全历史表 (code,date,pctChg,tradestatus) ...")
    query = "SELECT code, date, pctChg, tradestatus FROM daily_data"
    df = pd.read_sql(query if end is None else query + " NOT INDEXED WHERE date<=?", con,
                     params=None if end is None else (end,))
    LOG.info("  读入 %d 行，耗时 %.1fs", len(df), time.time() - t0)

    df["pctChg"] = pd.to_numeric(df["pctChg"], errors="coerce")
    df["tradestatus"] = pd.to_numeric(df["tradestatus"], errors="coerce")
    df["suspended"] = (df["tradestatus"].fillna(0) != 1) | df["pctChg"].isna()
    df["ret"] = (df["pctChg"].mask(df["suspended"], 0.0) / 100.0).clip(lower=-0.99)

    df = df.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    g = df.groupby("code", sort=False, observed=True)

    # 复权净值：全历史连续累乘
    df["nav"] = (1.0 + df["ret"]).groupby(df["code"], sort=False).cumprod()

    # 连续停牌天数（跨年不断）
    susp = df["suspended"].astype(np.int8)
    grp_id = (susp != susp.shift(1)).cumsum()   # 连续段编号
    df["stale_days"] = susp.groupby([df["code"], grp_id]).cumsum().astype(np.int16)
    # 上面按 (code, grp) 累计时，非停牌段累计为 0，正确

    cal = sorted(df["date"].unique().tolist())
    first_day = g["date"].min().to_dict()

    out = df[["code", "date", "nav", "stale_days"]].copy()
    out["year"] = out["date"].str[:4]
    LOG.info("  nav 构造完成：%d 交易日，%d 只股票，%.1fs",
             len(cal), len(first_day), time.time() - t0)
    return out, cal, first_day


# ---------------------------------------------------------------- 元数据
def load_basic(con) -> pd.DataFrame:
    df = pd.read_sql(
        "SELECT code, code_name, ipoDate, outDate, type, status FROM stock_basic", con)
    df["board"] = df["code"].map(cfg.to_board)
    return df


def load_asof_sources(*, end: str | None = None):
    """返回 (finance dict, industry df, limit df)，日期统一为 datetime。"""
    fin_con = common.ro_connect("finance")
    meta_con = common.ro_connect("meta")
    daily_con = common.ro_connect("daily")
    try:
        finance = {}
        for table, cols in cfg.FINANCE_TABLES.items():
            q = f"SELECT code, pub_date, stat_date, {', '.join(cols)} FROM {table}"
            f = pd.read_sql(q if end is None else q + " WHERE pub_date<=?", fin_con,
                            params=None if end is None else (end,))
            # 上游存在空字符串等脏值，统一转数值，避免 object dtype 写 Parquet 失败
            for c in cols:
                f[c] = pd.to_numeric(f[c], errors="coerce")
            # 同一 (code,pub_date) 可能对应多个报告期；取 stat_date 最新的一条
            f = (f.sort_values(["code", "pub_date", "stat_date"])
                  .drop_duplicates(["code", "pub_date"], keep="last")
                  .reset_index(drop=True))
            f["pub_dt"] = pd.to_datetime(f["pub_date"], errors="coerce")
            f["stat_dt"] = pd.to_datetime(f["stat_date"], errors="coerce")
            f = f.dropna(subset=["pub_dt", "stat_dt"])
            # 点时口径：同一报告期只取**最早公布**的版本，事后更正不回灌历史
            f = (f.sort_values(["code", "stat_dt", "pub_dt"], kind="stable")
                  .drop_duplicates(["code", "stat_dt"], keep="first")
                  .reset_index(drop=True))
            # 列名前缀，避免四表之间重名
            ren = {c: f"fin_{c}" for c in cols}
            f = f.rename(columns=ren)
            finance[table] = f[["code", "stat_dt", "pub_dt", "pub_date", "stat_date"]
                                + list(ren.values())]
            LOG.info("  财务 %-18s %7d 行, pub_date %s ~ %s",
                     table, len(f), f["pub_date"].min(), f["pub_date"].max())

        q = "SELECT code, update_date, industry, industry_classification FROM stock_industry"
        ind = pd.read_sql(q if end is None else q + " WHERE update_date<=?", meta_con,
                          params=None if end is None else (end,))
        ind["upd_dt"] = pd.to_datetime(ind["update_date"], errors="coerce")
        ind = (ind.dropna(subset=["upd_dt"])
               .sort_values("upd_dt", kind="stable").reset_index(drop=True))
        ind = ind.rename(columns={"industry": "industry_name",
                                  "industry_classification": "industry_class"})
        LOG.info("  行业快照 %d 行, update_date %s ~ %s",
                 len(ind), ind["update_date"].min(), ind["update_date"].max())

        q = "SELECT date, board, is_st, limit_pct, inferred FROM price_limit_history"
        lim = pd.read_sql(q if end is None else q + " WHERE date<=?", daily_con,
                          params=None if end is None else (end,))
        lim["lim_dt"] = pd.to_datetime(lim["date"], errors="coerce")
        lim = (lim.dropna(subset=["lim_dt"])
               .sort_values("lim_dt", kind="stable").reset_index(drop=True))
        lim["is_st"] = lim["is_st"].fillna(0).astype(np.int8)
        lim["limit_pct"] = pd.to_numeric(lim["limit_pct"], errors="coerce")
        lim["inferred"] = pd.to_numeric(lim["inferred"], errors="coerce").fillna(0).astype(np.int8)
        lim["source"] = "original"
        LOG.info("  涨跌停限价 %d 行, date %s ~ %s",
                 len(lim), lim["date"].min(), lim["date"].max())

        # 合并缺口期反推重建补丁（02_rebuild_price_limit.py 产出，绝不写回原始库）
        patch_path = cfg.CLEAN_DIR / "price_limit_extended.parquet"
        if patch_path.exists():
            p = pd.read_parquet(patch_path)
            p["lim_dt"] = pd.to_datetime(p["date"], errors="coerce")
            p["source"] = "rebuilt"
            keep = ["lim_dt", "date", "board", "is_st", "limit_pct", "inferred", "source"]
            lim = pd.concat([lim[keep], p[keep]], ignore_index=True)
            lim = lim.sort_values("lim_dt", kind="stable").reset_index(drop=True)
            # merge_asof 的 by 列要求左右 dtype 完全一致
            lim["is_st"] = lim["is_st"].astype(np.int8)
            lim["inferred"] = lim["inferred"].astype(np.int8)
            lim["limit_pct"] = pd.to_numeric(lim["limit_pct"], errors="coerce")
            LOG.info("  已合并限价重建补丁 %d 行，覆盖至 %s", len(p), p["date"].max())
    finally:
        fin_con.close()
        meta_con.close()
        daily_con.close()
    return finance, ind, lim


# ---------------------------------------------------------------- 年度处理
def _max_date_cols(df: pd.DataFrame, prefix: str, tables) -> np.ndarray:
    """多列日期取最大值（忽略缺失）。用 datetime64 + numpy，避免 object 逐元素比较。"""
    arr = np.column_stack([
        pd.to_datetime(df[f"{prefix}_{t}"], errors="coerce").to_numpy() for t in tables])
    all_missing = np.isnat(arr).all(axis=1)
    filled = np.where(np.isnat(arr), np.datetime64("1900-01-01"), arr)
    mx = pd.Series(np.max(filled, axis=1))
    out = mx.dt.strftime("%Y-%m-%d").to_numpy(dtype=object)
    out[all_missing] = None
    return out


def _finance_values(df: pd.DataFrame, f: pd.DataFrame, table: str,
                    cols: list[str]) -> pd.DataFrame:
    """点时关联单张财务表：取「pub_date ≤ t 中报告期 stat_date 最新」的那一期。

    不能直接用 `merge_asof(pub_dt)`：晚披露的旧期报告（补报/更正）会在公布日
    覆盖已经知道的更新季度，实测 2024 年有 4,258 条可交易样本被旧期覆盖。
    做法：按公布事件排序取报告期累计最大，再用 (code, 报告期) 回填数值。

    实现用整数组合键 + searchsorted（纯 numpy），避免对百万行做重复 sort/merge。
    """
    P = f[["code", "stat_dt", "pub_dt", "pub_date", "stat_date"] + cols].copy()
    P = P.sort_values(["code", "pub_dt"], kind="stable").reset_index(drop=True)
    P["_best"] = P.groupby("code", sort=False)["stat_dt"].cummax()

    V = (P.sort_values(["code", "stat_dt"], kind="stable")
          .drop_duplicates(["code", "stat_dt"])
          .drop(columns=["pub_dt"])
          .set_index(["code", "stat_dt"]))
    Vv = V.reindex(pd.MultiIndex.from_arrays([P["code"], P["_best"]])).reset_index(drop=True)
    P = pd.concat([P[["code", "pub_dt"]].reset_index(drop=True), Vv], axis=1)

    cid, uniques = pd.factorize(P["code"], sort=True)
    ev_day = P["pub_dt"].to_numpy().astype("datetime64[D]").astype(np.int64)
    key = cid.astype(np.int64) * 100000 + ev_day

    dcid = pd.Categorical(df["code"], categories=uniques).codes.astype(np.int64)
    d_day = df["date_dt"].to_numpy().astype("datetime64[D]").astype(np.int64)
    qkey = np.where(dcid >= 0, dcid * 100000 + d_day, -1)
    pos = np.searchsorted(key, qkey, side="right") - 1
    pos_c = np.clip(pos, 0, len(key) - 1)
    ok = (pos >= 0) & (dcid >= 0) & (cid[pos_c] == dcid)

    out = {f"fin_pub_date_{table}": np.where(ok, P["pub_date"].to_numpy()[pos_c], None),
           f"fin_stat_date_{table}": np.where(ok, P["stat_date"].to_numpy()[pos_c], None)}
    for c in cols:
        out[c] = np.where(ok, P[c].to_numpy()[pos_c], np.nan)
    return pd.DataFrame(out, index=df.index)


def build_year(year: str, con, nav_year: pd.DataFrame, basic: pd.DataFrame,
               finance: dict, ind: pd.DataFrame, lim: pd.DataFrame,
               cal: list[str], first_day: dict, limit_max_dt) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    q = f"SELECT {', '.join(cfg.DAILY_COLS)} FROM daily_data WHERE date >= '{year}-01-01' AND date <= '{year}-12-31'"
    df = pd.read_sql(q, con)
    if df.empty:
        return df, {"year": year, "rows": 0}

    # 上游 REAL 列可能混入空字符串，统一转数值
    num_cols = ["open", "high", "low", "close", "preclose", "volume", "amount",
                "turnover_rate", "tradestatus", "pctChg", "peTTM", "pbMRQ",
                "psTTM", "pcfNcfTTM", "is_st"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["date_dt"] = pd.to_datetime(df["date"])
    df["year"] = year
    df["board"] = df["code"].map(cfg.to_board)
    df["is_st"] = df["is_st"].fillna(0).astype(np.int8)

    # ---- 基础元数据 ----
    df = df.merge(basic[["code", "code_name", "ipoDate", "outDate", "type", "status"]],
                  on="code", how="left", validate="many_to_one")

    # ---- 标志位 ----
    df["is_suspended"] = ((df["tradestatus"].fillna(0) != 1) |
                          df["pctChg"].isna()).astype(np.int8)
    df["is_one_word"] = ((df["high"] == df["low"]) &
                         (df["tradestatus"] == 1)).astype(np.int8)
    df["is_outlier"] = (df["pctChg"].abs() > cfg.OUTLIER_PCT).fillna(False).astype(np.int8)

    # 上市首 60 个交易日（用交易日历位置，不是自然日；字符串字典序=时间序）
    cal_pos = {d: i for i, d in enumerate(cal)}
    cal_arr = np.array(cal)
    ipo_str = df["ipoDate"].fillna("").to_numpy(dtype=str)
    ipo_in_range = (df["ipoDate"].notna() & (df["ipoDate"] >= cal[0])).to_numpy()
    ipo_idx = np.where(ipo_in_range,
                       np.searchsorted(cal_arr, ipo_str, side="left"),
                       -10 ** 6)
    cur_idx = df["date"].map(cal_pos).to_numpy()
    df["is_new"] = ((cur_idx - ipo_idx) < cfg.NEW_LISTING_DAYS).astype(np.int8)
    # 数据起点前已上市的老股不标 is_new
    df.loc[~ipo_in_range, "is_new"] = 0

    out_dt = pd.to_datetime(df["outDate"], errors="coerce")
    df["is_delisted_after"] = (out_dt.notna() & (df["date_dt"] > out_dt)).astype(np.int8)

    # ---- nav / stale_days（全历史算好，按年切） ----
    df = df.merge(nav_year[["code", "date", "nav", "stale_days"]],
                  on=["code", "date"], how="left", validate="one_to_one")

    # ---- as-of join：行业 ----
    df = df.sort_values("date_dt", kind="stable").reset_index(drop=True)
    df = pd.merge_asof(
        df, ind[["code", "upd_dt", "update_date", "industry_name", "industry_class"]],
        left_on="date_dt", right_on="upd_dt", by="code", direction="backward")
    df = df.rename(columns={"update_date": "ind_asof_date"})

    # ---- 点时 join：财务四表（取「已公布且报告期最新」的一期）----
    # 结果先攒在独立小表里再一次性拼接：逐列赋值会给整张宽表反复复制（实测 240s）
    fin_parts = [_finance_values(df, f, table,
                                 [f"fin_{c}" for c in cfg.FINANCE_TABLES[table]])
                 for table, f in finance.items()]
    df = pd.concat([df, pd.concat(fin_parts, axis=1)], axis=1)
    df["fin_pub_date"] = _max_date_cols(df, "fin_pub_date", list(finance))
    df["fin_stat_date"] = _max_date_cols(df, "fin_stat_date", list(finance))

    # ---- as-of join：涨跌停限价 ----
    right = lim[["lim_dt", "date", "board", "is_st", "limit_pct", "inferred", "source"]].copy()
    right = right.rename(columns={"date": "lim_asof_date",
                                  "inferred": "lim_inferred",
                                  "source": "limit_source"})
    df = pd.merge_asof(df, right, left_on="date_dt", right_on="lim_dt",
                       by=["board", "is_st"], direction="backward")
    df = df.drop(columns=["lim_dt"])
    # 缺口期显式标记，不静默填充（B4 / 02 §5）；重建来的记录单独标记来源
    df["limit_pct_gap"] = (df["limit_pct"].isna() |
                           (df["date_dt"] > limit_max_dt)).astype(np.int8)
    df["limit_is_rebuilt"] = (df["limit_source"] == "rebuilt").astype(np.int8)

    # ---- 涨跌停 / 可成交判定 ----
    lp = df["limit_pct"] * 100.0
    df["is_limit_up"] = ((df["pctChg"] >= lp - cfg.LIMIT_TOL) &
                         df["limit_pct"].notna()).astype(np.int8)
    df["is_limit_down"] = ((df["pctChg"] <= -lp + cfg.LIMIT_TOL) &
                           df["limit_pct"].notna()).astype(np.int8)
    df["is_buyable"] = ((df["is_suspended"] == 0) &
                        ~((df["is_limit_up"] == 1) & (df["is_one_word"] == 1)) &
                        (df["is_new"] == 0) &
                        (df["is_delisted_after"] == 0)).astype(np.int8)
    df["is_sellable"] = ((df["is_suspended"] == 0) &
                         ~((df["is_limit_down"] == 1) & (df["is_one_word"] == 1))
                         ).astype(np.int8)
    df["is_tradable"] = (df["is_buyable"] & df["is_sellable"]).astype(np.int8)

    df = df.drop(columns=["date_dt", "upd_dt", "year"])

    stats = {
        "year": year,
        "rows": int(len(df)),
        "codes": int(df["code"].nunique()),
        "dates": int(df["date"].nunique()),
        "suspended": int(df["is_suspended"].sum()),
        "st": int(df["is_st"].sum()),
        "new": int(df["is_new"].sum()),
        "delisted_after": int(df["is_delisted_after"].sum()),
        "one_word": int(df["is_one_word"].sum()),
        "limit_up": int(df["is_limit_up"].sum()),
        "limit_down": int(df["is_limit_down"].sum()),
        "outlier": int(df["is_outlier"].sum()),
        "tradable": int(df["is_tradable"].sum()),
        "limit_gap": int(df["limit_pct_gap"].sum()),
        "limit_rebuilt": int(df["limit_is_rebuilt"].sum()),
        "ind_hit": int(df["ind_asof_date"].notna().sum()),
        "fin_hit": int(df["fin_pub_date"].notna().sum()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    LOG.info("  %s: %7d 行 / %4d 只 / 可交易 %7d / 停牌 %6d / gap %6d  (%.1fs)",
             year, stats["rows"], stats["codes"], stats["tradable"],
             stats["suspended"], stats["limit_gap"], stats["elapsed_s"])
    return df, stats


# ---------------------------------------------------------------- 自检
def verify(df: pd.DataFrame, label: str) -> list[str]:
    """前视 / 一致性硬断言。失败直接抛错，不静默放行。"""
    errs = []
    left = pd.to_datetime(df["date"])
    for col in ["ind_asof_date", "fin_pub_date", "lim_asof_date"]:
        if col in df.columns:
            right = pd.to_datetime(df[col], errors="coerce")
            bad = (right.notna() & (right > left)).sum()
            if bad:
                errs.append(f"{label}: {col} 有 {bad} 行晚于当日（前视）")
    if (df["nav"] <= 0).any():
        errs.append(f"{label}: nav 存在非正值")
    n_nav_null = int(df["nav"].isna().sum())
    if n_nav_null:
        errs.append(f"{label}: nav 缺失 {n_nav_null} 行")
    if len(df) and df["is_tradable"].sum() > df["is_buyable"].sum():
        errs.append(f"{label}: is_tradable 多于 is_buyable")
    if len(df) and (df["stale_days"] < 0).any():
        errs.append(f"{label}: stale_days 出现负值")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="*", default=None, help="只处理指定年份")
    ap.add_argument("--dry-run", action="store_true", help="只比对指纹，不写 parquet")
    ap.add_argument("--development", action="store_true", help="只读截至 Val 末的行情（现役默认）")
    args = ap.parse_args()
    bounded = args.development or cfg.DATA_DIR == cfg.ACTIVE_DATA_DIR
    end = cfg.SPLIT["val_end"] if bounded else None
    if end is not None and any(not y.isdecimal() or not 2009 <= int(y) <= int(end[:4])
                               for y in (args.years or ())):
        ap.error("开发期年份必须在 2009 至验证期末之间")

    t_all = time.time()
    LOG.info("=" * 70)
    LOG.info("Clean 层启动 | 原始库只读 | 派生数据落 data/clean/")

    # ---- 1. 数据指纹 ----
    fp = common.db_fingerprint()
    comparable, fp_msg = common.compare_fingerprint(fp)
    LOG.info("数据指纹: %s | sha=%s", fp_msg, fp["fingerprint_sha256"])
    fp_path = None
    if not args.dry_run:
        fp_path = common.save_fingerprint(time.strftime("%Y%m%d_%H%M%S"), fp)
        LOG.info("指纹已写 %s", fp_path)
    if args.dry_run:
        LOG.info("dry-run 结束（未写指纹/latest，未写 parquet）")
        return

    # ---- 2. 元数据 + 轻量全历史表 ----
    LOG.info("载入元数据与 as-of 源表 ...")
    meta_con = common.ro_connect("meta")
    try:
        basic = load_basic(meta_con)
    finally:
        meta_con.close()
    finance, ind, lim = load_asof_sources(end=end)
    limit_max_dt = pd.Timestamp(lim["lim_dt"].max())

    con = common.ro_connect("daily")
    try:
        nav_all, cal, first_day = load_nav_frame(con, end=end)
        years = args.years or sorted(nav_all["year"].unique().tolist())
        nav_by_year = {y: g.drop(columns="year")
                       for y, g in nav_all.groupby("year", sort=True)}
        del nav_all

        LOG.info("待处理年份: %s", ", ".join(years))
        all_stats, all_errs, total_rows = [], [], 0
        for y in years:
            if y not in nav_by_year:
                LOG.warning("  %s 无数据，跳过", y)
                continue
            df, stats = build_year(y, con, nav_by_year[y], basic, finance, ind,
                                   lim, cal, first_day, limit_max_dt)
            if df.empty:
                continue
            all_errs.extend(verify(df, y))
            path = common.write_parquet_year(df, y, "clean", prefix="daily")
            stats["file"] = path.name
            stats["size_mb"] = round(path.stat().st_size / 1024 ** 2, 2)
            all_stats.append(stats)
            total_rows += len(df)
        if all_errs:
            raise AssertionError("自检失败:\n  " + "\n  ".join(all_errs))
    finally:
        con.close()

    # ---- 3. 数据质量与新鲜度报告 ----
    # 单年重跑时保留其他年份的统计，避免质量报告被覆盖成只有一年
    prev_report_path = cfg.META_DIR / "quality_report_clean.json"
    if prev_report_path.exists():
        try:
            old = json.loads(prev_report_path.read_text(encoding="utf-8"))
            merged = {str(s["year"]): s for s in old.get("years", []) if "year" in s}
            for s in all_stats:
                merged[str(s["year"])] = s
            all_stats = [merged[y] for y in sorted(merged)]
            total_rows = sum(int(s.get("rows", 0)) for s in all_stats)
        except (json.JSONDecodeError, KeyError, TypeError, OSError) as e:
            LOG.warning("历史质量报告合并失败（忽略）: %s", e)

    daily_max = fp["databases"]["daily"]["tables"]["daily_data"]["max_date"]
    stale_cutoff = (pd.Timestamp(str(daily_max)[:10]) -
                    pd.Timedelta(days=35)).strftime("%Y-%m-%d")
    freshness = {}
    for db_key, tables in fp["databases"].items():
        for t, info in tables["tables"].items():
            md = info.get("max_date")
            if md:
                freshness[f"{db_key}.{t}"] = {
                    "max_date": md,
                    "is_stale": bool(str(md)[:10] < stale_cutoff),
                }

    report = {
        "layer": "clean",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fingerprint_sha256": fp["fingerprint_sha256"],
        "fingerprint_comparable": comparable,
        "fingerprint_note": fp_msg,
        "total_rows": int(total_rows),
        "years": all_stats,
        "freshness": freshness,
        "rules": {
            "keep_all_rows_with_flags": True,
            "filter_at": "sample_layer via is_tradable",
            "nav": "cumprod(1+pctChg/100), suspended=0 return, scale-invariant required",
            "asof": ["finance:pub_date", "stock_industry:update_date",
                     "price_limit_history:(date,board,is_st)"],
            "new_listing_days": cfg.NEW_LISTING_DAYS,
            "outlier_pct": cfg.OUTLIER_PCT,
            "limit_tol": cfg.LIMIT_TOL,
        },
        "checks": "all passed (no look-ahead, nav>0, flag consistency)",
    }
    common.write_manifest("clean", {
        "layer": "clean", "fingerprint_sha256": fp["fingerprint_sha256"],
        "total_rows": int(total_rows), "years": [s["year"] for s in all_stats],
        "schema_version": 1, "source_end": end, "years_built": years,
    })
    out = cfg.META_DIR / "quality_report_clean.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 人可读摘要
    lines = ["# Clean 层数据质量报告", "",
             f"生成时间：{report['generated_at']}  ",
             f"数据指纹：`{fp['fingerprint_sha256']}` — {fp_msg}  ",
             f"总行数：{total_rows:,}　年份数：{len(all_stats)}", "",
             "## 年度统计", "",
             "| 年 | 行数 | 股票 | 可交易 | 停牌 | ST | 新股 | 退市后 | 一字板 | 异常值 | 限价缺口 | 限价重建 | 行业命中 | 财务命中 | 文件(MB) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in all_stats:
        lines.append(
            f"| {s['year']} | {s['rows']:,} | {s['codes']} | {s['tradable']:,} | "
            f"{s['suspended']:,} | {s['st']:,} | {s['new']:,} | {s['delisted_after']:,} | "
            f"{s['one_word']:,} | {s['outlier']:,} | {s['limit_gap']:,} | "
            f"{s.get('limit_rebuilt', 0):,} | {s['ind_hit']:,} | {s['fin_hit']:,} | "
            f"{s.get('size_mb', 0)} |")
    lines += ["", "## 新鲜度（日线最新 " + str(daily_max) + "）", "",
              "| 表 | 最新日期 | 是否停更 |", "|---|---|---|"]
    for k, v in freshness.items():
        lines.append(f"| `{k}` | {v['max_date']} | {'⚠ 是' if v['is_stale'] else '否'} |")
    lines += ["", "## 自检", "", "- 无前视：`ind_asof_date` / `fin_pub_date` / `lim_asof_date` 均 ≤ 当日",
              "- `nav > 0`；`is_tradable ⊆ is_buyable`；`stale_days ≥ 0`",
              "- 全部通过。", "",
              "> 注：Clean 层保留全量行并打标志位，逻辑过滤在 Sample 层按 `is_tradable` 执行。"]
    md_path = cfg.LOGS_DIR / "clean_quality_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    LOG.info("完成：%d 行 / %d 年，耗时 %.1fs", total_rows, len(all_stats),
             time.time() - t_all)
    LOG.info("质量报告: %s | %s", out, md_path)


if __name__ == "__main__":
    main()
