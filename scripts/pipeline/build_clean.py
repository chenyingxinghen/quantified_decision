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
    python scripts/pipeline/build_clean.py                # 现役数据截至 Val 末
    python scripts/pipeline/build_clean.py --years 2023 2024
    python scripts/pipeline/build_clean.py --dry-run       # 只比对指纹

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
from core.data import io as common  # noqa: E402

LOG = common.get_logger("clean", "build_clean.log")


# ---------------------------------------------------------------- 轻量全历史表

from core.data.clean import build_year, load_asof_sources, load_basic, load_nav_frame, verify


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
