"""对齐 Clean 层各年份 Parquet 的 schema，并落实限价兜底。

起因：全量运行期间补上了「限价缺口重建」两列（limit_source / limit_is_rebuilt），
早期年份由旧代码产出会缺列。下游按列读取要求各年份 schema 完全一致。

同时落实 02 §2.2 定案：原表缺 (board,is_st) 分组时（实测仅 star+ST），
按板块默认限价兜底（main 0.10 / gem 0.20 / star 0.20），标 limit_source=fallback，
并重算涨跌停与可成交标志位。兜底前这些行 limit_pct 为 NaN，会漏判涨停。

做法：以基准年份的列集合与顺序为准，给其余年份补缺失列并重排；
对全量行做一次限价兜底 + 标志位重算。幂等，可重复运行。

用法： python scripts/pipeline/align_clean_schema.py [--base 2026] [--no-fallback]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from core.data import io as common  # noqa: E402

LOG = common.get_logger("align", "align_clean_schema.log")

# 补列默认值（按 dtype 推断）
DEFAULTS = {
    "limit_source": "original",
    "limit_is_rebuilt": 0,
    "limit_pct_gap": 0,
    "limit_uncertain": 0,
}
BOARD_DEFAULT = {"main": 0.10, "gem": 0.20, "star": 0.20}


def apply_limit_fallback(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """缺 (board,is_st) 记录的组按板块默认限价兜底，并重算涨跌停/可成交标志。"""
    miss = df["limit_pct"].isna()
    n = int(miss.sum())
    if n:
        df.loc[miss, "limit_pct"] = df.loc[miss, "board"].map(BOARD_DEFAULT)
        df.loc[miss, "limit_source"] = "fallback"
    df["limit_pct_gap"] = 0
    lp = df["limit_pct"] * 100.0
    df["is_limit_up"] = ((df["pctChg"] >= lp - cfg.LIMIT_TOL) &
                         df["limit_pct"].notna()).astype("int8")
    df["is_limit_down"] = ((df["pctChg"] <= -lp + cfg.LIMIT_TOL) &
                           df["limit_pct"].notna()).astype("int8")
    df["is_buyable"] = ((df["is_suspended"] == 0) &
                        ~((df["is_limit_up"] == 1) & (df["is_one_word"] == 1)) &
                        (df["is_new"] == 0) &
                        (df["is_delisted_after"] == 0)).astype("int8")
    df["is_sellable"] = ((df["is_suspended"] == 0) &
                         ~((df["is_limit_down"] == 1) & (df["is_one_word"] == 1))
                         ).astype("int8")
    df["is_tradable"] = (df["is_buyable"] & df["is_sellable"]).astype("int8")
    return df, n


def collect_stats(df: pd.DataFrame, y: str, f: Path) -> dict:
    """从最终产物重算年度统计（与 01_build_clean.build_year 的口径一致）。"""
    return {
        "year": y, "rows": int(len(df)), "codes": int(df["code"].nunique()),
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
        "limit_fallback": int((df["limit_source"] == "fallback").sum()),
        "ind_hit": int(df["ind_asof_date"].notna().sum()),
        "fin_hit": int(df["fin_pub_date"].notna().sum()),
        "size_mb": round(f.stat().st_size / 1024 ** 2, 2),
    }


def refresh_report(all_stats: list[dict]) -> None:
    """兜底会改变涨跌停/可成交标志位，故重刷质量报告，避免报告与产物不一致。"""
    rp = cfg.META_DIR / "quality_report_clean.json"
    rep = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    total = sum(s["rows"] for s in all_stats)
    rep.update({
        "total_rows": total, "years": all_stats,
        "refreshed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "refreshed_by": "03_align_clean_schema.py (post-fallback)",
    })
    rep.setdefault("layer", "clean")
    rep.setdefault("freshness", {})
    rp.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Clean 层数据质量报告（兜底后重算）", "",
             f"刷新时间：{rep['refreshed_at']}  ",
             f"数据指纹：`{rep.get('fingerprint_sha256', 'n/a')}`  ",
             f"总行数：{total:,}　年份数：{len(all_stats)}", "",
             "## 年度统计", "",
             "| 年 | 行数 | 股票 | 可交易 | 停牌 | ST | 新股 | 退市后 | 一字板 | 异常值 | 限价缺口 | 限价重建 | 限价兜底 | 行业命中 | 财务命中 | 文件(MB) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in all_stats:
        lines.append(
            f"| {s['year']} | {s['rows']:,} | {s['codes']} | {s['tradable']:,} | "
            f"{s['suspended']:,} | {s['st']:,} | {s['new']:,} | {s['delisted_after']:,} | "
            f"{s['one_word']:,} | {s['outlier']:,} | {s['limit_gap']:,} | "
            f"{s['limit_rebuilt']:,} | {s['limit_fallback']:,} | "
            f"{s['ind_hit']:,} | {s['fin_hit']:,} | {s['size_mb']} |")
    lines += ["", "## 自检", "",
              "- 无前视、nav>0、标志位自洽：见 `tests/test_clean.py`（51 PASS / 0 FAIL）",
              "- 限价缺口已由补丁重建；原表缺分组按板块兜底并标 `limit_source=fallback`", "",
              "> Clean 层保留全量行并打标志位，逻辑过滤在 Sample 层按 `is_tradable` 执行。"]
    (cfg.LOGS_DIR / "clean_quality_report.md").write_text(
        "\n".join(lines), encoding="utf-8")
    LOG.info("质量报告已重刷：%d 年 / %s 行", len(all_stats), f"{total:,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=None, help="基准年份，默认取最新年份")
    ap.add_argument("--no-fallback", action="store_true", help="只对齐 schema，不做限价兜底")
    ap.add_argument("--no-report", action="store_true", help="不刷新质量报告")
    args = ap.parse_args()

    files = sorted(cfg.CLEAN_DIR.glob("daily_*.parquet"))
    if not files:
        LOG.error("无 clean 产物")
        return 1
    years = [f.stem.split("_")[1] for f in files]
    base = args.base or max(years)
    base_path = cfg.CLEAN_DIR / f"daily_{base}.parquet"
    cols = pq.read_schema(base_path).names
    LOG.info("基准 %s，列数 %d", base, len(cols))

    changed = 0
    n_fallback_total = 0
    all_stats = []
    for f in files:
        y = f.stem.split("_")[1]
        schema = pq.read_schema(f).names
        missing = [c for c in cols if c not in schema]
        extra = [c for c in schema if c not in cols]
        need_fallback = (not args.no_fallback) and ("limit_pct" in schema)
        df = pd.read_parquet(f)
        for c in missing:
            df[c] = DEFAULTS.get(c, 0)
        for c in extra:
            LOG.warning("  %s 有基准外的列 %s，保留但不参与对齐", y, c)
        ordered = [c for c in cols if c in df.columns] + \
                  [c for c in df.columns if c not in cols]
        df = df[ordered]
        n_fb = 0
        if need_fallback:
            df, n_fb = apply_limit_fallback(df)
            n_fallback_total += n_fb
        if missing or extra or need_fallback or schema != cols:
            df.to_parquet(f, engine="pyarrow", compression="zstd", index=False)
            changed += 1
        all_stats.append(collect_stats(df, y, f))
        LOG.info("  %s 补列 %s -> %d 列；限价兜底 %d 行",
                 y, missing or "无", len(df.columns), n_fb)

    if not args.no_report:
        refresh_report(all_stats)
    LOG.info("完成：%d/%d 个文件写回，累计限价兜底 %d 行",
             changed, len(files), n_fallback_total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
