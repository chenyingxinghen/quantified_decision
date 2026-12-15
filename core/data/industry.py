"""行业映射与 as-of。

两套粒度（`data/industry_map.csv` 同表两列，as-of 规则完全相同）：
- `broad`：434 个证监会行业 → 16 个大类（`broad_category`），行业逻辑更接近"板块"，
  但 16 类截面的统计功效不足（日均 IC 标准误 ≈0.018，日志 39）。
- `coarse`：按证监会二级代码前缀（`C39` 这类）聚合 → 61 类（`coarse_category`），
  成分股 <10 只的小类并入「其他」后剔除。冻结于 2026-10 快照，`其他` 仅覆盖 96 只股票。

默认用 `coarse`（`config.pipeline.INDUSTRY_SCHEME`）。硬约束：行业与映射都按 as-of 取，
禁止用全表最新快照。
"""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pandas as pd

from config import pipeline as cfg
from core.data.io import ro_connect

MAP_PATH = cfg.DATA_DIR / "industry_map.csv"
UNCLASSIFIED = "未分类"
OTHER = "其他"
SCHEMES = {"broad": "broad_category", "coarse": "coarse_category"}


def load_industry_map(path: Path = MAP_PATH, scheme: str | None = None) -> dict[str, str]:
    column = SCHEMES[scheme or cfg.INDUSTRY_SCHEME]
    with open(path, encoding="utf-8-sig", newline="") as f:
        out = {r["raw_industry"]: r[column] for r in csv.DictReader(f)}
    # 2009–2012 证监会旧版行业名原 coarse 列为「其他」，补上的语义映射只作用于
    # 这一批旧名，不改现行申万口径；industry_map.csv 文件本身保持不变（旧档案绑定）。
    if column == "coarse_category":
        from core.data.legacy_industry_map import map_legacy
        for name, value in list(out.items()):
            if value == OTHER:
                legacy = map_legacy(name)
                if legacy is not None:
                    out[name] = legacy
    return out


def map_industry(raw: str | None, mapping: dict[str, str] | None = None,
                 scheme: str | None = None) -> str:
    mapping = mapping if mapping is not None else load_industry_map(scheme=scheme)
    return mapping.get(raw or "", UNCLASSIFIED)


def asof_industry_map(trade_date: str, conn: sqlite3.Connection | None = None,
                      mapping: dict[str, str] | None = None,
                      scheme: str | None = None) -> dict[str, str]:
    """返回 {code: 大类}，每只股票取 update_date <= trade_date 的最新一条。"""
    own = conn is None
    con = conn if conn is not None else ro_connect("meta")
    try:
        rows = con.execute(
            """
            SELECT code, industry FROM (
                SELECT code, industry,
                       ROW_NUMBER() OVER (PARTITION BY code ORDER BY update_date DESC) AS rn
                FROM stock_industry
                WHERE update_date <= ?
            ) WHERE rn = 1
            """, (trade_date,),
        ).fetchall()
    finally:
        if own:
            con.close()
    mp = mapping if mapping is not None else load_industry_map(scheme=scheme)
    return {code: map_industry(ind, mp) for code, ind in rows}


def asof_industry_series(codes: list[str], dates: list[str],
                         conn: sqlite3.Connection | None = None,
                         mapping: dict[str, str] | None = None,
                         scheme: str | None = None) -> pd.DataFrame:
    """批量 as-of：返回 index=(date, code)、列=industry 的大类归属表。

    用 merge_asof 向量化，避免逐日逐股调用 asof_industry_map。
    """
    own = conn is None
    con = conn if conn is not None else ro_connect("meta")
    try:
        raw = pd.read_sql_query(
            "SELECT code, update_date, industry FROM stock_industry ORDER BY update_date",
            con,
        )
    finally:
        if own:
            con.close()
    raw["update_date"] = pd.to_datetime(raw["update_date"])
    raw = raw.sort_values("update_date")
    left = pd.DataFrame(
        [(d, c) for d in dates for c in codes], columns=["date", "code"]
    )
    left["date"] = pd.to_datetime(left["date"])
    left = left.sort_values("date")
    out = pd.merge_asof(
        left, raw, left_on="date", right_on="update_date", by="code", direction="backward"
    )
    mp = mapping if mapping is not None else load_industry_map(scheme=scheme)
    out["industry"] = out["industry"].map(lambda x: map_industry(x, mp))
    return out.set_index([out["date"].dt.strftime("%Y-%m-%d"), "code"])[["industry"]]
