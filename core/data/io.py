"""数据 IO：只读连接、指纹、manifest、parquet 读写。

硬约束：database/ 三个库是 NTFS 硬链接，一律 file:...?mode=ro 打开，
任何写操作落 data/ 或 logs/。从 scripts/common.py 提取，行为保持一致。
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import pipeline as cfg  # noqa: E402

LAYERS = {
    "clean": cfg.CLEAN_DIR,
    "features": cfg.FEATURES_DIR,
    "labels": cfg.LABELS_DIR,
    "samples": cfg.SAMPLES_DIR,
    "blocks": cfg.BLOCKS_DIR,
}


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        cfg.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(cfg.LOGS_DIR / log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def ro_connect(db_key: str, timeout: float = 30.0) -> sqlite3.Connection:
    """只读连接。db_key ∈ {daily, finance, meta}。

    没有 WAL/SHM 旁文件时用 immutable=1，避免只读查询在共享目录新建旁文件；
    旁文件存在时仍用普通 mode=ro，保持对活跃写入者的正常只读语义。
    """
    path = cfg.DB_PATHS[db_key]
    sidecars = (Path(f"{path}-wal").exists() or Path(f"{path}-shm").exists())
    mode = "mode=ro" if sidecars else "mode=ro&immutable=1"
    con = sqlite3.connect(f"file:{path.as_posix()}?{mode}", uri=True, timeout=timeout)
    con.execute("PRAGMA query_only = ON")
    return con


def table_fingerprint(con: sqlite3.Connection, table: str, date_col: str | None) -> dict[str, Any]:
    """单表指纹：行数、最大日期。大表用索引列，避免全表扫描代价过高。"""
    n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    out: dict[str, Any] = {"row_count": n}
    if date_col:
        out["max_date"] = con.execute(f"SELECT MAX({date_col}) FROM {table}").fetchone()[0]
    return out


_FINGERPRINT_SPEC = {
    "daily": {
        "daily_data": "date", "adjust_factor": "date",
        "index_daily": "date", "price_limit_history": "date",
    },
    "finance": {
        "profit_ability": "pub_date", "growth_ability": "pub_date",
        "balance_ability": "pub_date", "dupont": "pub_date",
        "performance_forecast": "pub_date",
    },
    "meta": {
        "stock_basic": "update_time", "stock_industry": "update_date",
        "market_sentiment": "date", "market_macro_daily": "date",
        "macro_money_supply": "statMonth",
    },
}


def db_fingerprint() -> dict[str, Any]:
    """三库指纹（B5 护栏）：max(date), row_count, file mtime/size。"""
    result: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "databases": {},
    }
    for key, tables in _FINGERPRINT_SPEC.items():
        p = cfg.DB_PATHS[key]
        st = p.stat()
        info: dict[str, Any] = {
            "path": p.as_posix(),
            "size_bytes": st.st_size,
            "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            "tables": {},
        }
        con = ro_connect(key)
        try:
            for t, dc in tables.items():
                try:
                    info["tables"][t] = table_fingerprint(con, t, dc)
                except sqlite3.Error as e:
                    info["tables"][t] = {"error": str(e)}
        finally:
            con.close()
        result["databases"][key] = info
    blob = json.dumps(result["databases"], sort_keys=True, ensure_ascii=False)
    result["fingerprint_sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    return result


def save_fingerprint(run_id: str, fp: dict[str, Any]) -> Path:
    cfg.META_DIR.mkdir(parents=True, exist_ok=True)
    out = cfg.META_DIR / f"fingerprint_{run_id}.json"
    text = json.dumps(fp, ensure_ascii=False, indent=2)
    out.write_text(text, encoding="utf-8")
    (cfg.META_DIR / "fingerprint_latest.json").write_text(text, encoding="utf-8")
    return out


def compare_fingerprint(fp: dict[str, Any]) -> tuple[bool, str]:
    """与上次运行比对；指纹变化则该次实验标记不可比。"""
    latest = cfg.META_DIR / "fingerprint_latest.json"
    if not latest.exists():
        return False, "首次运行，无历史指纹"
    prev = json.loads(latest.read_text(encoding="utf-8"))
    a, b = prev.get("fingerprint_sha256"), fp.get("fingerprint_sha256")
    if a == b:
        return True, f"指纹一致 ({a})"
    return False, f"指纹变化: {a} -> {b}；本次结果与上次不可比，建议重跑"


def write_manifest(layer: str, payload: dict[str, Any]) -> Path:
    """每层输出 manifest：数据截止日、指纹、版本、行数。"""
    cfg.META_DIR.mkdir(parents=True, exist_ok=True)
    out = cfg.META_DIR / f"manifest_{layer}.json"
    payload = dict(payload)
    payload["written_at"] = datetime.now().isoformat(timespec="seconds")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def read_parquet_year(year: int | str, layer: str = "clean",
                      prefix: str | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    base = LAYERS[layer]
    name = f"{prefix or ('labels' if layer.startswith('labels') else 'daily')}_{year}.parquet"
    return pd.read_parquet(base / name, columns=columns)


def write_parquet_year(df: pd.DataFrame, year: int | str, layer: str = "clean",
                       prefix: str = "daily") -> Path:
    base = LAYERS[layer]
    base.mkdir(parents=True, exist_ok=True)
    out = base / f"{prefix}_{year}.parquet"
    df.to_parquet(out, engine="pyarrow", compression="zstd", index=False)
    return out
