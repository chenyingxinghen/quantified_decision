"""数据层：只读连接、parquet IO、指纹、交易日历、as-of join、16 类行业映射、四模型面板读取。"""
from .io import (get_logger, ro_connect, db_fingerprint, save_fingerprint,
                 compare_fingerprint, write_manifest, read_parquet_year,
                 write_parquet_year, table_fingerprint)
from .calendar import trading_calendar, purge_cutoff, calendar_range
from .industry import (load_industry_map, map_industry, asof_industry_map,
                       asof_industry_series)
from .panels import (rank_pool_columns, load_rank_panel, load_stage_panel,
                     load_market_panel, load_industry_panel, load_market_labels,
                     STAGE_REUSED_COLS, RANK_LABEL_COLS, STAGE_LABEL_COLS)

__all__ = [
    "get_logger", "ro_connect", "db_fingerprint", "save_fingerprint",
    "compare_fingerprint", "write_manifest", "read_parquet_year",
    "write_parquet_year", "table_fingerprint",
    "trading_calendar", "purge_cutoff", "calendar_range",
    "load_industry_map", "map_industry", "asof_industry_map", "asof_industry_series",
    "rank_pool_columns", "load_rank_panel", "load_stage_panel",
    "load_market_panel", "load_industry_panel", "load_market_labels",
    "STAGE_REUSED_COLS", "RANK_LABEL_COLS", "STAGE_LABEL_COLS",
]
