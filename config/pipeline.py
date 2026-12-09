"""量化研究项目统一配置。

所有路径为绝对路径；原始数据库只读，派生数据一律落 data/。
基础参数来源：docs/archive/2026-12-05/项目设计/01_架构与数据管线设计.md §7 决策参数总表。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASE_DIR = ROOT / "database"
# 唯一现役根；QUANTIFIED_DATA_DIR 只用于指向独立目录进行隔离复现。
ACTIVE_DATA_DIR = ROOT / "data"
_DATA_DIR_OVERRIDE = os.environ.get("QUANTIFIED_DATA_DIR")
DATA_DIR = Path(_DATA_DIR_OVERRIDE).resolve() if _DATA_DIR_OVERRIDE else ACTIVE_DATA_DIR
if DATA_DIR != ACTIVE_DATA_DIR and DATA_DIR.is_relative_to(ACTIVE_DATA_DIR):
    raise ValueError("QUANTIFIED_DATA_DIR 不得指向现役 data/ 的子目录")
META_DIR = DATA_DIR / "_meta"
CLEAN_DIR = DATA_DIR / "clean"
FEATURES_DIR = DATA_DIR / "features"
MARKET_FEATURE_PANEL = FEATURES_DIR / "market_panel_dev.parquet"
INDUSTRY_FEATURE_PANEL = FEATURES_DIR / "industry_panel_dev.parquet"
LABELS_DIR = DATA_DIR / "labels"
SAMPLES_DIR = DATA_DIR / "samples"
BLOCKS_DIR = DATA_DIR / "blocks"
# 因果评价尺落在 DATA_DIR 顶层（58 的 --out 默认值），不在 labels/ 下。
# 独立常量，避免各脚本各自拼路径（60_train_rank_causal 曾硬编码绝对路径）。
LABELS_CAUSAL_DIR = DATA_DIR / "labels_causal"
LOGS_DIR = DATA_DIR / "logs"

DB_PATHS = {
    "daily": DATABASE_DIR / "stock_daily.db",
    "finance": DATABASE_DIR / "stock_finance.db",
    "meta": DATABASE_DIR / "stock_meta.db",
}

# 2026-12-03 用户裁定「环境复用」：仅复用该解释器及第三方库，
# 不导入原项目任何代码、不读取其因子缓存/模型/实验结论。
# workbuddy Python 3.13.12 无 torch，不能用它跑 Stage 1。
TORCH_PYTHON = Path("G:/ai_proj/quantified_decision/.venv/Scripts/python.exe")
STANDARD_PYTHON = Path("C:/Users/29454/.workbuddy/binaries/python/versions/3.13.12/python.exe")

# ---- 定案参数（01 §7）----
NEW_LISTING_DAYS = 60          # B7：上市首 N 个交易日剔除
OUTLIER_PCT = 21.0             # B8：|pctChg| 超过该值标记 is_outlier
CENSOR_DAYS = 7                # D3：标签右删失上限（交易日）
TOP_K = 5                      # D2
BUY_COST = 0.0008              # D4
SELL_COST = 0.0013             # D4

SPLIT = {                      # D1
    "train_end": "2022-12-31",
    "val_end": "2024-12-31",
    "oos_end": "2026-12-31",
}

# 涨跌停容差：pctChg 与 limit_pct 的比较容差（百分点）
LIMIT_TOL = 0.35

# 行业粒度：coarse = 证监会二级代码聚合 61 类（默认，日志 39/40）；
# broad = 旧的 16 大类，保留用于对照与历史复现
INDUSTRY_SCHEME = "coarse"
INDUSTRY_CATEGORIES = {"broad": 16, "coarse": 61}   # 映射产物必须产出这些类数，阶段 B #3 断言

# 上市板块（按代码前缀，02 §2.1 实测口径）
BOARD_PREFIX = {
    "gem": ("300", "301"),
    "star": ("688", "689"),
}


def to_board(code: str) -> str:
    for board, prefixes in BOARD_PREFIX.items():
        if code.startswith(prefixes):
            return board
    return "main"


# 财务四表及需要保留的字段（as-of pub_date）
FINANCE_TABLES = {
    "profit_ability": ["roeAvg", "npMargin", "gpMargin", "netProfit", "epsTTM",
                       "MBRevenue", "totalShare", "liqaShare"],
    "growth_ability": ["YOYEquity", "YOYAsset", "YOYNI", "YOYEPSBasic", "YOYPNI"],
    "balance_ability": ["currentRatio", "quickRatio", "cashRatio", "YOYLiability",
                        "liabilityToAsset", "assetToEquity"],
    "dupont": ["dupontROE", "dupontAssetStoEquity", "dupontAssetTurn",
               "dupontPnitoni", "dupontNitogr", "dupontTaxBurden",
               "dupontIntburden", "dupontEbittogr"],
}

# 日线原始列
DAILY_COLS = [
    "code", "date", "open", "high", "low", "close", "preclose",
    "volume", "amount", "adjustflag", "turnover_rate", "tradestatus",
    "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM", "is_st",
]

# 定案：宏观日频停更列剔除，不进训练特征（B6）
MACRO_EXCLUDE = True
