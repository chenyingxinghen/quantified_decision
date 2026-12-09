"""四模型面板的读取契约（阶段 A 产物）。

设计取舍：**不重复存储**。49 列 POOL 已在 `data/features/features_{year}.parquet`
（`_cs` 截面分位列），stage 的复用列同理；本模块只在读取时按 (date, code) join。
新增的派生量落 `data/samples/`：
- `rank_index_{year}.parquet`：标签 / flag / fwd5 / fwd10（rank head）
- `stage_panel_{year}.parquet`：stage 新增时序特征（stage head）
市场级与行业级面板样本小，直接整表落 `data/features/`。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.features.anomalies import STAGE_FACTORS, STOCK_FACTORS

WHITELIST = cfg.META_DIR / "feature_whitelist.csv"

# stage head 复用 features 面板的列（01 §4.3 stage 行里已存在的部分）
STAGE_REUSED_COLS = [
    "slope20", "r2_20", "dist_high20", "dist_high60", "up_ratio_20",
    "ts_pos_250", "ts_pos_120", "trend_age", "age_since_local_low",
]

RANK_LABEL_COLS = [
    "energy_label", "eval_energy", "event_observed", "is_censored",
    "can_enter", "stage_label", "fwd5", "fwd10",
]

STAGE_LABEL_COLS = ["stage_label", "energy_label", "event_observed", "is_censored", "can_enter"]

# 2026-12-06 补充因子（日志 41）：个股层价格/流动性/隔夜-日内/基本面，见 core.features.anomalies
RANK_EXTRA_COLS = [f"{c}_cs" for c in STOCK_FACTORS]
STAGE_NEW_COLS = list(STAGE_FACTORS)


def rank_pool_columns() -> list[str]:
    """49 列 POOL（`feature_whitelist.csv` 中 status==POOL）的 `_cs` 列名。"""
    w = pd.read_csv(WHITELIST)
    pool = w.loc[w["status"] == "POOL", "column"].tolist()
    return [f"{c}_cs" for c in pool]


def _years(years) -> list[int]:
    return [int(y) for y in years]


def _read_features(year: int, cols: list[str]) -> pd.DataFrame:
    p = cfg.FEATURES_DIR / f"features_{year}.parquet"
    d = pd.read_parquet(p, columns=["date", "code"] + cols)
    d["date"] = d["date"].astype(str)
    for c in cols:
        d[c] = d[c].astype(np.float32)
    return d


def _read_factor_panel(year: int, cols: list[str]) -> pd.DataFrame:
    p = cfg.FEATURES_DIR / f"factors_{year}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"缺少 {p}；先跑 scripts/panels/build_factor_panel.py")
    d = pd.read_parquet(p, columns=["date", "code"] + cols)
    d["date"] = d["date"].astype(str)
    for c in cols:
        d[c] = d[c].astype(np.float32)
    return d


def _read_samples(name: str, year: int) -> pd.DataFrame:
    p = cfg.SAMPLES_DIR / f"{name}_{year}.parquet"
    if not p.exists():
        raise FileNotFoundError(
            f"缺少 {p}；先跑阶段 A 的 scripts/panels/build_{name}.py")
    d = pd.read_parquet(p)
    d["date"] = d["date"].astype(str)
    return d


def rank_events(df: pd.DataFrame) -> pd.DataFrame:
    return df[(df["event_observed"] == 1) & (df["is_censored"] == 0) & np.isfinite(df["energy_label"])]


def load_rank_panel(years, feature_cols: list[str] | None = None,
                    only_events: bool = False,
                    extra_cols: list[str] | None = None) -> pd.DataFrame:
    """rank head 面板：date/code + 49 POOL `_cs`（+ 可选补充因子 `_cs`）+ 标签与 flag。

    only_events=True 时先过滤事件样本再 join，避免把全量 1200 万行乘上特征列。
    extra_cols=None 表示不加补充因子；传 RANK_EXTRA_COLS 即启用日志 41 的新因子。
    """
    cols = feature_cols if feature_cols is not None else rank_pool_columns()
    frames = []
    for y in _years(years):
        s = _read_samples("rank_index", y)
        if only_events:
            s = rank_events(s)
        f = _read_features(y, cols)
        m = f.merge(s, on=["date", "code"], how="inner")
        if extra_cols:
            m = m.merge(_read_factor_panel(y, extra_cols), on=["date", "code"], how="inner")
        frames.append(m)
    return pd.concat(frames, ignore_index=True).reset_index(drop=True)


def load_stage_panel(years, feature_cols: list[str] | None = None,
                     extra_cols: list[str] | None = None) -> pd.DataFrame:
    """stage head 面板：新增时序特征 + 复用列 + stage/energy 标签。"""
    cols = feature_cols if feature_cols is not None else STAGE_REUSED_COLS
    frames = []
    for y in _years(years):
        f = _read_features(y, cols)
        s = _read_samples("stage_panel", y)
        m = f.merge(s, on=["date", "code"], how="inner")
        if extra_cols:
            m = m.merge(_read_factor_panel(y, extra_cols), on=["date", "code"], how="inner")
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


EVENT_COLS = ["event_return", "event_return_resid", "hold_days", "path_eff", "exit_reason"]


def load_event_fields(years) -> pd.DataFrame:
    """从 labels_{year} 取事件收益口径字段（持有收益尺用）。"""
    frames = []
    for y in _years(years):
        p = cfg.LABELS_DIR / f"labels_{y}.parquet"
        d = pd.read_parquet(p, columns=["date", "code"] + EVENT_COLS)
        d["date"] = d["date"].astype(str)
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    ok = ((out["hold_days"].fillna(0) > 0) & np.isfinite(out["event_return_resid"])
          & np.isfinite(out["path_eff"]))
    out["energy_raw"] = np.where(ok, (out["event_return_resid"] / out["hold_days"]) * out["path_eff"], np.nan)
    return out


def feature_panel_output(canonical: Path, override: str | None, *, experiment: bool) -> Path:
    """Only a full, default build may replace the canonical feature panel."""
    if experiment and not override:
        raise ValueError("抽样或非默认口径必须显式指定实验 --out")
    out = Path(override).resolve() if override else canonical
    if canonical.resolve() != canonical:
        raise ValueError(f"现役面板路径不能经过重解析点：{canonical}")
    if out == canonical:
        if experiment:
            raise ValueError("实验输出不得覆盖现役面板")
    elif (any(out.is_relative_to(root) for root in (cfg.DATA_DIR, cfg.ACTIVE_DATA_DIR))
          and not out.is_relative_to(cfg.DATA_DIR / "experiments")):
        raise ValueError("项目数据目录内的另存面板必须放在 experiments/ 下")
    if out.suffix.lower() != ".parquet" or (out.exists() and (not out.is_file() or out.stat().st_nlink != 1)):
        raise ValueError(f"面板输出必须是独立的 .parquet 文件：{out}")
    return out


def load_market_panel(end: str) -> pd.DataFrame:
    d = pd.read_parquet(cfg.MARKET_FEATURE_PANEL, filters=[("date", "<=", end)])
    d["date"] = d["date"].astype(str)
    return d.sort_values("date").reset_index(drop=True)


def load_industry_panel(end: str) -> pd.DataFrame:
    d = pd.read_parquet(cfg.INDUSTRY_FEATURE_PANEL, filters=[("date", "<=", end)])
    d["date"] = d["date"].astype(str)
    return d.sort_values(["industry", "date"]).reset_index(drop=True)


def load_market_labels(years) -> pd.DataFrame:
    """market head 标签源：事件级 (date, energy_label)，由 labels 面板直接取。"""
    frames = []
    for y in _years(years):
        p = cfg.LABELS_DIR / f"labels_{y}.parquet"
        d = pd.read_parquet(p, columns=["date", "code", "energy_label", "is_censored"])
        d["date"] = d["date"].astype(str)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)
