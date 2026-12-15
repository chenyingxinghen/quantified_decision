"""§29 Train 内前推折：逐段点时输入、成熟路径与日频评价，不训练或写产物。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.eval import tilt
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from scripts.experiments.return_path_joint_data import (
    BARS, MARKET, RawWindow, aligned_paths, build_inputs, dev_file,
)
from scripts.experiments.return_path_joint_full import train_axis, train_read
from scripts.experiments.return_path_joint_protocol import HISTORY, KEY, MAX_BARS, MAX_DAILY, Window
from scripts.experiments.return_path_labels import HORIZON

FOLD_YEARS = (2021, 2022)
SEGMENT_DAYS = (("fit", 140), ("select", 44), ("test", 48))
MIN_R7_PAIRS = 50
WIDTHS = (5, 50)


@dataclass(frozen=True)
class SegmentRange:
    """日期均含端点；warm 含首个暖机日，start 含首个信号日，end 同时是报价上限。"""

    warm: str
    start: str
    end: str
    days: int  # 只计信号日，不含前 59 个市场日。


def _year_end(year: int) -> str:
    if not isinstance(year, (int, np.integer)) or year not in FOLD_YEARS:
        raise ValueError("§29 只允许 Train 内的 2021、2022 折")
    return f"{year}-12-31"


def fold_ranges(axis, year: int) -> dict[str, SegmentRange]:
    """从 ISO 市场日历中取年末前连续的 fit/select/test 信号日，分别附暖机起点。

    各段信号日不重叠；后段只可把前段日期用作已知历史，不借用后段报价。
    """
    end = _year_end(year)
    cal = pd.Index(axis)
    if (cal.inferred_type != "string" or cal.hasnans or not cal.is_unique
            or not cal.is_monotonic_increasing or not cal.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}").all()):
        raise ValueError("市场日历须为无缺失、严格递增的 ISO 交易日")
    stop = int(cal.searchsorted(end, side="right"))
    warm_days = HISTORY - 1
    start = stop - sum(days for _, days in SEGMENT_DAYS)
    if start < warm_days or cal[stop - 1][:4] != end[:4]:
        raise ValueError(f"{year} 折缺少年末交易日或完整信号/暖机日历")

    ranges = {}
    for name, days in SEGMENT_DAYS:
        ranges[name] = SegmentRange(cal[start - warm_days], cal[start], cal[start + days - 1], days)
        start += days
    return ranges


def _load_segment(axis: pd.Index, name: str, span: SegmentRange, cols: list[str]) -> tuple[RawWindow, np.ndarray]:
    cal = axis[axis.slice_indexer(span.warm, span.end)]
    dates = cal[HISTORY - 1:]
    bars = train_read(cfg.CLEAN_DIR, "daily", BARS, span.warm, span.end)
    if len(bars) > MAX_BARS:
        raise ValueError(f"{name} 暖机与信号行情合计超过 {MAX_BARS} 行")
    counts = bars["date"].value_counts(dropna=False)
    if set(counts.index) != set(cal) or counts.max() > MAX_DAILY:
        raise ValueError(f"{name} 行情日历不完整或单日超过 {MAX_DAILY} 行")

    snapshots = train_read(cfg.FEATURES_DIR, "features", [*KEY, *cols], span.start, span.end)
    if set(snapshots["date"].unique()) != set(dates):
        raise ValueError(f"{name} 特征未与信号日历对齐")
    market = pd.read_parquet(dev_file(cfg.MARKET_FEATURE_PANEL), columns=["date", *MARKET],
                             filters=[("date", ">=", span.warm), ("date", "<=", span.end)])
    if len(market) != len(cal) or set(market["date"]) != set(cal):
        raise ValueError(f"{name} 市场面板未与暖机及信号日历对齐")

    raw = build_inputs(bars, snapshots, market, cal, span.start, cols)
    eligible = (bars["date"].ge(span.start) & bars["is_tradable"].eq(1)).sum()
    # 内连接不能悄悄丢掉 T 日合格证券；特征值可缺失，但键必须齐全。
    if len(raw.keys) != eligible or len(raw.parts) != span.days or not raw.dates.equals(dates):
        raise ValueError(f"{name} 候选缺少特征键或信号日期错位")
    window = Window(name, span.start, span.end, span.days, len(raw.keys), span.warm, len(bars))
    # aligned_paths 保序连接，并逐期限验证 T+1+h 不越过 end。
    return raw, aligned_paths(raw, bars, window)


def load_fold(year: int, cols: list[str]) -> dict[str, tuple[RawWindow, np.ndarray]]:
    """读取固定 Train 折，返回与各段完整候选行对齐的 float64 [N, 7] 累计收益。"""
    _year_end(year)  # 非法折不触发数据读取。
    axis = train_axis()
    return {name: _load_segment(axis, name, span, cols) for name, span in fold_ranges(axis, year).items()}


def _arrays(raw: RawWindow, truth, scores) -> tuple[np.ndarray, np.ndarray]:
    y, s = np.asarray(truth, dtype=np.float64), np.asarray(scores, dtype=np.float64)
    n = len(raw.keys)
    if y.shape != (n, HORIZON) or s.shape != (n,):
        raise ValueError(f"truth 和 scores 必须与候选逐行对齐，形状为 [{n}, {HORIZON}] 和 [{n}]")
    return y, s


def _r7_series(raw: RawWindow, r7: np.ndarray, scores: np.ndarray) -> pd.Series:
    ic = np.full(len(raw.dates), np.nan)
    for i, part in enumerate(raw.parts):
        x, y = scores[part], r7[part]
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.sum() < MIN_R7_PAIRS:
            continue
        x, y = x[valid], y[valid]
        if x.min() == x.max() or y.min() == y.max():
            continue
        a, b = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
        ic[i] = np.corrcoef(a, b)[0, 1]
    return pd.Series(ic, index=raw.dates, name="ic_r7")


def daily_r7(raw: RawWindow, truth: np.ndarray, scores: np.ndarray) -> pd.Series:
    """同日 R7 Spearman（平均并列秩，至少 50 个有限配对），保留缺失日期。"""
    y, s = _arrays(raw, truth, scores)
    return _r7_series(raw, y[:, -1], s)


def evaluate_scores(raw: RawWindow, truth: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """在原信号日轴上返回 R7 IC、R1 加权 IC 及 Top5/50 扣费收益（小数）。"""
    y, s = _arrays(raw, truth, scores)
    out = _r7_series(raw, y[:, -1], s).to_frame()
    score_table = raw.keys.assign(score=s)
    returns = raw.keys.assign(r1=y[:, 0])  # 等权基线只看同候选的可观测 R1。
    n_ref = int(np.median([part.stop - part.start for part in raw.parts]))
    for n in WIDTHS:
        alpha = alpha_for_width(min(n, n_ref), n_ref)
        wic = daily_weighted_ic(raw.keys["date"], s, y[:, 0], alpha)
        out[f"wic{n}"] = wic.set_index("date")["ic"] if not wic.empty else np.nan
        try:
            series = tilt.tilt_series(score_table, returns, kind="breadth", top_n=n,
                                      ladder=tilt.LADDER, buy_cost=tilt.BUY_COST, sell_cost=tilt.SELL_COST)
        except ValueError as exc:
            if str(exc) != "没有可评估的交易日：权重与收益无可观测交集":
                raise
            out[f"net_active{n}"] = out[f"net{n}"] = np.nan
            continue
        out[f"net_active{n}"] = pd.Series(series["active"] - series["cost"], index=series["dates"])
        out[f"net{n}"] = pd.Series(series["gross"] - series["cost"], index=series["dates"])
    return out
