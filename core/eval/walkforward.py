"""Walk-forward 切分：时序前推 + purge。

market/industry 用扩展窗口（日级样本少），rank/stage 用滚动窗口（股×日样本多）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.data.calendar import trading_calendar, purge_cutoff


@dataclass(frozen=True)
class SplitSpec:
    train_start: str
    purge_days: int = 60
    expanding: bool = True
    train_window_days: int | None = None  # 滚动窗口长度（expanding=False 时必填）


class WalkForward:
    """按测试年份逐年生成 (train_idx, test_idx, cutoff)。

    purge：训练截止 = 测试起始前 purge_days 个交易日（OBS_MAX=60）。
    """

    def __init__(self, dates: pd.Series, spec: SplitSpec, test_years: list[int]):
        self.dates = pd.to_datetime(dates).dt.strftime("%Y-%m-%d").to_numpy()
        self.spec = spec
        self.test_years = test_years

    def splits(self):
        cal = trading_calendar()
        for year in self.test_years:
            test_start = f"{year}-01-01"
            test_end = f"{year}-12-31"
            cutoff = purge_cutoff(f"{year - 1}-12-31", self.spec.purge_days)
            train_start = self.spec.train_start
            if not self.spec.expanding:
                if self.spec.train_window_days is None:
                    raise ValueError("rolling 模式须给 train_window_days")
                i = int(np.searchsorted(cal, cutoff, side="right") - 1)
                train_start = max(train_start, str(cal[max(0, i - self.spec.train_window_days + 1)]))
            train_idx = np.flatnonzero(
                (self.dates >= train_start) & (self.dates <= cutoff))
            test_idx = np.flatnonzero(
                (self.dates >= test_start) & (self.dates <= test_end))
            if len(train_idx) and len(test_idx):
                yield year, train_idx, test_idx, cutoff
