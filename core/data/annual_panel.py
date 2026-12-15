from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import pipeline as cfg
from config.research import DIAGNOSTIC_TRAIN_START, HISTORY, KEY, NORM_ROWS
from core.data.research import BARS, MARKET, RawWindow, build_inputs, dev_file
from core.labels.return_path import build_return_paths
from core.models.norm import NormStats


@dataclass(frozen=True)
class AnnualDates:
    warm: str
    first: str
    last_signal: str
    last_quote: str
    axis: pd.Index


def annual_dates(calendar: pd.Index, year: int) -> AnnualDates:
    if not DIAGNOSTIC_TRAIN_START <= year <= int(cfg.SPLIT['val_end'][:4]):
        raise ValueError('年度面板只能读取登记的开发期年份')
    lo = calendar.searchsorted(f'{year}-01-01', side='left')
    hi = calendar.searchsorted(f'{year}-12-31', side='right')
    if lo < HISTORY - 1 or hi - lo < 3:
        raise ValueError(f'{year} 缺少暖机日期或成熟报价日期')
    warm = lo - HISTORY + 1
    return AnnualDates(calendar[warm], calendar[lo], calendar[hi - 3], calendar[hi - 1], calendar[warm:hi])


@dataclass
class AnnualPanel:
    raw: RawWindow
    r1: np.ndarray
    quote_end: str

    def days_through(self, cutoff: str) -> int:
        return int(self.raw.dates.searchsorted(cutoff, side='right'))

    def rows_through(self, days: int) -> int:
        return int(self.raw.parts[days - 1].stop) if days else 0

    def universe(self) -> pd.DataFrame:
        return self.raw.keys.assign(r1=self.r1)


def load_annual_panel(calendar: pd.Index, year: int, columns: list[str]) -> AnnualPanel:
    w = annual_dates(calendar, year)
    bars = pd.concat([
        pd.read_parquet(dev_file(cfg.CLEAN_DIR / f'daily_{y}.parquet'), columns=list(BARS),
                        filters=[('date', '>=', w.warm), ('date', '<=', w.last_quote)])
        for y in range(int(w.warm[:4]), year + 1)
    ], ignore_index=True)
    snaps = pd.read_parquet(dev_file(cfg.FEATURES_DIR / f'features_{year}.parquet'), columns=[*KEY, *columns],
                            filters=[('date', '>=', w.first), ('date', '<=', w.last_signal)])
    market = pd.read_parquet(dev_file(cfg.MARKET_FEATURE_PANEL), columns=['date', *MARKET],
                             filters=[('date', '>=', w.warm), ('date', '<=', w.last_signal)])
    raw = build_inputs(bars.loc[bars['date'].le(w.last_signal)], snaps, market, w.axis[:-2], w.first, columns)
    labels = build_return_paths(bars, w.axis, start=w.first, end=w.last_signal, label_end=w.last_quote, horizon=1)
    r1 = raw.keys.merge(labels, on=KEY, how='left', validate='one_to_one')['r_1'].to_numpy(dtype=np.float64)
    return AnnualPanel(raw, r1, w.last_quote)


def _sample(pools: list[np.ndarray]) -> np.ndarray:
    sizes = np.array([len(x) for x in pools])
    ends = sizes.cumsum()
    rows = np.linspace(0, ends[-1] - 1, min(NORM_ROWS, ends[-1]), dtype=np.int64)
    return np.concatenate([x[rows[(rows >= start) & (rows < end)] - start]
                           for x, start, end in zip(pools, ends - sizes, ends, strict=True)])


def fit_annual_norms(panels: list[AnnualPanel], limits: list[int]) -> dict[str, NormStats]:
    pools = {name: [] for name in ('rank', 'stage', 'industry', 'market')}
    for i, (panel, days) in enumerate(zip(panels, limits, strict=True)):
        raw = panel.raw
        stop = panel.rows_through(days)
        pools['rank'].append(raw.rank[:stop][np.isfinite(panel.r1[:stop])])
        first, end = (HISTORY - 1 if i else 0), HISTORY - 1 + days
        for name in ('stage', 'industry'):
            x = getattr(raw, name)[:, first:end]
            pools[name].append(x[x[..., -1] > 0, :-1])
        pools['market'].append(raw.market[first:end])
    return {name: NormStats.fit(_sample(parts)) for name, parts in pools.items()}
