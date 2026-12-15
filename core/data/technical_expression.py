"""D：同源的技术快照与 310 个股报价行。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import pipeline as cfg
from config.research import KEY
from core.data.calendar import trading_calendar
from core.data.research import dev_file
from core.labels.return_path import BAR_COLUMNS, build_return_paths

TECHNICAL = ('dist_high20', 'dist_high60', 'r2_20', 'ret_10', 'ret_5', 'ret_60', 'skip1_mom20',
             'slope20', 'body20', 'ret20_over_vol20', 'up_ratio_20', 'vol_ratio_20_60',
             'ts_pos_120', 'ts_pos_250', 'ts_pos_chg_60', 'ts_pos_range_250', 'amt_chg20',
             'turn_rel20', 'vol_price_corr20', 'max_dd_20', 'skew20', 'vol20', 'vol_ratio_d',
             'amp_expand', 'amt_ratio_5_20', 'limitup_cnt60', 'lower20', 'turn_z60', 'upper20',
             'ts_pos_turn_250', 'ts_pos_vol_250', 'age_since_local_low', 'trend_age')
STATES = ('is_st', 'stale_days')
LOOKBACK = 310
CHANNELS = ('open_vs_close', 'high_vs_close', 'low_vs_close', 'return', 'volume', 'amount',
            'turnover', 'limit_up', 'suspended', 'market_gap', 'open_known', 'high_known',
            'low_known', 'return_known', 'present')
GAP = CHANNELS.index('market_gap')
RETURN_UNIT = .05
ACTIVITY = (('volume', 1e6), ('amount', 1e7), ('turnover_rate', 1.))
BAR_INPUTS = (*BAR_COLUMNS, 'high', 'low', 'pctChg', *(name for name, _ in ACTIVITY),
              'is_limit_up', 'lim_asof_date', 'limit_is_rebuilt')


@dataclass
class ExpressionPanel:
    frame: pd.DataFrame
    bank: np.ndarray
    indices: np.ndarray
    date_index: np.ndarray
    history_counts: np.ndarray

    def paths(self, rows):
        path = self.bank[self.indices[rows, None] - np.arange(LOOKBACK - 1, -1, -1)]
        path[:, 0, GAP] = 0  # The oldest gap would refer to a quote outside the window.
        return path


def history_bank(bars, keys, calendar):
    if bars.duplicated(KEY).any() or keys.duplicated(KEY).any():
        raise ValueError('duplicate quote or candidate keys')
    bars = bars.sort_values(['code', 'date'], ignore_index=True)
    counts = bars.groupby('code', sort=False).cumcount().to_numpy()
    slots = np.arange(len(bars)) + (LOOKBACK - 1) * np.cumsum(counts == 0)
    bank = np.zeros((slots[-1] + 1, len(CHANNELS)), dtype=np.float32)
    x = np.zeros((len(bars), len(CHANNELS)), dtype=np.float32)
    close = bars.close.to_numpy(float)
    for j, field in enumerate(('open', 'high', 'low')):
        value = bars[field].to_numpy(float)
        known = np.isfinite(value) & np.isfinite(close) & (value > 0) & (close > 0)
        x[known, j] = np.log(value[known] / close[known]) / RETURN_UNIT
        x[:, 10 + j] = known
    pct = bars.pctChg.to_numpy(float)
    known = np.isfinite(pct)
    x[known, 3] = pct[known] / (100 * RETURN_UNIT)
    x[:, 13] = known
    for j, (field, unit) in enumerate(ACTIVITY, 4):
        value = bars[field].to_numpy(float)
        known = np.isfinite(value) & (value >= 0)
        x[:, j] = -1
        x[known, j] = np.log1p(value[known] / unit)
    x[:, 7] = bars.is_limit_up.to_numpy(float)
    x[:, 8] = bars.is_suspended.to_numpy(float)
    idx = pd.Index(calendar).get_indexer(bars.date)
    if (idx < 0).any() or not np.isfinite(x).all():
        raise ValueError('history outside the calendar or invalid quote flags')
    gap = np.diff(idx, prepend=idx[0])
    x[:, GAP] = np.log1p(np.where(counts == 0, 0, gap - 1))
    x[:, -1] = 1
    bank[slots] = x
    lookup = bars[KEY].assign(slot=slots, count=np.minimum(counts + 1, LOOKBACK))
    found = keys.merge(lookup, on=KEY, how='left', validate='one_to_one')
    if found.slot.isna().any():
        raise ValueError('T candidate has no historical quote')
    return bank, found.slot.to_numpy(np.int32), found['count'].to_numpy(np.int16)


def local_skew20(bars):
    ret = (bars.pctChg / 100).where(bars.is_suspended.eq(0)).to_numpy(float)
    out = np.full(len(bars), np.nan)
    for rows in bars.groupby('code', sort=False).indices.values():
        w = np.lib.stride_tricks.sliding_window_view(np.pad(ret[rows], (19, 0), constant_values=np.nan), 20)
        known = np.isfinite(w)
        n = known.sum(axis=1)
        mean = np.where(known, w, 0).sum(axis=1) / np.maximum(n, 1)
        d = np.where(known, w - mean[:, None], 0)
        ss = (d*d).sum(axis=1)
        flat = ss <= 1e-28
        valid = n >= 16
        skew = np.zeros(len(rows))
        compute = valid & ~flat
        k = n[compute]
        skew[compute] = k * np.sqrt(k - 1) / (k - 2) * (d[compute]**3).sum(axis=1) / ss[compute]**1.5
        out[rows[valid]] = skew[valid]
    return out


def expression_panels(years, calendar=None, *, audit=False):
    years = set(years)
    if not years or min(years) < 2010 or max(years) > int(cfg.SPLIT['val_end'][:4]):
        raise ValueError('technical expression panels are development-only')
    dev_file(cfg.CLEAN_DIR/'market_daily.parquet')
    cal = pd.Index(trading_calendar() if calendar is None else calendar)
    warm = None
    for year in range(2009, max(years) + 1):
        first, last = f'{year}-01-01', f'{year}-12-31'
        quotes = pd.read_parquet(dev_file(cfg.CLEAN_DIR/f'daily_{year}.parquet'), columns=list(BAR_INPUTS),
                                 filters=[('date', '>=', first), ('date', '<=', last)])
        if (quotes.lim_asof_date.gt(quotes.date).fillna(False).any()
                or not quotes.limit_is_rebuilt.eq(0).fillna(False).all()):
            raise ValueError(f'{year}: limit flags are not point-in-time')
        history = pd.concat([warm, quotes], ignore_index=True).sort_values(['code', 'date'], ignore_index=True)
        warm = history.groupby('code', sort=False).tail(LOOKBACK - 1)
        if year not in years:
            continue
        features = pd.read_parquet(dev_file(cfg.FEATURES_DIR/f'features_{year}.parquet'),
                                   columns=[*KEY, *TECHNICAL, *STATES],
                                   filters=[('date', '>=', first), ('date', '<=', last)])
        axis = cal[cal <= last]
        labels = build_return_paths(quotes, axis, start=first, end=axis[-1], label_end=axis[-1], horizon=10)
        frame = features.merge(labels[[*KEY, 'r_1', 'r_10']], on=KEY, validate='one_to_one')
        frame = frame.sort_values(KEY, ignore_index=True)
        current = history.loc[history.date.ge(first)]
        skew = current[KEY].assign(skew20_local=local_skew20(history)[history.date.ge(first)])
        if audit:
            frame['skew20_cached'] = frame['skew20']
        frame = frame.drop(columns='skew20').merge(skew, on=KEY, how='left', validate='one_to_one')
        frame = frame.rename(columns={'skew20_local': 'skew20'})
        bank, slots, counts = history_bank(history.loc[history.code.isin(quotes.code.unique())], frame[KEY], cal)
        yield year, ExpressionPanel(frame, bank, slots, cal.get_indexer(frame.date), counts)
