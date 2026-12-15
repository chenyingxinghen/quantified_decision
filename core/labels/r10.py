"""R10 research labels with point-in-time suspension and delisting settlement."""
import numpy as np
import pandas as pd
from config import pipeline as cfg
from core.labels.return_path import BAR_COLUMNS, build_return_paths

COLUMNS = [*BAR_COLUMNS, 'outDate']
KEY = ['date', 'code']


def _adjusted(bars, rows):
    data = bars.iloc[rows]
    op, close, nav = (data[k].to_numpy(float, na_value=np.nan) for k in ('open', 'close', 'nav'))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        price = nav * (op / close)
    ok = (op > 0) & (close > 0) & (nav > 0) & (price > 0) & np.isfinite(price)
    return np.where(ok, price, np.nan)


def build_r10(bars, calendar, *, start, end, label_end):
    """Keep T+1 entry. Resolve T+11 suspensions at the first resumed open.

    A confirmed delisting ends an entered position at exactly -50%. The event
    date is label metadata only. Missing ordinary quotes never imply a halt.
    """
    days = pd.Index(calendar)
    days = days[days <= label_end]
    b = bars.loc[bars.date.between(start, label_end), COLUMNS].reset_index(drop=True)
    base = build_return_paths(b, days, start=start, end=end, label_end=label_end,
                              horizon=10, terminal_only=True)
    if base.empty:
        return base.assign(r10_date=None, r10_reason=None)
    signal = (b.date.le(end) & b.is_tradable.eq(1)).fillna(False).to_numpy(bool)
    pos = days.get_indexer(base.date)
    due = pos + 11
    entered = base.entry_observed.to_numpy(bool)
    ret = base.r_10.to_numpy(float, copy=True)
    normal = np.isfinite(ret)
    dates = np.full(len(base), None, dtype=object)
    dates[normal] = days.take(due[normal])
    reason = np.select([~entered, normal, due >= len(days)],
                       ['no_entry', 'scheduled', 'cutoff'], default='missing_quote').astype(object)

    # Historical stock metadata already includes dates of future delistings.
    events = b.loc[b.outDate.notna() & b.outDate.ne('') & b.outDate.le(label_end),
                   ['code', 'outDate']].drop_duplicates().set_index('code').outDate
    if not events.index.is_unique:
        raise ValueError('conflicting delisting dates')
    pd.to_datetime(events, format='%Y-%m-%d', errors='raise')
    out = base.code.map(events).fillna('').to_numpy(dtype=object)
    known = out > base.date.to_numpy(dtype=object)
    due_date = days.take(due.clip(max=len(days)-1)).to_numpy(dtype=object)
    gone = entered & known & ((due >= len(days)) | (out <= due_date))
    pending = np.flatnonzero(entered & ~normal & ~gone & (due < len(days)))
    if len(pending):
        # Search sorted (stock, day) keys. A prior halt also covers omitted bars.
        width = len(days)
        key = pd.factorize(b.code, sort=False)[0].astype(np.int64) * width + days.get_indexer(b.date)
        order = key.argsort()
        ordered = key[order]
        start_key = key[signal]
        last = order[np.searchsorted(ordered, start_key[pending]+11, side='right')-1]
        halted = b.is_suspended.eq(1).fillna(False).to_numpy(bool)
        wait = pending[halted[last]]
        reason[wait] = 'pending_resume'
        active = order[b.is_suspended.eq(0).fillna(False).to_numpy(bool)[order]]
        nxt = np.searchsorted(key[active], start_key[wait]+11, side='right')
        rows = active[nxt.clip(max=len(active)-1)]  # at least the observed entry
        available = (nxt < len(active)) & (key[rows]//width == start_key[wait]//width)
        resumed, exits = wait[available], rows[available]
        dates[resumed] = days.take(key[exits] % width)
        gone[wait[~available]] = known[wait[~available]]
        gone[resumed] = known[resumed] & (out[resumed] <= dates[resumed])
        entry = order[np.searchsorted(ordered, start_key[resumed]+1)]
        with np.errstate(over='ignore'):
            value = _adjusted(b, exits) / _adjusted(b, entry) - 1
        valid = np.isfinite(value)
        ret[resumed[valid]] = value[valid]
        reason[resumed] = np.where(valid, 'resumed', 'missing_resume_price')
        dates[resumed[~valid]] = None
    ret[gone] = -.5
    dates[gone] = out[gone]
    reason[gone] = 'delisted'
    return base.assign(r_10=ret, r10_date=dates, r10_reason=reason)


def load_r10(keys, calendar, cutoff):
    """One signal year, reading later years only for still suspended stocks."""
    start, end = keys.date.min(), keys.date.max()
    first, last = int(start[:4]), int(cutoff[:4])
    if start[:4] != end[:4] or cutoff < end or cutoff > cfg.SPLIT['val_end']:
        raise ValueError('annual R10 boundary')

    def read(lo, hi, codes=None):
        filters = [('date', '>=', start), ('date', '<=', cutoff)]
        if codes is not None:
            filters.append(('code', 'in', codes))
        return pd.concat([pd.read_parquet(cfg.CLEAN_DIR/f'daily_{y}.parquet', columns=COLUMNS,
                                          filters=filters) for y in range(lo, hi+1)], ignore_index=True)

    mid = min(last, first+1)
    bars = read(first, mid)
    result = build_r10(bars, calendar, start=start, end=end, label_end=min(cutoff, f'{mid}-12-31'))
    codes = result.loc[result.r10_reason.eq('pending_resume'), 'code'].unique().tolist()
    if mid < last and codes:
        extra = pd.concat([bars.loc[bars.code.isin(codes)], read(mid+1, last, codes)], ignore_index=True)
        update = build_r10(extra, calendar, start=start, end=end, label_end=cutoff)
        result = pd.concat([result.loc[~result.code.isin(codes)], update], ignore_index=True)
    aligned = keys[KEY].merge(result, how='left', on=KEY, validate='1:1')
    if aligned.r10_reason.isna().any() or aligned.r10_date.dropna().gt(cutoff).any():
        raise ValueError('unmatched or immature R10 labels')
    return aligned


def market_r10(labels):
    group = labels.groupby('date', sort=False).r_10
    return group.mean().where(group.count() >= 50)
