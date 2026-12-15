"""次日开盘入场、尾盘条件退出。只生成事后标签。"""
import numpy as np
import pandas as pd
import talib

KEY = ['date', 'code']
FIELDS = KEY + ['open', 'close', 'high', 'low', 'preclose', 'limit_pct',
                'volume', 'tradestatus', 'outDate']


def adjusted_prices(bars):
    # 以首日为锚向前累计，避免未来公司行为改变 T 的 ATR。
    prev = bars.groupby('code', sort=False).close.shift()
    ratio = bars.preclose / prev
    scale = ratio.where(ratio.between(.05, 20) & (ratio - 1).abs().gt(.003), 1.)
    scale = 1 / scale.groupby(bars.code, sort=False).cumprod().to_numpy()
    op, high, low, close = (bars[k].to_numpy(float) * scale for k in ('open', 'high', 'low', 'close'))
    atr = np.full(len(bars), np.nan)
    for idx in bars.groupby('code', sort=False).indices.values():
        atr[idx] = talib.ATR(high[idx], low[idx], close[idx], timeperiod=14)
    return op, close, atr


def atr_labels(keys, bars, calendar, *, cutoff, buy_cost=.005, sell_cost=.005):
    """日线近似，按市场日历计时，年末不强平。net 为回测 Trade.pnl_pct。"""
    days = pd.Index(calendar)
    if not days.is_unique or not days.is_monotonic_increasing or days.hasnans:
        raise ValueError('invalid trading calendar')
    days = days[days <= cutoff]
    keys = keys[KEY].reset_index(drop=True)
    b = bars.loc[bars.date.le(cutoff), FIELDS].sort_values(['code', 'date'], ignore_index=True)
    if b.empty or keys.duplicated().any() or b.duplicated(KEY).any():
        raise ValueError('empty quotes or duplicated keys')
    codes = pd.Index(b.code.unique())
    day, stock = days.get_indexer(b.date), codes.get_indexer(b.code)
    t, s = days.get_indexer(keys.date), codes.get_indexer(keys.code)
    if min(day.min(), stock.min(), t.min(), s.min()) < 0:
        raise ValueError('invalid date or code')
    lookup = np.full((len(days) + 1, len(codes)), -1, dtype=np.int32)
    lookup[day, stock] = np.arange(len(b))
    signal, entry = lookup[t, s], lookup[t + 1, s]
    if (signal < 0).any():
        raise ValueError('missing signal quote')
    op, close, atr = adjusted_prices(b)
    a = atr[signal]
    px = op[entry]
    trading = (b.volume.gt(0) & b.tradestatus.eq(1)).to_numpy(bool)
    limit = b.limit_pct.to_numpy(np.float32).astype(float)
    pre = b.preclose.to_numpy(float)
    up = np.round(pre * (1 + limit) + 1e-12, 2)
    down = np.round(pre * (1 - limit) + 1e-12, 2)
    relevant = b.date.to_numpy(dtype=str) >= str(keys.date.min())
    if (trading & relevant & (~np.isfinite(limit) | ~np.isfinite(pre) | (pre <= 0))).any():
        raise ValueError('missing point-in-time price-limit inputs')
    blocked = b.open.to_numpy(float) >= up - 1e-9
    sellable = trading & (b.high.to_numpy(float) > down + 1e-9)
    n = len(keys)
    reason = np.full(n, 'censored', dtype=object)
    reason[(entry < 0) | ~np.isfinite(px) | (px <= 0)] = 'missing_open'
    reason[(entry >= 0) & ~trading[entry]] = 'suspended'
    reason[(entry >= 0) & trading[entry] & blocked[entry]] = 'limit_up'
    reason[t + 1 >= len(days)] = 'pending_entry'
    reason[~np.isfinite(a) | (a <= 0)] = 'invalid_atr'
    filled = reason == 'censored'
    active = np.flatnonzero(filled)
    last = px.copy()
    out_day = np.full(n, -1, dtype=int)
    gross = np.full(n, np.nan)
    delays = np.zeros(n, dtype=int)
    extended = np.zeros(n, dtype=bool)
    out_date = b.outDate.fillna('').to_numpy()[signal]
    delist = days.searchsorted(np.where(out_date == '', '9999-12-31', out_date))
    # 买入日 h=0 不可卖。被封住的退出信号不锁存，下一日重新判定。
    for h in range(len(days)):
        i = active[t[active] + 1 + h < len(days)]
        if not len(i):
            break
        d = t[i] + 1 + h
        j = lookup[d, s[i]]
        present = (j >= 0) & np.isfinite(close[j]) & (close[j] > 0)
        last[i[present]] = close[j[present]]
        if h == 0:
            continue
        mark = last[i]
        sl = mark <= px[i] - a[i]
        tp = mark >= px[i] + 3 * a[i]
        time = (h >= 7) & ((mark - px[i]) / px[i] <= .15)
        extended[i] |= present & sellable[j] & (h >= 7) & ~(sl | tp | time)
        trigger = present & (sl | tp | time)
        delays[i] += trigger & ~sellable[j]
        gone = (j < 0) & (d >= delist[i])
        done = (trigger & sellable[j]) | gone
        k = i[done]
        out_day[k] = d[done]
        gross[k] = mark[done] * np.where(gone[done], .5, 1.) / px[k] - 1
        reason[k] = np.select([gone[done], sl[done], tp[done]],
                              ['delist', 'stop_loss', 'take_profit'], default='time_stop')
        active = i[~done]
    dates = np.append(days.to_numpy(dtype=object), None)
    entry_idx = np.where(filled, t+1, len(days))
    return keys.assign(reason=reason, filled=filled, entry_date=dates[entry_idx],
                       exit_date=dates[out_day], hold=np.where(out_day >= 0, out_day-t-1, np.nan),
                       atr_over_entry=np.where(filled, a/px, np.nan), blocked_days=delays,
                       extended=extended, gross=gross, net=(1+gross)*(1-sell_cost)/(1+buy_cost)-1)
