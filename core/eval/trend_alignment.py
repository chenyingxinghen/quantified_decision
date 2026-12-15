"""冻结分数的策略尺度复评；选股完整案例与有限资金代理分开。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

KEY = ['date', 'code']
SEGMENTS = ((0, 1), (1, 5), (5, 10), (10, 15))


def selection_daily(universe, predictions, labels, year, trend):
    if universe.duplicated(KEY).any() or labels.duplicated(KEY).any():
        raise ValueError('duplicate candidate or label keys')
    joined = universe[KEY].merge(labels, on=KEY, how='left', validate='one_to_one')
    state = universe[KEY].merge(trend, on=KEY, how='left', validate='one_to_one')
    rows, selected = [], []
    for date, ids in joined.groupby('date', sort=True).indices.items():
        ids = np.asarray(ids)
        codes = joined.iloc[ids]['code'].to_numpy()
        d = joined.iloc[ids]
        for name, scores in predictions.items():
            if len(scores) != len(universe) or not np.isfinite(scores).all():
                raise ValueError('scores must cover every T-close candidate')
            order = np.lexsort((codes, -scores[ids]))
            top = order[:5]
            for j in top:
                selected.append({'year': year, 'date': date, 'model': name, 'code': codes[j],
                                 'trend20': state.iloc[ids[j]]['trend20']})
            for h in (5, 10, 15):
                y = d[f'r_{h}'].to_numpy(float)
                known = np.isfinite(y)
                observed = known[top]
                value = y[top][observed]
                pool = float(y[known].mean()) if known.any() else np.nan
                ranks = np.full(len(y), np.nan)
                ranks[known] = rankdata(y[known], method='average') / known.sum()
                r = {'year': year, 'date': date, 'model': name, 'horizon': h,
                     'pool_n': len(y), 'pool_observed': int(known.sum()),
                     'top5_selected': len(top), 'top5_observed': int(observed.sum()),
                     'pool_gross': pool, 'top5_gross': value.mean() if len(value) else np.nan,
                     'top5_positive': (value > 0).mean() if len(value) else np.nan,
                     'top5_decile_hit': (ranks[top][observed] > .9).mean() if len(value) else np.nan}
                r['top5_excess'] = r['top5_gross'] - pool
                for k in (20, 50):
                    v = y[order[:k]]
                    v = v[np.isfinite(v)]
                    r[f'top{k}_gross'] = v.mean() if len(v) else np.nan
                rows.append(r)
            for a, b in SEGMENTS:
                left = np.zeros(len(d)) if a == 0 else d[f'r_{a}'].to_numpy(float)
                right = d[f'r_{b}'].to_numpy(float)
                valid = np.isfinite(left) & np.isfinite(right) & (left > -1) & (right > -1)
                logret = np.full(len(d), np.nan)
                logret[valid] = np.log1p(right[valid]) - np.log1p(left[valid])
                chosen = logret[top]
                v = chosen[np.isfinite(chosen)]
                pool = logret[valid].mean() if valid.any() else np.nan
                rows.append({'year': year, 'date': date, 'model': name, 'horizon': 0,
                             'segment': f'{a+1}-{b}', 'top5_log': v.mean() if len(v) else np.nan,
                             'pool_log': pool, 'log_excess': v.mean() - pool if len(v) else np.nan,
                             'top5_observed': len(v), 'top5_selected': len(top)})
            # Fixed complete-path cohort: segment means now add exactly to log R15.
            path = d[[f'r_{i}' for i in range(1, 16)]].to_numpy(float)
            common = np.isfinite(path).all(axis=1) & (path > -1).all(axis=1)
            top_common = top[common[top]]
            for a, b in SEGMENTS:
                logret = np.log1p(path[:, b-1]) - (0 if a == 0 else np.log1p(path[:, a-1]))
                v = logret[top_common]
                rows.append({'year': year, 'date': date, 'model': name, 'horizon': -1,
                             'segment': f'{a+1}-{b}', 'top5_log': v.mean() if len(v) else np.nan,
                             'pool_log': logret[common].mean() if common.any() else np.nan,
                             'log_excess': v.mean()-logret[common].mean() if len(v) and common.any() else np.nan,
                             'top5_observed': len(v), 'top5_selected': len(top),
                             'top5_mae_close': d.iloc[top_common]['mae_close'].mean() if len(v) else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(selected)


def trend_and_adverse(bars, calendar, candidates):
    """T 日已知的 20 日复权收盘趋势；路径不利波动用入场后收盘代理。"""
    days = pd.Index(calendar)
    codes = pd.Index(sorted(bars['code'].unique()))
    shape = (len(days), len(codes))
    nav = np.full(shape, np.nan)
    op = np.full(shape, np.nan)
    di, ci = days.get_indexer(bars['date']), codes.get_indexer(bars['code'])
    if (di < 0).any():
        raise ValueError('quote outside development calendar')
    valid = bars['is_suspended'].eq(0) & bars['nav'].gt(0) & bars['close'].gt(0) & bars['open'].gt(0)
    nav[di[valid], ci[valid]] = bars.loc[valid, 'nav']
    op[di[valid], ci[valid]] = bars.loc[valid, 'nav'] * bars.loc[valid, 'open'] / bars.loc[valid, 'close']
    ds, cs = days.get_indexer(candidates['date']), codes.get_indexer(candidates['code'])
    good = (ds >= 20) & (cs >= 0)
    trend = np.full(len(ds), np.nan)
    trend[good] = nav[ds[good], cs[good]] / nav[ds[good]-20, cs[good]] - 1
    mae = np.full(len(ds), np.nan)
    for i in np.flatnonzero((cs >= 0) & (ds+16 < len(days))):
        path = nav[ds[i]+1:ds[i]+16, cs[i]]
        entry = op[ds[i]+1, cs[i]]
        if np.isfinite(entry) and np.isfinite(path).all():
            mae[i] = min(0., float(path.min()/entry-1))
    return candidates[KEY].assign(trend20=trend), candidates[KEY].assign(mae_close=mae)


def replay_proxy(bars, calendar, selections, *, slots=5, hold=10, buy_cost=.005, sell_cost=.005):
    """T 收盘 Top5 下单，次日开盘；退出失败逐日重试，不刷新持有期。"""
    if slots < 1 or hold < 1 or not all(0 <= x < 1 for x in (buy_cost, sell_cost)):
        raise ValueError('invalid execution contract')
    if bars.duplicated(KEY).any():
        raise ValueError('duplicate quotes')
    quote = bars.set_index(KEY)
    by_day = {d: g['code'].tolist() for d, g in selections.groupby('date', sort=True)}
    cash, positions, pending = 1., {}, []
    last_mark, trades, daily = {}, [], []
    failures = {'buy_failed': 0, 'sell_failed_days': 0, 'duplicate_ignored': 0, 'cash_limited': 0}

    def price(date, code, side=None):
        try:
            row = quote.loc[(date, code)]
        except KeyError:
            return np.nan
        if row['is_suspended'] != 0 or not all(np.isfinite(row[k]) and row[k] > 0 for k in ('open', 'close', 'nav')):
            return np.nan
        if side:
            if not np.isfinite(row['preclose']) or row['preclose'] <= 0 or not np.isfinite(row['limit_pct']):
                return np.nan
            gap = row['open']/row['preclose']-1
            if (side == 'buy' and gap >= row['limit_pct']-.0035) or (side == 'sell' and gap <= -row['limit_pct']+.0035):
                return np.nan
        return float(row['nav'] * row['open'] / row['close'])

    for i, date in enumerate(calendar):
        # Release cash only at the predetermined open, with actual sell feasibility.
        for code in list(positions):
            p = positions[code]
            mark = price(date, code)
            if np.isfinite(mark):
                last_mark[code] = mark
            if i < p['due']:
                continue
            px = price(date, code, 'sell')
            if not np.isfinite(px):
                failures['sell_failed_days'] += 1
                continue
            proceeds = p['shares'] * px * (1-sell_cost)
            cash += proceeds
            trades.append({'code': code, 'entry_date': p['date'], 'exit_date': date,
                           'hold': i-p['entry'], 'net_return': proceeds/p['cost']-1,
                           'cost_cash': p['buy_fee']+p['shares']*px*sell_cost})
            del positions[code]
        for code, budget in pending:
            px = price(date, code, 'buy')
            if len(positions) >= slots or code in positions:
                continue
            if not np.isfinite(px):
                failures['buy_failed'] += 1
                continue
            value = min(budget, cash/(1+buy_cost))
            if value <= 1e-12:
                failures['cash_limited'] += 1
                continue
            cash -= value*(1+buy_cost)
            positions[code] = {'date': date, 'entry': i, 'due': i+hold, 'shares': value/px,
                               'cost': value*(1+buy_cost), 'buy_fee': value*buy_cost}
            last_mark[code] = px
        pending = []
        for code in positions:
            px = price(date, code)
            if np.isfinite(px):
                last_mark[code] = px
        equity = cash + sum(p['shares']*last_mark[c] for c, p in positions.items())
        daily.append({'date': date, 'equity': equity, 'cash': cash, 'positions': len(positions)})
        # At T close budget uses known close marks, not the next day's realized prices.
        close_equity = cash
        for code, p in positions.items():
            try:
                row = quote.loc[(date, code)]
                close_mark = float(row['nav'])
            except KeyError:
                close_mark = np.nan
            close_equity += p['shares']*(close_mark if np.isfinite(close_mark) and close_mark > 0 else last_mark[code])
        free = slots-len(positions)
        if i+1 < len(calendar):
            for code in by_day.get(date, []):
                if code in positions:
                    failures['duplicate_ignored'] += 1
                elif len(pending) < free:
                    pending.append((code, close_equity/slots))
    frame = pd.DataFrame(daily)
    frame['net_return'] = frame['equity'].pct_change(fill_method=None)
    frame.loc[0, 'net_return'] = frame.loc[0, 'equity']-1
    return frame, pd.DataFrame(trades), failures | {'unliquidated': len(positions),
        'mean_occupancy': float(frame['positions'].mean()/slots),
        'ending_marked_equity': float(frame['equity'].iloc[-1])}
