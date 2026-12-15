"""同一 T 收盘仓位快照下的订单机会诊断。"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

KEY = ['date', 'code']


def _price(quote, date, code, side=None):
    try:
        row = quote.loc[(date, code)]
    except KeyError:
        return np.nan
    if row['is_suspended'] != 0 or not all(np.isfinite(row[k]) and row[k] > 0
                                           for k in ('open', 'close', 'nav')):
        return np.nan
    if side:
        if not np.isfinite(row['preclose']) or row['preclose'] <= 0 or not np.isfinite(row['limit_pct']):
            return np.nan
        gap = row['open'] / row['preclose'] - 1
        if (side == 'buy' and gap >= row['limit_pct'] - .0035) or \
                (side == 'sell' and gap <= -row['limit_pct'] + .0035):
            return np.nan
    return float(row['nav'] * row['open'] / row['close'])


def _quote_index(bars):
    return bars if isinstance(bars.index, pd.MultiIndex) else bars.set_index(KEY)


def execution_snapshots(bars, calendar, selections, *, slots=5, hold=10,
                         buy_cost=.005, sell_cost=.005):
    """Reconstruct the sealed proxy account at each T close without future filtering."""
    if slots < 1 or hold < 1:
        raise ValueError('invalid execution contract')
    if isinstance(bars.index, pd.MultiIndex):
        if bars.index.has_duplicates:
            raise ValueError('duplicate quotes')
    elif bars.duplicated(KEY).any():
        raise ValueError('duplicate quotes')
    quote = _quote_index(bars)
    days = calendar if isinstance(calendar, list) else list(calendar)
    by_day = {date: group.code.tolist() for date, group in selections.groupby('date', sort=True)}
    cash, positions, pending = 1., {}, []
    last_mark = {}
    snapshots = []

    for i, date in enumerate(days):
        for code in list(positions):
            position = positions[code]
            mark = _price(quote, date, code)
            if np.isfinite(mark):
                last_mark[code] = mark
            if i < position['due']:
                continue
            px = _price(quote, date, code, 'sell')
            if not np.isfinite(px):
                continue
            cash += position['shares'] * px * (1 - sell_cost)
            del positions[code]
        for code, budget in pending:
            px = _price(quote, date, code, 'buy')
            if len(positions) >= slots or code in positions or not np.isfinite(px):
                continue
            value = min(budget, cash / (1 + buy_cost))
            if value <= 1e-12:
                continue
            cash -= value * (1 + buy_cost)
            positions[code] = {'date': date, 'entry': i, 'due': i + hold,
                               'shares': value / px, 'cost': value * (1 + buy_cost)}
            last_mark[code] = px
        pending = []
        for code in positions:
            px = _price(quote, date, code)
            if np.isfinite(px):
                last_mark[code] = px
        equity = cash + sum(position['shares'] * last_mark[code]
                            for code, position in positions.items())
        close_equity = cash
        for code, position in positions.items():
            try:
                close_mark = float(quote.loc[(date, code)]['nav'])
            except KeyError:
                close_mark = np.nan
            close_equity += position['shares'] * (
                close_mark if np.isfinite(close_mark) and close_mark > 0 else last_mark[code])
        snapshots.append({'date': date, 'index': i, 'cash': float(cash),
                          'equity': float(close_equity), 'held': frozenset(positions),
                          'positions': {code: position.copy() for code, position in positions.items()},
                          'slots_available': slots - len(positions)})
        if i + 1 < len(days):
            free = slots - len(positions)
            for code in by_day.get(date, []):
                if code in positions:
                    continue
                if len(pending) < free:
                    pending.append((code, close_equity / slots))
    return snapshots


def counterfactual_orders(snapshot, codes: Iterable[str], bars, calendar, *, slots=5,
                           hold=10, buy_cost=.005, sell_cost=.005):
    """Evaluate one model's candidates against a supplied common T-close snapshot."""
    quote = _quote_index(bars)
    days = calendar if isinstance(calendar, list) else list(calendar)
    index = snapshot['index']
    if index + 1 >= len(days):
        return []
    held = snapshot['held']
    eligible = [(rank, code) for rank, code in enumerate(codes, start=1) if code not in held]
    submitted = eligible[:snapshot['slots_available']]
    budget = snapshot['equity'] / slots
    cash = snapshot['cash']
    entry_index = index + 1
    entry_date = days[entry_index]
    for code, position in snapshot['positions'].items():
        if position['due'] > entry_index:
            continue
        exit = _price(quote, entry_date, code, 'sell')
        if np.isfinite(exit):
            cash += position['shares'] * exit * (1 - sell_cost)
    orders = []
    for rank, code in submitted:
        entry = _price(quote, entry_date, code, 'buy')
        row = {'code': code, 'submitted_rank': rank, 'entry_date': entry_date,
               'status': 'filled' if np.isfinite(entry) else 'buy_failed',
               'entry_index': entry_index, 'exit_index': np.nan,
               'exit_date': None, 'exit_status': None, 'gross_return': np.nan,
               'net_return': np.nan, 'cash_capped': False, 'invested_value': 0.}
        if not np.isfinite(entry):
            orders.append(row)
            continue
        value = min(budget, cash / (1 + buy_cost))
        if value <= 1e-12:
            row['status'] = 'cash_limited'
            orders.append(row)
            continue
        row['cash_capped'] = value < budget * (1 - 1e-12)
        row['invested_value'] = value
        cash -= value * (1 + buy_cost)
        due = entry_index + hold
        for exit_index in range(due, len(days)):
            exit_date = days[exit_index]
            exit = _price(quote, exit_date, code, 'sell')
            if np.isfinite(exit):
                row['exit_index'] = exit_index
                row['exit_date'] = exit_date
                row['exit_status'] = 'on_time' if exit_index == due else 'delayed'
                row['gross_return'] = exit / entry - 1
                row['net_return'] = (exit / entry) * (1 - sell_cost) / (1 + buy_cost) - 1
                break
        if row['exit_status'] is None:
            row['exit_status'] = 'unresolved'
        orders.append(row)
    return orders
