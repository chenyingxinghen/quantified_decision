from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ['date', 'code']


def fixed_slot_returns(ordered_r1: np.ndarray, widths: tuple[int, ...], buy_cost: float, sell_cost: float):
    """One preselected slot per row, with unobserved slots retaining their cash allocation."""
    chosen = ordered_r1[:max(widths)]
    valid = np.isfinite(chosen)
    totals = np.r_[0., np.where(valid, chosen, 0.).cumsum()]
    counts = np.r_[0, valid.cumsum()]
    slots = np.asarray(widths)
    edge = np.minimum(len(chosen), slots)
    gross = totals[edge] / slots
    observed = counts[edge]
    coverage = observed / slots
    return gross, gross - coverage * (buy_cost + sell_cost), coverage, observed


def fixed_holding_daily(scores: pd.DataFrame, returns: pd.DataFrame, *, top_k: int = 5,
                        buy_cost: float = 0.005, sell_cost: float = 0.005,
                        widths=(5, 20, 50, 100)) -> tuple[pd.DataFrame, dict]:
    """Equal fixed slots, sorted by descending score then ascending code, without replacements."""
    ks = tuple(sorted(set((top_k, *widths))))
    if ks[0] < 1 or not 0 <= buy_cost < 1 or not 0 <= sell_cost < 1:
        raise ValueError('invalid holdings or transaction costs')
    for frame, col in ((scores, 'score'), (returns, 'r1')):
        if not {*KEYS, col} <= set(frame.columns) or frame.duplicated(KEYS).any():
            raise ValueError(f'invalid or duplicate {col} keys')
    valid = scores.loc[np.isfinite(scores['score']), [*KEYS, 'score']]
    if valid.empty:
        raise ValueError('no eligible scores')
    joined = valid.merge(returns[[*KEYS, 'r1']], on=KEYS, how='left', validate='one_to_one')
    ordered = joined.sort_values(['date', 'score', 'code'], ascending=[True, False, True], ignore_index=True)
    rows = []
    for day, group in ordered.groupby('date', sort=False):
        r = group['r1'].to_numpy(float)
        known = np.isfinite(r)
        gross, net, coverage, n = fixed_slot_returns(r, ks, buy_cost, sell_cost)
        record = {'date': day, 'pool_n': len(r), 'observable_n': int(known.sum()),
                  'pool_gross': r[known].mean() if known.any() else np.nan}
        for i, k in enumerate(ks):
            record.update({f'top{k}_gross': gross[i], f'top{k}_net': net[i],
                           f'top{k}_coverage': coverage[i], f'top{k}_n': int(n[i])})
        rows.append(record)
    daily = pd.DataFrame(rows)
    x = daily[f'top{top_k}_net']
    sd = float(x.std()) if len(x) > 1 else None
    return daily, {'days': len(x), 'mean_net': float(x.mean()), 'sd_daily': sd,
                   'se_daily': sd / np.sqrt(len(x)) if sd is not None else None,
                   'mean_gross': float(daily[f'top{top_k}_gross'].mean()),
                   'mean_pool_gross': float(daily['pool_gross'].mean()),
                   'mean_coverage': float(daily[f'top{top_k}_coverage'].mean()),
                   'buy_cost': buy_cost, 'sell_cost': sell_cost, 'top_k': top_k,
                   'widths': {str(k): float(daily[f'top{k}_net'].mean()) for k in ks}}
