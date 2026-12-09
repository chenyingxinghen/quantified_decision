"""执行层成交模拟。"""
from __future__ import annotations

import numpy as np


def simulate_trades(board, k, mode, h_protect, score, buy_cost, sell_cost,
                    score_order: bool):
    """复制 37 号 _simulate，增加：补仓排序方式 + 逐笔成交记录。"""
    n_d, n_c = board.nav.shape
    cash = 1.0
    pos = {}
    pending = []
    equity = np.full(n_d, np.nan)
    turnover = 0.0
    trades = []
    for i in range(n_d):
        for pb in pending:
            ci = pb["ci"]
            if not bool(board.buyable[i, ci]) or not np.isfinite(board.nav[i, ci]):
                continue
            px = board.nav[i, ci]
            if px <= 0 or cash <= 0:
                continue
            value = min(pb["value"], cash / (1 + buy_cost))
            if value <= 0:
                continue
            shares = value / px
            cash -= value * (1 + buy_cost)
            turnover += value
            pos[ci] = {"shares": shares, "entry_i": i, "cost": value * (1 + buy_cost),
                       "signal_i": pb["signal_i"], "exit_trigger": None,
                       "signal_score": pb["signal_score"]}
        pending = []
        for ci in list(pos.keys()):
            p = pos[ci]
            if p["exit_trigger"] is None:
                if mode == "C":
                    p["exit_trigger"] = board.exit_rank(ci, p["entry_i"], 0)
                else:
                    trg_risk = board.exit_risk(ci, p["entry_i"])
                    trg_rank = board.exit_rank(ci, p["entry_i"], h_protect)
                    cands = [t for t in (trg_risk, trg_rank) if t is not None]
                    p["exit_trigger"] = min(cands) if cands else None
            if p["exit_trigger"] is None or i < p["exit_trigger"]:
                continue
            if not bool(board.sellable[i, ci]) or not np.isfinite(board.nav[i, ci]):
                continue
            px = board.nav[i, ci]
            proceeds = p["shares"] * px * (1 - sell_cost)
            cash += proceeds
            turnover += p["shares"] * px
            trades.append({"ci": ci, "entry_i": p["entry_i"], "exit_i": i,
                           "ret_net": proceeds / p["cost"] - 1.0,
                           "signal_i": p["signal_i"], "signal_score": p["signal_score"],
                           "hold": i - p["entry_i"]})
            del pos[ci]
        eq = cash
        for ci, p in pos.items():
            px = board.nav[i, ci]
            if np.isfinite(px) and px > 0:
                eq += p["shares"] * px
        equity[i] = eq
        free = k - len(pos) - len(pending)
        if free > 0 and i + 1 < n_d:
            held = set(pos.keys())
            cand = np.flatnonzero(board.in_topk[i] & board.tradable[i])
            if score_order:
                fin = cand[np.isfinite(score[i][cand])]
                cand = fin[np.argsort(-score[i][fin])]
            n_added = 0
            for ci in cand:
                if n_added >= free:
                    break
                if ci in held:
                    continue
                val = equity[i] / k
                if val <= 0:
                    continue
                pending.append({"ci": int(ci), "value": val, "signal_i": i,
                                "signal_score": float(score[i][ci])})
                n_added += 1
    last = n_d - 1
    for ci, p in pos.items():
        px = board.nav[last, ci]
        if np.isfinite(px) and px > 0:
            proceeds = p["shares"] * px * (1 - sell_cost)
            cash += proceeds
            trades.append({"ci": ci, "entry_i": p["entry_i"], "exit_i": last,
                           "ret_net": proceeds / p["cost"] - 1.0,
                           "signal_i": p["signal_i"], "signal_score": p["signal_score"],
                           "hold": last - p["entry_i"]})
    equity[last] = cash
    return {"equity": equity, "trades": trades, "turnover": turnover}
