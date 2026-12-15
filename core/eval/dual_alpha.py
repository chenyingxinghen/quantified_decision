"""rank + industry 双 alpha 的打分与扣费账户评价。

market 是日级标量，单独无法改变截面选股，只通过与个股 alpha 的乘积做交互；
score 里 market 项形如 w_m · m_norm · (alpha - 当日均值)，是纯截面量。
所有打分在完整 T 日候选上计算，不按未来可成交性过滤。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.eval.fold_archive import read_json
from core.eval.four_target_returns import evaluate
from core.labels.return_path import BAR_COLUMNS

KEY = ['date', 'code']
SIGNALS = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/signals'
CONTRACT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_ab_v1/protocol.json'


def load_signals(year: int, seed: int) -> pd.DataFrame:
    path = SIGNALS/f'{year}_s{seed}'/'signals.parquet'
    stamp = SIGNALS/f'{year}_s{seed}'/'complete.json'
    frame = pd.read_parquet(path)
    if not stamp.is_file() or read_json(stamp)['signal_sha256'] != __import__('hashlib').sha256(path.read_bytes()).hexdigest():
        raise ValueError(f'dual-alpha signal binding changed: {path}')
    return frame


def score_frame(f: pd.DataFrame, w_rank: float, w_ind: float,
                w_market: float = 0.0) -> np.ndarray:
    """三路分位打分。market 按日 z-score 后乘个股 alpha 偏离做交互。"""
    d = f['date']
    r = f['rank'].groupby(d).rank(pct=True).to_numpy(float)
    i = f['industry'].groupby(d).rank(pct=True).fillna(.5).to_numpy(float)
    score = w_rank*r + w_ind*i
    if w_market != 0.0:
        # market 是日级标量：按信号日取唯一值，做 60 日滚动标准分后，
        # 乘个股 rank 偏离（截面中心化），使市场状态只通过交互改变当日名次。
        daily_m = f[['date', 'market']].drop_duplicates('date').sort_values('date')
        mz = (daily_m['market'] - daily_m['market'].rolling(60, min_periods=20).mean()) / \
             (daily_m['market'].rolling(60, min_periods=20).std() + 1e-9)
        m_by_day = dict(zip(daily_m['date'], mz.fillna(0.0)))
        m_state = d.map(m_by_day).to_numpy(float)
        inter = m_state * (r - .5)          # 截面中心化的个股偏离
        score = score + w_market*inter
    return np.asarray(score, dtype=np.float64)


def account_frame(year: int) -> pd.DataFrame:
    return pd.read_parquet(cfg.CLEAN_DIR/f'daily_{year}.parquet',
                           columns=list(dict.fromkeys((*BAR_COLUMNS, 'preclose', 'limit_pct'))))


def evaluate_weights(year: int, seed: int, bars: pd.DataFrame, days: list[str],
                     w_rank: float, w_ind: float, w_market: float = 0.0,
                     start: str | None = None, end: str | None = None) -> dict:
    f = load_signals(year, seed)
    if start:
        f = f[f.date.ge(start)]
    if end:
        f = f[f.date.le(end)]
    f = f.reset_index(drop=True)
    if f.empty:
        raise ValueError('empty signal window')
    score = score_frame(f, w_rank, w_ind, w_market)
    use = bars[bars.date.between(f.date.min(), f.date.max())]
    sdays = sorted(use.date.unique())
    contract = read_json(CONTRACT)['execution']
    metrics, _, _ = evaluate(use, sdays, f, score, contract)
    return metrics
