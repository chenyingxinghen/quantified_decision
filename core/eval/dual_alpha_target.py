"""rank 逐年 walk-forward：两种监督目标的干净对照。

- energy_raw：现役标签（事件残差/持有天数×路径效率），执行口径之外。
- r10：T+1 开盘→T+11 开盘复权收益，与五槽十日执行契约同一收益定义。

其余（特征、lambdarank 超参、seed、分组、打分全候选）完全一致；只换监督目标。
边界：训练样本的标签终点必须严格早于评价年首个信号日，按各标签实际持有长度 cutoff，
而不是固定 purge 天数。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, _read_features, _read_factor_panel
from core.data.research import feature_columns
from core.labels.return_path import BAR_COLUMNS, build_return_paths
from core.models.norm import NormStats
from core.eval.fold_archive import read_json
from core.data.calendar import trading_calendar

LABELS = cfg.LABELS_CAUSAL_DIR
EV_COLS = ['date', 'code', 'event_observed', 'is_censored', 'event_return_resid', 'hold_days', 'path_eff']
KEY = ['date', 'code']
PARAMS = {'objective': 'lambdarank', 'metric': 'ndcg', 'ndcg_eval_at': [5],
          'lambdarank_truncation_level': 30, 'learning_rate': 0.03,
          'num_leaves': 15, 'min_data_in_leaf': 200, 'feature_fraction': 0.6,
          'bagging_fraction': 0.8, 'bagging_freq': 1, 'lambda_l2': 1.0,
          'verbose': -1, 'num_threads': 0}
MAX_HOLD = 60   # 事件标签最长终点（config.labels.OBS_MAX）


def load_energy_panel(years: list[int]) -> tuple[pd.DataFrame, list[str]]:
    feat = [*feature_columns(), *RANK_EXTRA_COLS]
    base = [c for c in feat if c not in set(RANK_EXTRA_COLS)]
    frames = []
    for y in years:
        f = _read_features(y, base)
        lab = pd.read_parquet(LABELS/f'labels_causal_{y}.parquet', columns=EV_COLS)
        lab['date'] = lab['date'].astype(str); lab['code'] = lab['code'].astype(str)
        lab = lab[(lab.event_observed == 1) & (lab.is_censored == 0)]
        ok = ((lab.hold_days.fillna(0) > 0) & np.isfinite(lab.event_return_resid)
              & np.isfinite(lab.path_eff))
        lab['label_value'] = np.where(ok, (lab.event_return_resid/lab.hold_days)*lab.path_eff, np.nan)
        lab['label_rows'] = lab['hold_days'].where(ok)     # 标签终点用的市场日偏移
        lab = lab[np.isfinite(lab.label_value)]
        frames.append(f.merge(lab[KEY+['label_value', 'label_rows']], on=KEY, how='inner')
                      .merge(_read_factor_panel(y, RANK_EXTRA_COLS), on=KEY, how='inner'))
    out = pd.concat(frames, ignore_index=True)
    return out, feat


def load_r10_panel(years: list[int], cal: pd.Index) -> tuple[pd.DataFrame, list[str]]:
    """用执行口径 R10 做监督：每天全候选的 R10 标签，成熟才入训练。"""
    feat = [*feature_columns(), *RANK_EXTRA_COLS]
    base = [c for c in feat if c not in set(RANK_EXTRA_COLS)]
    frames = []
    for y in years:
        f = _read_features(y, base)
        # 标签终点需跨到下年 11 个交易日：bars 与日历都多读一年，但信号只在 y 年内。
        bars = pd.concat([pd.read_parquet(cfg.CLEAN_DIR/f'daily_{yy}.parquet', columns=list(BAR_COLUMNS))
                          for yy in (y, y+1) if (cfg.CLEAN_DIR/f'daily_{yy}.parquet').exists()],
                         ignore_index=True)
        axis = cal[cal <= f'{y+1}-12-31']
        year_end = str(cal[cal <= f'{y}-12-31'][-1])
        lab = build_return_paths(bars, axis, start=f'{y}-01-01', end=year_end,
                                 label_end=axis[-1], horizon=10, terminal_only=True)
        lab = lab[lab.date.notna() & np.isfinite(lab.r_10)].copy()
        lab['label_value'] = lab['r_10']
        lab['label_rows'] = 11                              # T+1 入场、T+1+10 计价
        frames.append(f.merge(lab[KEY+['label_value', 'label_rows']], on=KEY, how='inner')
                      .merge(_read_factor_panel(y, RANK_EXTRA_COLS), on=KEY, how='inner'))
    out = pd.concat(frames, ignore_index=True)
    return out, feat


def score_year(year: int, panel: pd.DataFrame, feat: list[str], seed: int,
               cal: pd.Index, rounds: int = 300) -> pd.DataFrame:
    """按标签终点 cutoff 训练，给当年全部可交易候选打分。"""
    base = [c for c in feat if c not in set(RANK_EXTRA_COLS)]
    clean = pd.read_parquet(cfg.CLEAN_DIR/f'daily_{year}.parquet', columns=['date', 'code', 'is_tradable'])
    clean = clean[clean.is_tradable.eq(1)][KEY].copy()
    clean['date'] = clean['date'].astype(str)
    feat_year = _read_features(year, base).merge(_read_factor_panel(year, RANK_EXTRA_COLS), on=KEY, how='left')
    score_keys = clean.merge(feat_year, on=KEY, how='left', validate='one_to_one')

    first = int(cal.searchsorted(f'{year}-01-01'))
    eval_start = cal[first]
    # 训练样本 (date, label_rows) 的终点 idx = day_idx + label_rows，必须 < eval_start
    d = panel['date'].to_numpy()
    day_idx = cal.get_indexer(d)
    if (day_idx < 0).any():
        raise ValueError('train date outside calendar')
    end_idx = day_idx + panel['label_rows'].to_numpy(int)
    tr = end_idx < first
    if not tr.any():
        raise ValueError(f'{year}: no mature training rows')
    train_last = cal[day_idx[tr].max()]

    xtr_raw = panel.loc[tr, feat].to_numpy(float)
    norm = NormStats.fit(xtr_raw)
    xtr = norm.transform(xtr_raw)
    xte = norm.transform(score_keys[feat].to_numpy(float))
    ytr = panel.loc[tr, 'label_value'].to_numpy(float)
    dtr = d[tr]
    order = np.argsort(dtr, kind='stable')
    _, counts = np.unique(dtr[order], return_counts=True)
    rel = pd.Series(ytr).groupby(pd.Series(dtr)).rank(pct=True).to_numpy()
    rel = np.minimum((rel*5).astype(int), 4).clip(0)[order]
    ds = lgb.Dataset(xtr[order], label=rel, group=counts)
    p = dict(PARAMS, seed=seed, bagging_seed=seed+1, feature_fraction_seed=seed+2)
    booster = lgb.train(p, ds, num_boost_round=rounds)
    pred = booster.predict(xte)
    if not np.isfinite(pred).all():
        raise ValueError(f'{year}: non-finite scores')
    return pd.DataFrame({'date': score_keys['date'].to_numpy(), 'code': score_keys['code'].to_numpy(),
                         'rank': pred, 'seed': seed, 'year': year,
                         'train_last': train_last, 'train_rows': int(tr.sum()),
                         'max_train_end': cal[end_idx[tr].max()]})
