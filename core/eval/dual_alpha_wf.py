"""rank 逐年 walk-forward：只用评价年之前的因果标签训练，给当年打分。

与 artifacts 里那套 rank_gbdt_causal 的区别：那套用 2009–2022 训练、2023/24 验证，
在 2009–2022 上回放属于样本内。这里对每年独立重训，评价年从不进训练。

超参、特征、标签（energy_raw）、lambdarank 分组全部沿用已封存的 rank_gbdt_causal，
不调参；只改年份边界。market/industry 分数仍用封存预测器（它们是独立监督目标，
且输入只用 T 日已知面板，不含 R10 未来标签）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, rank_pool_columns, _read_features, _read_factor_panel
from core.data.research import feature_columns
from core.models.norm import NormStats
from core.eval.dual_alpha import load_signals, score_frame, account_frame, evaluate_weights
from core.eval.four_target_returns import evaluate
from core.eval.fold_archive import read_json

LABELS = cfg.LABELS_CAUSAL_DIR
CONTRACT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_ab_v1/protocol.json'
PARAMS = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [5],
          "lambdarank_truncation_level": 30, "learning_rate": 0.03,
          "num_leaves": 15, "min_data_in_leaf": 200, "feature_fraction": 0.6,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
          "verbose": -1, "num_threads": 0}
EV_COLS = ["date", "code", "event_observed", "is_censored", "event_return_resid", "hold_days", "path_eff"]
PURGE = 10  # 交易日；因果事件最长持有 + buffer，训练标签终点严格早于评价年


def load_label_panel(years: list[int]) -> pd.DataFrame:
    feat = [*feature_columns(), *RANK_EXTRA_COLS]
    base = [c for c in feat if c not in set(RANK_EXTRA_COLS)]
    frames = []
    for y in years:
        f = _read_features(y, base)
        lab = pd.read_parquet(LABELS/f'labels_causal_{y}.parquet', columns=EV_COLS)
        lab['date'] = lab['date'].astype(str)
        lab['code'] = lab['code'].astype(str)
        lab = lab[(lab.event_observed == 1) & (lab.is_censored == 0)]
        ok = ((lab.hold_days.fillna(0) > 0) & np.isfinite(lab.event_return_resid)
              & np.isfinite(lab.path_eff))
        lab['energy_raw'] = np.where(ok, (lab.event_return_resid/lab.hold_days)*lab.path_eff, np.nan)
        lab = lab[np.isfinite(lab.energy_raw)]
        m = f.merge(lab, on=['date', 'code'], how='inner')
        m = m.merge(_read_factor_panel(y, RANK_EXTRA_COLS), on=['date', 'code'], how='inner')
        frames.append(m)
    return pd.concat(frames, ignore_index=True), feat


def wf_scores(year: int, panel: pd.DataFrame, feat: list[str], seed: int,
              rounds: int = 300) -> pd.DataFrame:
    """在事件样本上训练，给该年全部可交易候选打分。"""
    base = [c for c in feat if c not in set(RANK_EXTRA_COLS)]
    # 打分对象：该年全部可交易候选（不是只有事件标签的行）
    clean = pd.read_parquet(cfg.CLEAN_DIR/f'daily_{year}.parquet',
                            columns=['date', 'code', 'is_tradable'])
    clean = clean[clean.is_tradable.eq(1)][['date', 'code']]
    clean['date'] = clean['date'].astype(str)
    feat_year = _read_features(year, base).merge(
        _read_factor_panel(year, RANK_EXTRA_COLS), on=['date', 'code'], how='left')
    score_keys = clean.merge(feat_year, on=['date', 'code'], how='left', validate='one_to_one')

    dates = panel['date'].to_numpy()
    # purge: 训练标签实际终点须严格早于评价年首个信号日
    cal = pd.Index(sorted(set(dates) | set(clean['date'])))
    first = cal.searchsorted(f'{year}-01-01')
    train_last = cal[max(0, first - PURGE - 1)]
    tr = dates <= train_last
    if not tr.any():
        raise ValueError(f'{year}: no training rows before {train_last}')
    xtr_raw = panel.loc[tr, feat].to_numpy(float)
    norm = NormStats.fit(xtr_raw)
    xtr = norm.transform(xtr_raw)
    xte = norm.transform(score_keys[feat].to_numpy(float))
    ytr = panel.loc[tr, 'energy_raw'].to_numpy(float)
    dtr = dates[tr]
    order = np.argsort(dtr, kind='stable')
    _, counts = np.unique(dtr[order], return_counts=True)
    rel = pd.Series(ytr).groupby(pd.Series(dtr)).rank(pct=True).to_numpy()
    rel = np.minimum((rel*5).astype(int), 4).clip(0)[order]
    ds = lgb.Dataset(xtr[order], label=rel, group=counts)
    p = dict(PARAMS, seed=seed, bagging_seed=seed+1, feature_fraction_seed=seed+2)
    booster = lgb.train(p, ds, num_boost_round=rounds)
    pred = booster.predict(xte)
    if not np.isfinite(pred).all():
        raise ValueError(f'{year}: non-finite rank scores')
    return pd.DataFrame({'date': score_keys['date'].to_numpy(), 'code': score_keys['code'].to_numpy(),
                         'rank': pred, 'seed': seed, 'year': year,
                         'train_last': train_last, 'train_rows': int(tr.sum())})
