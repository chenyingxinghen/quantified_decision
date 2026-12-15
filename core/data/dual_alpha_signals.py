"""三路点时信号：rank + industry + market，剔除反向坍缩的 stage 维。

复用四路档案里已封存的 rank/industry/market 预测器与同一套输入面板；
不加载 stage bundle，不读取未来标签或成交结果。年份放开到行业面板起点。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.data.four_target_scores import (_KEYS, _SEALED, _file_binding, _industry_scores,
                                          _load_bundle, _market_scores, _rank_scores,
                                          _unique_index, development_path)
from core.data.industry import load_industry_map, map_industry
from core.models import artifact

FIRST_YEAR = 2009
LAST_YEAR = 2024
SEEDS = (7, 27)


def build_signals(year: int, seed: int, device: str = 'cuda') -> tuple[pd.DataFrame, dict]:
    if not isinstance(year, (int, np.integer)) or not FIRST_YEAR <= year <= LAST_YEAR:
        raise ValueError(f'year must be {FIRST_YEAR}..{LAST_YEAR}')
    if seed not in SEEDS or device not in ('cpu', 'cuda'):
        raise ValueError('invalid seed or device')
    year, seed = int(year), int(seed)
    roles = ('rank', 'market', 'industry')
    bundles = {role: development_path(artifact.ROOT/model/f"{model}_{seed}_{stamps[seed]}")
               for role, (model, stamps) in _SEALED.items() if role in roles}
    inputs = {name: development_path(p) for name, p in {
        'clean': cfg.CLEAN_DIR/f'daily_{year}.parquet',
        'features': cfg.FEATURES_DIR/f'features_{year}.parquet',
        'factors': cfg.FEATURES_DIR/f'factors_{year}.parquet',
        'market_panel': cfg.MARKET_FEATURE_PANEL,
        'industry_panel': cfg.INDUSTRY_FEATURE_PANEL,
    }.items()}
    base = pd.read_parquet(inputs['clean'], columns=[*_KEYS, 'industry_name', 'ind_asof_date'],
                           filters=[('is_tradable', '==', 1)]).sort_values(_KEYS, ignore_index=True)
    if base.empty or not base['date'].str.startswith(f'{year}-').all():
        raise ValueError(f'{inputs["clean"]}: expected nonempty tradable keys from {year} only')
    keys = _unique_index(base, _KEYS, inputs['clean'])
    days = pd.Index(base['date'].unique())
    # 面板的 industry 列就是 coarse 类。2009–2012 是证监会旧版中文名，
    # _stock_sectors 的申万代码正则提不出来，直接用补好的 coarse 映射对齐。
    sector_map = load_industry_map(scheme='coarse')
    sectors = base['industry_name'].map(lambda x: map_industry(x, sector_map))

    market = _market_scores(inputs['market_panel'], year, base['date'], days,
                            _load_bundle(bundles['market'], seed, 'torch'), device)
    industry, ipanel = _industry_scores(inputs['industry_panel'], year, base['date'], sectors,
                                        _load_bundle(bundles['industry'], seed, 'torch', scheme='coarse'), device)
    rank = _rank_scores(keys, (inputs['features'], inputs['factors']),
                        _load_bundle(bundles['rank'], seed, 'lightgbm', ruler='causal',
                                     label='energy_raw', rounds=300, n_trees=300))
    frame = base[_KEYS].assign(rank=rank, industry=industry, market=market)
    covered = int(frame['industry'].notna().sum())
    meta = {
        'year': year, 'seed': seed, 'device': device,
        'coverage': {'rows': len(frame), 'days': len(days), 'rank_rows': int(np.isfinite(rank).sum()),
                     'industry_panel_rows': ipanel, 'industry_rows': covered,
                     'industry_missing_rows': len(frame)-covered,
                     'market_days': len(days), 'market_rows': int(np.isfinite(market).sum())},
        'roles': list(roles),
        'weights': {role: _file_binding(p/('model.txt' if role == 'rank' else 'model.pt'))
                    for role, p in bundles.items()},
        'norms': {role: _file_binding(p/'norm.json') for role, p in bundles.items()},
        'manifests': {role: _file_binding(p/'manifest.json') for role, p in bundles.items()},
        'inputs': {name: _file_binding(p) for name, p in inputs.items()},
    }
    return frame, meta
