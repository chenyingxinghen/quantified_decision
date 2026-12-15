"""核对 C 的训练键、可观察标签总体与同日排序不敏感的平方误差。只读开发数据。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS, DIAGNOSTIC_TRAIN_START, DIAGNOSTIC_YEARS, KEY
from core.data.research import dev_file
from core.eval.fold_archive import file_sha, read_json
from core.labels.return_path import BAR_COLUMNS, build_return_paths

C = dev_file(cfg.ACTIVE_DATA_DIR / 'experiments/trend_execution_alignment/stage_c_v1')


def error_sums(date, prediction, outcome):
    valid = np.isfinite(outcome)
    error = pd.Series(prediction[valid] - outcome[valid], dtype='float64')
    daily_mean = error.groupby(date.to_numpy()[valid], sort=False).transform('mean')
    total = float(error.pow(2).sum())
    level = float(daily_mean.pow(2).sum())
    within = float((error - daily_mean).pow(2).sum())
    if not np.isclose(total, level + within, atol=1e-12, rtol=1e-12):
        raise ValueError('day-level and within-day errors do not reconcile')
    return total, level


def verify(path, digest):
    if file_sha(path) != digest:
        raise ValueError(f'archive/source mismatch: {path}')


def audit():
    last = DIAGNOSTIC_YEARS[-1]
    if last != 2024:
        raise ValueError('audit only covers the archived development period')
    sources = {Path(k).as_posix(): v for k, v in read_json(C/'sources.json').items()}
    protocol_sha, sources_sha = file_sha(C/'protocol.json'), file_sha(C/'sources.json')
    for name in ('scripts/experiments/align_supervision.py', 'core/labels/return_path.py'):
        verify(cfg.ROOT/name, sources[name])
    market = dev_file(cfg.CLEAN_DIR/'market_daily.parquet')
    verify(market, sources[market.relative_to(cfg.ROOT).as_posix()])
    calendar = pd.Index(pd.read_parquet(market, columns=['date'], filters=[('date', '<=', '2024-12-31')]).date.sort_values())
    panel = read_json(C/str(last)/'panel.json')
    cutoff = panel['binding']['train_cut']
    key_hash = hashlib.sha256()
    result = {'train': {}, 'evaluation': {}}
    for year in range(DIAGNOSTIC_TRAIN_START, last + 1):
        quote = dev_file(cfg.CLEAN_DIR/f'daily_{year}.parquet')
        verify(quote, sources[quote.relative_to(cfg.ROOT).as_posix()])
        bars = pd.read_parquet(quote, columns=list(BAR_COLUMNS))
        axis = calendar[(calendar >= f'{year}-01-01') & (calendar <= f'{year}-12-31')]
        if not pd.Index(bars.date.unique()).sort_values().equals(axis):
            raise ValueError(f'{year}: quote calendar changed')
        kwargs = dict(start=axis[0], end=axis[-1], label_end=axis[-1], terminal_only=True)
        labels = build_return_paths(bars, axis, horizon=10, **kwargs)
        r1 = build_return_paths(bars, axis, horizon=1, **kwargs)
        if not r1[KEY].equals(labels[KEY]):
            raise ValueError(f'{year}: horizon changed T candidate keys')
        labels['r_1'] = r1.r_1
        if year < last:
            feats = dev_file(cfg.FEATURES_DIR/f'features_{year}.parquet')
            verify(feats, sources[feats.relative_to(cfg.ROOT).as_posix()])
            rows = pd.read_parquet(feats, columns=KEY).merge(labels, on=KEY, validate='one_to_one')
            rows = rows.loc[rows.date.le(cutoff) & np.isfinite(rows.r_10)].sort_values(KEY)
            common = rows.loc[np.isfinite(rows.r_1), KEY]
            key_hash.update(pd.util.hash_pandas_object(common, index=False).values.tobytes())
            result['train'][year] = {'finite_r10': len(rows), 'finite_both': len(common)}
        if year not in DIAGNOSTIC_YEARS:
            continue
        folder = C/str(year)
        manifest = read_json(folder/'complete.json')
        if manifest['binding']['protocol_sha256'] != protocol_sha or manifest['binding']['sources_sha256'] != sources_sha:
            raise ValueError(f'{year}: C binding mismatch')
        for name in ('universe.parquet', 'panel.json', *(f'r10_s{s}.npy' for s in DIAGNOSTIC_SEEDS)):
            verify(folder/name, manifest['files'][name])
        universe = pd.read_parquet(folder/'universe.parquet', columns=KEY)
        observed = universe.merge(labels, on=KEY, how='left', validate='one_to_one', indicator=True)
        if not observed._merge.eq('both').all() or not universe.equals(observed[KEY]):
            raise ValueError(f'{year}: cannot match C scores to T candidates')
        idx = axis.get_indexer(observed.date)
        mature = idx + 11 < len(axis)
        y = observed.r_10.to_numpy(dtype='float64')
        if (idx < 0).any() or np.isfinite(y[~mature]).any():
            raise ValueError(f'{year}: R10 crosses quote cap')
        entry = observed.entry_observed.to_numpy(bool)
        record = {'scored': len(observed), 'immature': int((~mature).sum()),
                  'no_entry_quote_when_mature': int((mature & ~entry).sum()),
                  'no_due_return_with_entry_when_mature': int((mature & entry & ~np.isfinite(y)).sum()),
                  'finite_r10': int(np.isfinite(y).sum())}
        if sum(value for key, value in record.items() if key != 'scored') != record['scored']:
            raise ValueError('R10 support partition does not reconcile')
        for seed in DIAGNOSTIC_SEEDS:
            score = np.load(folder/f'r10_s{seed}.npy', allow_pickle=False)
            if score.shape != y.shape or not np.isfinite(score).all():
                raise ValueError(f'{year}: score coverage changed')
            record[f'sse_{seed}'], record[f'day_level_sse_{seed}'] = error_sums(observed.date, score, y)
        result['evaluation'][year] = record
    if (key_hash.hexdigest() != panel['training_keys_sha256'] or
            sum(r['finite_both'] for r in result['train'].values()) != panel['binding']['train_rows']):
        raise ValueError('final fold training keys do not match C')
    result.update(final_train_keys_sha256=key_hash.hexdigest(), protocol_sha256=protocol_sha, sources_sha256=sources_sha)
    return result


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, indent=2, allow_nan=False))
