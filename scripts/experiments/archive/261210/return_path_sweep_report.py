"""§39 只读复评：核验归档，以全候选分数和同段标签重算日指标、同时区间及门槛。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from scripts.experiments.return_path_joint_protocol import KEY, sha256
from scripts.experiments.return_path_sweep import verify_lock
from scripts.experiments.return_path_sweep_data import DEST, HORIZONS, PROTOCOL, SEEDS, YEARS, series
from scripts.experiments.return_path_sweep_stats import decision, summarize


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def expected_files():
    names = set()
    for year in YEARS:
        for split in ('select', 'test'):
            folder = f'wf{year}/'
            names.add(folder + f'{split}_truth.parquet')
            for seed in SEEDS:
                for h in HORIZONS:
                    prefix = folder + f'r{h}_s{seed}_{split}'
                    names.update((prefix + '.parquet', prefix + '_daily.parquet'))
    return names


def aligned_window(table, span):
    keys = table[KEY]
    ix = pd.MultiIndex.from_frame(keys)
    dates = pd.Index(keys['date'].unique(), name='date')
    if (not ix.is_unique or not ix.is_monotonic_increasing or keys.isna().any().any()
            or not keys['code'].str.fullmatch(r'[0-9]{6}').all() or len(dates) != span['days']
            or (dates[0], dates[-1]) != (span['start'], span['end'])):
        raise ValueError('归档标签候选、代码或日轴不符')
    sizes = keys.groupby('date', sort=False).size().to_numpy()
    if sizes.min() < 5:
        raise ValueError('归档候选不足五只')
    edges = np.r_[0, sizes.cumsum()]
    raw = SimpleNamespace(keys=keys, dates=dates, parts=[slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)])
    truth = table[[f'r{k}' for k in range(1, 8)]].to_numpy(dtype=float)
    for k in range(1, 8):
        if np.isinf(truth[:, k-1]).any() or np.isfinite(truth[edges[-k-2]:, k-1]).any():
            raise ValueError('归档标签非有限异常或超出段末成熟日')
    return raw, truth


def seed_stability(raw, left, right):
    """同一监督、只换 seed 的描述性对照；不参与冻结判定。"""
    overlaps, correlations = [], []
    for part in raw.parts:
        a, b = left[part], right[part]
        top_a, top_b = (np.argsort(-x, kind='stable')[:5] for x in (a, b))
        overlaps.append(len(set(top_a) & set(top_b)) / 5)
        corr = pd.Series(a).rank().corr(pd.Series(b).rank())
        if np.isfinite(corr):
            correlations.append(corr)
    return {'days': len(overlaps), 'mean_top5_overlap': float(np.mean(overlaps)),
            'rank_days': len(correlations), 'mean_score_rho': float(np.mean(correlations)) if correlations else None}


def report(root=DEST):
    top = ('protocol.json', 'pilot.json', 'locked.json', 'scores.json', 'summary.json')
    if read(root / 'complete.json') != {name: sha256(root / name) for name in top}:
        raise ValueError('完成清单或摘要指纹不一致')
    protocol, saved, files = (read(root / name) for name in ('protocol.json', 'summary.json', 'scores.json'))
    models = verify_lock(root)
    if (protocol['protocol'] != PROTOCOL or saved['protocol'] != PROTOCOL or protocol['horizons'] != list(HORIZONS)
            or protocol['years'] != list(YEARS) or protocol['seeds'] != list(SEEDS) or protocol['updates'] != 17664
            or set(files) != expected_files()):
        raise ValueError('归档协议或分数/标签文件集合不符')
    for name, digest in files.items():
        if sha256(root / name) != digest:
            raise ValueError(f'分数/标签/逐日文件 SHA-256 不符：{name}')
    for items in models.values():
        if any(a['fit']['protocol_sha256'] != sha256(root / 'protocol.json') for a in items.values()):
            raise ValueError('拟合与协议不匹配')
    rows, outputs, stability = {}, {}, {}
    for split in ('select', 'test'):
        daily = {}
        for year in YEARS:
            folder = root / f'wf{year}'
            raw, truth = aligned_window(pd.read_parquet(folder / f'{split}_truth.parquet'),
                                        protocol['ranges'][str(year)][split])
            rows[f'{year}/{split}'] = len(truth)
            daily[year] = {}
            first_seed = {}
            if split == 'test':
                stability[str(year)] = {}
            for seed in SEEDS:
                for h in (7, 1, 3, 5):
                    prefix = f'r{h}_s{seed}_{split}'
                    table = pd.read_parquet(folder / f'{prefix}.parquet')
                    if (not table[KEY].equals(raw.keys) or not table['seed'].eq(seed).all()
                            or not np.isfinite(table[['score', *(f'pred_r{k}' for k in range(1, 8))]].to_numpy()).all()):
                        raise ValueError(f'{prefix} 候选、seed 或预测不一致')
                    scores = table['score'].to_numpy()
                    if split == 'test':
                        if seed == SEEDS[0]:
                            first_seed[h] = scores.copy()
                        else:
                            stability[str(year)][str(h)] = seed_stability(raw, first_seed.pop(h), scores)
                    if h == 7:
                        baseline = scores
                    fresh = series(raw, truth, scores, baseline)
                    archived = pd.read_parquet(folder / f'{prefix}_daily.parquet').set_index('date')
                    pd.testing.assert_frame_equal(fresh, archived, check_exact=True)
                    daily[year][seed, h] = fresh
        outputs[split] = summarize(daily)
        if outputs[split] != saved[split]:
            raise ValueError(f'{split} 的格均、区间或共同日期数与封存不符')
    verdict = decision(outputs['test'])
    if verdict != saved['decision']:
        raise ValueError('复算门槛不符')
    return {'summary_sha256': sha256(root / 'summary.json'), 'models': sum(map(len, models.values())),
            'updates': protocol['updates'], 'candidate_rows': rows, 'decision': verdict,
            'test_cross_seed_description': stability,
            'test': {k: outputs['test']['metrics'][k] for k in ('wic5', 'excess5', 'net_active', 'top5_overlap')}}


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(report(), ensure_ascii=False, indent=2, allow_nan=False))
