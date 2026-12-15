"""只读汇总内部成熟度曲线；不选择权重、不作模型晋级。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import numpy as np
import pandas as pd
from config import pipeline as cfg
from core.eval.fold_archive import file_sha, write_json

OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/temporal_maturity_v1'
METRICS = ['energy_ic', 'r10_ic', 'energy_mse', 'stock_mse', 'market_mse']


def main():
    complete = json.loads((OUT/'complete.json').read_text(encoding='utf-8'))
    if not complete.get('complete') or not complete.get('sources_inputs_unchanged'):
        raise ValueError('incomplete experiment')
    frames = []; inputs = {}; checkpoints = 0
    for year in (2014, 2018, 2023):
        folder = OUT/str(year)
        path = folder/'curves.csv'
        frame = pd.read_csv(path)
        expected = pd.MultiIndex.from_product(
            [[year], ['baseline_multi', 'temporal_multi'], [7, 27], range(17),
             ['train_recent', 'validation']],
            names=['year', 'arm', 'seed', 'epoch', 'split'])
        actual = pd.MultiIndex.from_frame(frame[list(expected.names)])
        if actual.has_duplicates or len(actual) != len(expected) or len(expected.difference(actual)):
            raise ValueError(f'incomplete curve grid: {year}')
        if not np.isfinite(frame[METRICS].to_numpy()).all() or not frame.days.gt(0).all():
            raise ValueError(f'nonfinite or empty measurements: {year}')
        for arm in ('baseline_multi', 'temporal_multi'):
            for seed in (7, 27):
                for epoch in range(17):
                    checkpoint = folder/f'{arm}_s{seed}_e{epoch:02}.pt'
                    manifest = json.loads(checkpoint.with_suffix('.json').read_text(encoding='utf-8'))
                    if file_sha(checkpoint) != manifest['sha']:
                        raise ValueError(f'checkpoint changed: {checkpoint}')
                    checkpoints += 1
        inputs[str(path.relative_to(OUT))] = file_sha(path)
        frames.append(frame)
    curves = pd.concat(frames, ignore_index=True)
    # 先双seed等权；跨折再等权，不按验证日数加权。
    means = curves.groupby(['year', 'arm', 'split', 'epoch'])[METRICS].mean()
    aggregate = means.groupby(['arm', 'split', 'epoch']).mean()
    index = ['year', 'arm', 'seed', 'split']
    delta = (curves[curves.epoch.eq(16)].set_index(index)[METRICS]
             - curves[curves.epoch.eq(8)].set_index(index)[METRICS])
    means.to_csv(OUT/'fold_epoch_means.csv')
    aggregate.to_csv(OUT/'epoch_means.csv')
    delta.to_csv(OUT/'delta_16_minus_8.csv')
    write_json(OUT/'summary_binding.json', {
        'source': file_sha(Path(__file__)), 'curves': inputs,
        'verified_checkpoints': checkpoints, 'rows': len(curves),
        'aggregation': 'equal seeds within fold; equal folds',
        'comparison': 'fixed epoch16 minus epoch8; no checkpoint selection or promotion',
    })
    print(aggregate.loc[(slice(None), slice(None), [4, 8, 12, 16]), :].to_string())
    print(f'Verified {checkpoints} checkpoints and {len(curves)} curve rows')


if __name__ == '__main__':
    main()
