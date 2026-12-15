"""验证低频更新档案并汇总固定轮数配对差；不选epoch、不晋级。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import numpy as np
import pandas as pd
from config import pipeline as cfg
from core.eval.fold_archive import file_sha, write_json

OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/market_frequency_v1'
OLD = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/market_gradient_v1'
METRICS = ['energy_ic', 'r10_ic', 'energy_mse', 'stock_mse', 'market_mse']
ARMS = ['market_every1', 'market_every4']


def main():
    complete = json.loads((OUT/'complete.json').read_text(encoding='utf-8'))
    if not complete.get('complete') or not complete.get('sources_inputs_unchanged'):
        raise ValueError('incomplete experiment')
    frames = []; inputs = {}; checkpoints = 0; replays = []
    for year in (2014, 2018, 2023):
        folder = OUT/str(year); path = folder/'curves.csv'
        frame = pd.read_csv(path)
        expected = pd.MultiIndex.from_product(
            [[year], ARMS, [7, 27], range(17), ['train_recent', 'validation']],
            names=['year', 'arm', 'seed', 'epoch', 'split'])
        actual = pd.MultiIndex.from_frame(frame[list(expected.names)])
        if actual.has_duplicates or len(actual) != len(expected) or len(expected.difference(actual)):
            raise ValueError(f'incomplete curve grid: {year}')
        if not np.isfinite(frame[METRICS].to_numpy()).all() or not frame.days.gt(0).all():
            raise ValueError(f'invalid measurement: {year}')
        for arm in ARMS:
            for seed in (7, 27):
                for epoch in range(17):
                    checkpoint = folder/f'{arm}_s{seed}_e{epoch:02}.pt'
                    manifest = json.loads(checkpoint.with_suffix('.json').read_text(encoding='utf-8'))
                    if file_sha(checkpoint) != manifest['sha']:
                        raise ValueError(f'checkpoint changed: {checkpoint}')
                    checkpoints += 1
        # GPU/BF16跨时运行非逐bit确定；初始参数另作精确核对，曲线容忍微小数值差。
        import torch
        for seed in (7, 27):
            states = [torch.load(folder/f'{arm}_s{seed}_e00.pt', map_location='cpu',
                                 weights_only=False)['state_dict'] for arm in ARMS]
            if states[0].keys() != states[1].keys() or not all(
                    torch.equal(value, states[1][key]) for key, value in states[0].items()):
                raise ValueError(f'initial parameter mismatch: {year}/{seed}')
        zero = frame[frame.epoch.eq(0)].set_index(['arm', 'seed', 'split'])[METRICS]
        if not np.allclose(zero.loc[ARMS[0]].to_numpy(), zero.loc[ARMS[1]].to_numpy(),
                           rtol=0, atol=1e-6):
            raise ValueError(f'epoch0 numerical discrepancy exceeds tolerance: {year}')
        old_path = OLD/str(year)/'curves.csv'
        inputs[str(old_path.relative_to(OUT.parent))] = file_sha(old_path)
        old = pd.read_csv(old_path)
        index = ['year', 'seed', 'epoch', 'split']
        replay = (frame[frame.arm.eq('market_every1')].set_index(index)[METRICS]
                  - old[old.arm.eq('temporal_multi')].set_index(index)[METRICS])
        replays.append(replay)
        inputs[str(path.relative_to(OUT))] = file_sha(path)
        frames.append(frame)
    curves = pd.concat(frames, ignore_index=True)
    index = ['year', 'seed', 'split', 'epoch']
    paired = (curves[curves.arm.eq('market_every4')].set_index(index)[METRICS]
              - curves[curves.arm.eq('market_every1')].set_index(index)[METRICS])
    fold = paired.groupby(['year', 'split', 'epoch']).mean()
    aggregate = fold.groupby(['split', 'epoch']).mean()
    paired.to_csv(OUT/'paired_seed_epoch.csv')
    fold.to_csv(OUT/'paired_fold_epoch.csv')
    aggregate.to_csv(OUT/'paired_epoch_means.csv')
    pd.concat(replays).to_csv(OUT/'control_replay_delta.csv')
    curves.groupby(['year', 'arm', 'split', 'epoch'])[METRICS].mean().to_csv(OUT/'fold_epoch_means.csv')
    write_json(OUT/'summary_binding.json', {
        'source': file_sha(Path(__file__)), 'curves': inputs,
        'verified_checkpoints': checkpoints, 'rows': len(curves),
        'aggregation': 'paired seeds; equal seeds per fold; equal folds',
        'comparison': 'market_every4 minus market_every1; epoch8 main; epoch16 sensitivity',
        'promotion': False,
    })
    print(fold.loc[(slice(None), 'validation', [8, 16]), :].to_string())
    print(aggregate.loc[(slice(None), [8, 16]), :].to_string())
    print('Control replay maximum absolute difference:')
    print(pd.concat(replays).abs().max().to_string())
    print(f'Verified {checkpoints} checkpoints and {len(curves)} rows')


if __name__ == '__main__':
    main()
