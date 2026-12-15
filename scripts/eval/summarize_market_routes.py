"""Read sealed market ablations; report fixed-epoch paired effects outside training archives."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from config import pipeline as cfg
from core.eval.fold_archive import file_sha, read_json, write_json

BASE = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha'
YEARS = (2014, 2018, 2023)
SEEDS = (7, 27)
METRICS = ['energy_ic', 'r10_ic', 'market_mse', 'stock_mse', 'energy_mse']
INDEX = ['year', 'seed', 'split', 'epoch']
GROUPS = {'interaction': ['joint','detached','bounded'],
          'routes': ['joint','stock_only','market_only','fixed'], 'capacity': ['small']}
COMPARISONS = {'interaction': [('detached','joint'), ('bounded','detached')],
               'routes': [('market_only','joint'), ('market_only','fixed'),
                          ('stock_only','fixed'), ('joint','stock_only')],
               'capacity': [('small','market_only')]}


def check_year(folder, year, arms, sources, inputs, initial):
    path = folder/str(year)
    for name in ['curves.csv', 'norms.json', 'validation_universe.parquet', 'label_audit.json']:
        inputs[str((path/name).relative_to(BASE))] = file_sha(path/name)
    data = pd.read_csv(path/'curves.csv')
    grid = pd.MultiIndex.from_product([[year], arms, SEEDS, range(17), ['train_recent','validation']],
                                      names=['year','arm','seed','epoch','split'])
    actual = data.set_index(grid.names).index
    days = data.split.map({'train_recent': 32, 'validation': {2014:243, 2018:241, 2023:240}[year]})
    if (len(actual) != len(grid) or len(grid.difference(actual)) or not data.days.eq(days).all()
            or not np.isfinite(data[METRICS]).all().all() or any(path.glob('*.partial'))):
        raise ValueError(f'invalid measurements: {path}')
    if len(list(path.glob('*.pt'))) != len(grid)//2:
        raise ValueError(f'checkpoint count: {path}')
    for arm in arms:
        for seed in SEEDS:
            for epoch in range(17):
                ck = path/f'{arm}_s{seed}_e{epoch:02}.pt'
                manifest = read_json(ck.with_suffix('.json'))
                digest = file_sha(ck)
                if manifest['sha'] != digest or manifest.get('epoch', epoch) != epoch:
                    raise ValueError(ck)
                inputs[str(ck.relative_to(BASE))] = digest
                if epoch:
                    continue
                saved = torch.load(ck, map_location='cpu', weights_only=False)
                if (saved['arm'], saved['epoch'], saved['seed'], saved['sources']) != (arm, 0, seed, sources):
                    raise ValueError(f'initial binding: {ck}')
                state = saved['state_dict']
                control = initial.setdefault((year,seed),state)
                exclude = ('market.', 'market_read.', 'market_path.', 'context_market.') if arm=='small' else ()
                if control.keys() != state.keys() or any(not torch.equal(v, state[k])
                        for k,v in control.items() if not k.startswith(exclude)):
                    raise ValueError(f'unpaired initialization: {ck}')
    return data


def load(stage):
    root = BASE/('market_interaction_v1' if stage=='interaction' else 'market_routes_v1')
    inputs = {'binding': file_sha(root/'binding.json')}
    if stage != 'routes' or (root/'complete.json').exists():
        flags = read_json(root/'complete.json')
        if not flags.get('complete') or not flags.get('sources_inputs_unchanged'):
            raise ValueError(flags)
        inputs['completion'] = file_sha(root/'complete.json')
    binding = read_json(root/'binding.json')
    if (binding.get('years', binding.get('validation_years')) != list(YEARS) or
            binding['seeds'] != list(SEEDS) or binding['epochs'] != 16):
        raise ValueError('unexpected evaluation scope')
    initial = {}; frames = []; verified = {}
    for part in (['routes','capacity'] if stage=='capacity' else [stage]):
        folder = root if part=='interaction' else root/part
        arms = GROUPS[part]
        verified[part] = len(arms)*len(YEARS)*len(SEEDS)*17
        if part!='interaction':
            if read_json(folder/'verified.json')['count'] != verified[part]:
                raise ValueError(folder)
            inputs[part] = file_sha(folder/'verified.json')
        for year in YEARS:
            if part=='capacity':
                for name in ['norms.json','validation_universe.parquet','label_audit.json']:
                    if file_sha(folder/str(year)/name) != file_sha(root/'routes'/str(year)/name):
                        raise ValueError(f'capacity mismatch: {year}/{name}')
            frames.append(check_year(folder, year, arms, binding['sources'], inputs, initial))
    return pd.concat(frames,ignore_index=True), inputs, verified


def summarize(data, stage):
    arms = {arm: df.set_index(INDEX)[METRICS].sort_index() for arm, df in data.groupby('arm')}
    paired = pd.concat({f'{a}-{b}': arms[a]-arms[b] for a,b in COMPARISONS[stage]}, names=['comparison'])
    fold = paired.groupby(['comparison','year','split','epoch']).mean()
    mean = fold.groupby(['comparison','split','epoch']).mean()
    positive = paired.gt(0).groupby(['comparison','split','epoch']).sum()
    levels = data.groupby(['arm','split','epoch'])[METRICS].mean()
    drift = levels.xs(16,level='epoch')-levels.xs(8,level='epoch')
    return dict(pairs=paired, folds=fold, means=mean, positive=positive, levels=levels, drift=drift)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=GROUPS)
    parser.add_argument('--save',action='store_true')
    args = parser.parse_args()
    data, inputs, verified = load(args.stage)
    tables = summarize(data,args.stage)
    if args.save:
        out = BASE/f'market_{args.stage}_paired_v1'
        out.mkdir()
        for name, table in tables.items():
            table.to_csv(out/f'{name}.csv')
        write_json(out/'binding.json',dict(source=file_sha(Path(__file__)), inputs=inputs,
                   verified=verified, rows=len(data), main=8, sensitivity=16, promotion=False,
                   aggregation='paired within year and seed; equal seeds and years',
                   outputs={p.name:file_sha(p) for p in out.glob('*.csv')}))
    print(verified, len(data), 'rows')
    for key in ['means','positive','folds']:
        df = tables[key].reset_index()
        print(df.query('split=="validation" and epoch in [8,16]').drop(columns=['split','energy_mse']).to_string(index=False))
    print(tables['drift'][['market_mse','stock_mse']].to_string())


if __name__ == '__main__':
    main()
