"""§35：从封存的逐日评价复算配对结果，不加载行情、不推理、不训练。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from scripts.experiments.return_path_horizon import (
    ARMS, DEST, EPOCHS, PROTOCOL, SEEDS, STEPS, YEARS, source_hashes, summarize,
)
from scripts.experiments.return_path_joint_protocol import KEY, sha256

SPLITS = {'select': 44, 'test': 48}
PREDICTIONS = ['score', *(f'pred_r{i}' for i in range(1, 8))]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked_file(folder, name, entry):
    path = folder / name
    if entry['file'] != name or sha256(path) != entry['sha256']:
        raise ValueError(f'归档文件名或 SHA-256 不符：{path}')
    return path


def score_keys(path, seed, dates):
    scores = pd.read_parquet(path, columns=[*KEY, 'seed', *PREDICTIONS])
    keys = pd.MultiIndex.from_frame(scores[KEY])
    if (not keys.is_unique or scores[KEY].isna().any().any() or not scores['seed'].eq(seed).all()
            or not scores['date'].is_monotonic_increasing or not pd.Index(scores['date'].unique()).equals(dates)
            or keys.levels[1].inferred_type != 'string' or not keys.levels[1].str.fullmatch(r'[0-9]{6}').all()
            or not np.isfinite(scores[PREDICTIONS].to_numpy()).all()):
        raise ValueError(f'分数键、日轴、seed 或七点预测不符：{path}')
    return keys


def read_fold(folder, year, protocol):
    fit, evaluated = (read_json(folder / name) for name in ('fit.json', 'evaluated.json'))
    names = {f'{arm}_s{seed}' for seed in SEEDS for arm in ARMS}
    if (fit['year'] != year or fit['protocol'] != PROTOCOL or fit['source_sha256'] != protocol['source_sha256']
            or {**evaluated, 'models': fit['models']} != fit
            or set(fit['models']) != names or set(evaluated['models']) != names):
        raise ValueError(f'{year} 拟合与评价清单不匹配')
    daily, keys = {}, {}
    for seed in SEEDS:
        pair = []
        for arm in ARMS:
            key = f'{arm}_s{seed}'
            frozen, item = fit['models'][key], evaluated['models'][key]
            if frozen != read_json(folder / f'{key}.json') or any(item[k] != v for k, v in frozen.items()):
                raise ValueError(f'{year}/{key} 的评价不对应锁定模型')
            checked_file(folder, f'{key}.pt', frozen)
            spec = frozen['fit']
            if ((spec['year'], spec['seed'], spec['arm'], spec['epoch'], spec['updates'])
                    != (year, seed, arm, EPOCHS, EPOCHS * STEPS)
                    or spec['normalization_sha256'] != fit['normalization_sha256']):
                raise ValueError(f'{year}/{key} 的训练配方不符')
            pair.append((spec['initial_state_sha256'], spec['schedule_sha256']))
            for split, days in SPLITS.items():
                path = checked_file(folder, f'{key}_{split}_daily.parquet', item[f'{split}_daily'])
                frame = pd.read_parquet(path).set_index('date')
                span = fit['ranges'][split]
                dates = frame.index
                if (len(dates) != days or not dates.is_unique or not dates.is_monotonic_increasing
                        or not dates.str.fullmatch(rf'{year}-[0-9]{{2}}-[0-9]{{2}}').all()
                        or (dates[0], dates[-1]) != (span['start'], span['end']) or frame['wic5'].count() != days - 2):
                    raise ValueError(f'{year}/{key}/{split} 日期或成熟日数不符')
                daily[key, split] = frame
                path = checked_file(folder, f'{key}_{split}.parquet', item[f'{split}_scores'])
                current = score_keys(path, seed, dates)
                if not keys.setdefault(split, current).equals(current):
                    raise ValueError(f'{year}/{split} 同窗的候选不一致')
        if pair[0] != pair[1]:
            raise ValueError(f'{year}/s{seed} 的初始化或日序未配对')
    return daily, {name: len(index) for name, index in keys.items()}


def gate_checks(test):
    cells, paired = test['cells'], test['paired_seed_mean_within_fold']
    return {
        'wic5_delta_positive_in_all_cells': all(c['wic5']['delta'] > 0 for c in cells),
        'wic5_delta_ci_lower_positive': paired['wic5']['ci95'][0] > 0,
        'pooled_net_active5_delta_positive': paired['net_active5']['mean_delta'] > 0,
        'net_active5_delta_positive_in_each_fold': all(f['mean_delta'] > 0 for f in paired['net_active5']['folds']),
        'r1_wic5_positive_in_all_cells': all(c['wic5']['r1'] > 0 for c in cells),
        'r1_net_active5_positive_in_all_cells': all(c['net_active5']['r1'] > 0 for c in cells),
    }


def report():
    root = DEST / 'attempt02'
    complete, summary, protocol, locked = (read_json(root / name) for name in
                                          ('complete.json', 'summary.json', 'protocol.json', 'locked.json'))
    recipe = {'protocol': PROTOCOL, 'years': list(YEARS), 'seeds': list(SEEDS), 'arms': list(ARMS),
              'epochs': EPOCHS, 'steps_per_epoch': STEPS, 'updates_total': 8832,
              'lr': .001, 'weight_decay': .0001, 'clip': 1., 'path_weight': .2, 'bins': 20,
              'pairs': 8192, 'costs': [.0008, .0013], 'source_sha256': source_hashes()}
    if (sha256(root / 'summary.json') != complete['summary_sha256'] or summary['protocol'] != PROTOCOL
            or any(protocol.get(k) != v for k, v in recipe.items())):
        raise ValueError('摘要 SHA-256、协议或复算源码不匹配')
    fits = {str(y): sha256(root / f'wf{y}/fit.json') for y in YEARS}
    if locked != {'fits': fits, 'models': len(YEARS) * len(SEEDS) * len(ARMS), 'scoring_started_after_all_locks': True}:
        raise ValueError('锁定清单与拟合文件不匹配')
    daily, rows = {}, {}
    for year in YEARS:
        daily[year], rows[year] = read_fold(root / f'wf{year}', year, protocol)
    fresh = summarize(daily)
    if any(fresh[k] != summary[k] for k in fresh):
        raise ValueError('逐日复算与封存的格均、区间或判定不一致')
    checks = gate_checks(fresh['test'])
    if all(checks.values()) != fresh['decision']['gate_pass']:
        raise ValueError('逐条门槛与封存判定不一致')
    return {'summary_sha256': complete['summary_sha256'], 'models': locked['models'], 'candidate_rows': rows,
            'test': {k: fresh['test']['paired_seed_mean_within_fold'][k] for k in ('wic5', 'net_active5')},
            'test_cells': [{k: cell[k] for k in ('year', 'seed', 'wic5', 'net_active5')} for cell in fresh['test']['cells']],
            'gate_checks': checks, 'decision': fresh['decision']}


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(report(), ensure_ascii=False, indent=2, allow_nan=False))
