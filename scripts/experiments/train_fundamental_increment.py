"""I：在 C 的严格样本边界上增加 8 列 T 日已知基本面输入。

仅训练新臂；C 的封存分数与模型不读取权重、不重训、不覆盖。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch import nn

from config import pipeline as cfg
from config.research import DIAGNOSTIC_YEARS, DIAGNOSTIC_SEEDS, FUNDAMENTAL_COLUMNS, PATH_UNIT
from core.data.calendar import trading_calendar
from core.data.research import feature_columns
from core.eval.fold_archive import file_sha, read_json, write_json
from core.labels.return_path import BAR_COLUMNS, build_return_paths
from core.models.annual_fit import FlatMLP
from core.models.norm import NormStats

OUT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_i_fundamental_v1'
CONTROL = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_c_v1'
KEY = ['date', 'code']


def column_set():
    cols = (*feature_columns(), *FUNDAMENTAL_COLUMNS)
    if len(cols) != 57 or len(set(cols)) != 57:
        raise ValueError('基本面实验列数或重复列不符')
    return cols


def freeze(cols):
    spec = {
        'id': 'stage_i_fundamental_v1', 'years': list(DIAGNOSTIC_YEARS), 'seeds': list(DIAGNOSTIC_SEEDS),
        'arms': ['r10f'], 'control': 'stage_c_v1:r10',
        'model': 'FlatMLP(57,128,64,1), GELU',
        'columns': list(cols),
        'columns_sha256': hashlib.sha256('\n'.join(cols).encode()).hexdigest(),
        'fundamental_columns': list(FUNDAMENTAL_COLUMNS),
        'recipe': {'epochs': 8, 'block_days': 8, 'loss': 'mse', 'target_scale': PATH_UNIT,
                   'lr': 0.001, 'weight_decay': 0.0001, 'grad_clip': 5.0,
                   'precision': 'FP32 (TF32 matmul)'},
        'loss': 'MSE of raw adjusted return/.05; identical target scale to C',
        'training_mask': 'finite r1 and r10, identical keys to C panel.json',
        'signal_cut': 'inherited from C panel.json (test first index - 17)',
        'normalization': 'shared training-only NormStats, identical 200000-row linspace indices to C',
        'training_history': '2010 through preceding calendar year, expanding',
        'stopping': 'fixed 8 epochs, no test-year checkpoint selection',
        'primary': 'r10f - C r10 R10 Top5 complete-case gross excess, paired by day and seed',
        'direction_gate': '10/13 and 9/11 excluding 2021/22, CI95>0, BH q<.05 (single primary)',
        'blocks': [30, 20, 40], 'bootstrap_reps': 2000,
        'execution': 'unchanged stage_ab_v1 proxy, diagnostic only',
        'oos_access': False, 'production_change': False,
    }
    files = [Path(__file__), cfg.ROOT/'config/research.py', cfg.ROOT/'core/data/research.py',
             cfg.ROOT/'core/models/annual_fit.py', cfg.ROOT/'core/models/norm.py',
             cfg.ROOT/'core/labels/return_path.py', cfg.META_DIR/'feature_whitelist.csv',
             CONTROL/'protocol.json', CONTROL/'sources.json']
    files += [cfg.FEATURES_DIR/f'features_{y}.parquet' for y in range(2010, 2025)]
    files += [cfg.CLEAN_DIR/f'daily_{y}.parquet' for y in range(2010, 2025)]
    sources = {str(f.relative_to(cfg.ROOT)): file_sha(f) for f in files}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, value in (('protocol', spec), ('sources', sources)):
        path = OUT/f'{name}.json'
        if path.exists() and read_json(path) != value:
            raise ValueError(f'{name} changed, cannot mix folds')
        if not path.exists():
            write_json(path, value)
    return sources


def load_year(year, cal, columns):
    quotes = pd.read_parquet(cfg.CLEAN_DIR/f'daily_{year}.parquet', columns=list(BAR_COLUMNS))
    features = pd.read_parquet(cfg.FEATURES_DIR/f'features_{year}.parquet', columns=[*KEY, *columns])
    labels = build_return_paths(quotes, cal[cal <= f'{year}-12-31'], start=f'{year}-01-01',
                                end=quotes.date.max(), label_end=quotes.date.max(), horizon=15)
    frame = features.merge(labels, on=KEY, how='inner', validate='one_to_one').sort_values(KEY).reset_index(drop=True)
    return frame


def _coverage(frame, columns):
    return {c: round(float(frame[c].notna().mean()), 4) for c in columns}


def run_fold(year, cal, columns, cache, device):
    folder = OUT/str(year)
    control = CONTROL/str(year)
    panel = read_json(control/'panel.json')
    binding = panel['binding']
    if binding['year'] != year:
        raise ValueError('control panel year mismatch')
    folder.mkdir(exist_ok=True)
    names = [f'fund_s{s}' for s in DIAGNOSTIC_SEEDS]
    if (folder/'complete.json').exists():
        record = read_json(folder/'complete.json')
        for name, sha in record['files'].items():
            if file_sha(folder/name) != sha:
                raise ValueError('archive corrupted')
        print(f'{year}: paired fundamental models verified', flush=True)
        return
    cutoff = binding['train_cut']
    frames = []
    for y in range(2010, year):
        if y not in cache:
            cache[y] = load_year(y, cal, columns)
        f = cache[y]
        mask = f.date.le(cutoff) & np.isfinite(f.r_1) & np.isfinite(f.r_10)
        part = f.loc[mask, [*KEY, *columns, 'r_1', 'r_10']]
        if not part.empty:
            frames.append(part)
    train = pd.concat(frames, ignore_index=True)
    indices = cal.get_indexer(train.date)
    first = f'{year}-01-01'
    if (indices < 0).any() or (cal[indices+16] >= cal[cal.searchsorted(first)]).any():
        raise ValueError('training forward endpoint crosses evaluation boundary')
    if train.duplicated(KEY).any() or len(train) != binding['train_rows']:
        raise ValueError('training rows differ from control')
    keys_sha = hashlib.sha256(pd.util.hash_pandas_object(train[KEY], index=False).values.tobytes()).hexdigest()
    if keys_sha != panel['training_keys_sha256']:
        raise ValueError('training keys differ from control')
    universe = pd.read_parquet(control/'universe.parquet', columns=KEY)
    if year not in cache:
        cache[year] = load_year(year, cal, columns)
    test = universe.merge(cache[year][[*KEY, *columns]], on=KEY, how='left', validate='one_to_one')
    if len(test) != len(universe) or len(test) != binding['test_rows']:
        raise ValueError('test coverage differs from control')
    raw = train[columns].to_numpy(np.float32)
    sampled = raw[np.linspace(0, len(raw)-1, min(200_000, len(raw)), dtype=np.int64)]
    norms = NormStats.fit(sampled)
    x = norms.transform(raw)
    xt = norms.transform(test[columns].to_numpy(np.float32))
    del raw, sampled
    blocks, offset = [], 0
    for _, annual in train.groupby(train.date.str[:4], sort=False):
        sizes = annual.groupby('date', sort=False).size().to_numpy()
        ends = np.r_[0, sizes.cumsum()]+offset
        blocks.extend(slice(int(ends[i]), int(ends[min(i+8, len(sizes))])) for i in range(0, len(sizes), 8))
        offset += len(annual)
    local_binding = {
        'year': year, 'control_binding': binding, 'train_rows': len(train), 'test_rows': len(test),
        'control_universe_sha256': file_sha(control/'universe.parquet'),
        'train_keys_sha256': keys_sha,
        'protocol_sha256': file_sha(OUT/'protocol.json'), 'sources_sha256': file_sha(OUT/'sources.json'),
        'coverage_train': _coverage(train, FUNDAMENTAL_COLUMNS),
        'coverage_test': _coverage(test, FUNDAMENTAL_COLUMNS),
    }
    if (folder/'panel.json').exists():
        if read_json(folder/'panel.json') != local_binding:
            raise ValueError('panel binding changed')
    else:
        write_json(folder/'norms.json', norms.to_dict())
        universe.to_parquet(folder/'universe.parquet', index=False)
        write_json(folder/'panel.json', local_binding)
    tx = torch.as_tensor(x, device=device)
    target = torch.as_tensor(train['r_10'].to_numpy(np.float32)/PATH_UNIT, device=device)
    del train, x
    for seed in DIAGNOSTIC_SEEDS:
        name = f'fund_s{seed}'
        if (folder/f'{name}.json').exists():
            m = read_json(folder/f'{name}.json')
            if m['binding'] != local_binding:
                raise ValueError('model binding mismatch')
            for fn, sha in m['files'].items():
                if file_sha(folder/fn) != sha:
                    raise ValueError('model hash mismatch')
            continue
        torch.manual_seed(seed)
        model = FlatMLP(len(columns)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=device.type == 'cuda')
        rng = np.random.default_rng(seed)
        history = []
        for epoch in range(8):
            begin = time.perf_counter()
            model.train()
            total = torch.zeros(2, device=device)
            for idx in rng.permutation(len(blocks)):
                sl = blocks[idx]
                opt.zero_grad(set_to_none=True)
                err = model(tx[sl])-target[sl]
                loss = err.square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5., foreach=True)
                opt.step()
                total += torch.stack((err.square().sum().detach(), torch.tensor(len(err), device=device)))
            mse = float((total[0]/total[1]).item())
            if not np.isfinite(mse):
                raise ValueError('nonfinite loss')
            history.append(mse)
            print(f'{year}/{name} epoch {epoch+1}/8 mse={mse:.6g} {time.perf_counter()-begin:.1f}s', flush=True)
        temp = folder/f'{name}.partial'
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temp)
        os.replace(temp, folder/f'{name}.pt')
        model.eval()
        with torch.inference_mode():
            scores = np.concatenate([model(torch.as_tensor(xt[i:i+65536], device=device)).cpu().numpy()
                                     for i in range(0, len(xt), 65536)])*PATH_UNIT
        if len(scores) != len(test) or not np.isfinite(scores).all():
            raise ValueError('incomplete scores')
        with temp.open('wb') as stream:
            np.save(stream, scores, allow_pickle=False)
        os.replace(temp, folder/f'{name}.npy')
        write_json(folder/f'{name}.json', {'binding': local_binding, 'loss': history,
                   'files': {f'{name}.{ext}': file_sha(folder/f'{name}.{ext}') for ext in ('pt', 'npy')}})
        del model, opt
    write_json(folder/'complete.json', {'binding': local_binding,
               'files': {f.name: file_sha(f) for f in folder.iterdir() if f.name != 'complete.json'}})
    del tx, target
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(f'{year}: fundamental weights, normalization and scores sealed', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', default=DIAGNOSTIC_YEARS, choices=DIAGNOSTIC_YEARS)
    ap.add_argument('--preflight', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    cal = pd.Index(trading_calendar())
    columns = list(column_set())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.preflight:
        for year in args.years:
            control = read_json(CONTROL/str(year)/'panel.json')
            f = load_year(year, cal, columns)
            start = cal.searchsorted(f'{year}-01-01')
            print({'year': year, 'rows': len(f),
                   'R1_R10_common': int((np.isfinite(f.r_1) & np.isfinite(f.r_10)).sum()),
                   'cut': control['binding']['train_cut'], 'device': str(device),
                   'coverage': _coverage(f, FUNDAMENTAL_COLUMNS)}, flush=True)
        return
    freeze(columns)
    with (OUT/'run.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = {}
        for year in sorted(set(args.years)):
            run_fold(year, cal, columns, cache, device)


if __name__ == '__main__':
    main()
