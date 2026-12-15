"""C：严格配对的年度 R1/R10 MLP 目标对照。"""
from __future__ import annotations

import argparse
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
from config.research import DIAGNOSTIC_YEARS, DIAGNOSTIC_SEEDS, PATH_UNIT
from core.data.calendar import trading_calendar
from core.data.research import feature_columns
from core.eval.fold_archive import file_sha, read_json, write_json
from core.labels.return_path import BAR_COLUMNS, build_return_paths
from core.models.annual_fit import FlatMLP, NEURAL_RECIPE
from core.models.norm import NormStats

OUT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_c_v1'
KEY = ['date', 'code']


def freeze():
    spec = {'id': 'stage_c_v1', 'years': list(DIAGNOSTIC_YEARS), 'seeds': list(DIAGNOSTIC_SEEDS),
            'arms': ['r1', 'r10'], 'model': 'FlatMLP(49,128,64,1), GELU', 'recipe': NEURAL_RECIPE,
            'loss': 'MSE of raw adjusted return/.05; same fixed scale for both arms',
            'common_samples': 'finite R1 and R10; same row mask and normalization',
            'signal_cut': 'test first index - 17; longest endpoint signal+16 strictly before test first',
            'normalization': 'shared training-only NormStats, deterministic 200000-row linspace sample',
            'training_history': '2010 through preceding calendar year, expanding',
            'year_quote_cap': 'each training year end, matching old annual data availability',
            'evaluation': 'full T-close candidates from archived annual R1 universe',
            'stopping': 'fixed 8 epochs, no test-year checkpoint selection',
            'primary': 'r10-r1 R10 Top5 complete-case gross excess, years equal, seeds averaged',
            'direction_gate': '10/13 and 9/11 excluding 2021/22, CI95>0, BH q<.05 (single primary)',
            'blocks': [30, 20, 40], 'bootstrap_reps': 2000,
            'execution': 'unchanged stage_ab_v1 proxy', 'oos_access': False, 'production_change': False}
    files = [Path(__file__), cfg.ROOT/'core/models/annual_fit.py', cfg.ROOT/'core/models/norm.py',
             cfg.ROOT/'core/labels/return_path.py', cfg.META_DIR/'feature_whitelist.csv',
             cfg.CLEAN_DIR/'market_daily.parquet']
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


def run_fold(year, cal, columns, cache, device):
    from core.eval.fold_archive import ARCHIVE
    folder = OUT/str(year)
    folder.mkdir(exist_ok=True)
    names = [f'{a}_s{s}' for a in ('r1', 'r10') for s in DIAGNOSTIC_SEEDS]
    if (folder/'complete.json').exists():
        record = read_json(folder/'complete.json')
        for name, sha in record['files'].items():
            if file_sha(folder/name) != sha:
                raise ValueError('archive corrupted')
        print(f'{year}: all paired models verified', flush=True)
        return
    start = cal.searchsorted(f'{year}-01-01')
    cutoff = cal[start-17]
    latest_endpoint = cal[start-1]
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
    # Verify actual maximum possible diagnostic label endpoint, not merely a nominal purge count.
    indices = cal.get_indexer(train.date)
    if (indices < 0).any() or (cal[indices+16] >= cal[start]).any():
        raise ValueError('training forward endpoint crosses evaluation boundary')
    if train.duplicated(KEY).any():
        raise ValueError('duplicate training keys')
    raw = train[columns].to_numpy(np.float32)
    sampled = raw[np.linspace(0, len(raw)-1, min(200_000, len(raw)), dtype=np.int64)]
    norms = NormStats.fit(sampled)
    universe = pd.read_parquet(ARCHIVE/str(year)/'universe.parquet', columns=KEY)
    if year not in cache:
        cache[year] = load_year(year, cal, columns)
    test = universe.merge(cache[year][[*KEY, *columns]], on=KEY, how='left', validate='one_to_one')
    if len(test) != len(universe):
        raise ValueError('test coverage changed')
    x = norms.transform(raw)
    xt = norms.transform(test[columns].to_numpy(np.float32))
    del raw, sampled
    blocks, offset = [], 0
    for _, annual in train.groupby(train.date.str[:4], sort=False):
        sizes = annual.groupby('date', sort=False).size().to_numpy()
        ends = np.r_[0, sizes.cumsum()]+offset
        blocks.extend(slice(int(ends[i]), int(ends[min(i+8, len(sizes))])) for i in range(0, len(sizes), 8))
        offset += len(annual)
    binding = {'year': year, 'train_cut': str(cutoff), 'max_possible_endpoint': str(latest_endpoint),
               'test_first': str(cal[start]), 'train_rows': len(train), 'test_rows': len(test),
               'protocol_sha256': file_sha(OUT/'protocol.json'), 'sources_sha256': file_sha(OUT/'sources.json')}
    if (folder/'panel.json').exists():
        if read_json(folder/'panel.json')['binding'] != binding:
            raise ValueError('panel binding changed')
    else:
        write_json(folder/'norms.json', norms.to_dict())
        universe.to_parquet(folder/'universe.parquet', index=False)
        write_json(folder/'panel.json', {'binding': binding, 'training_keys_sha256':
                   __import__('hashlib').sha256(pd.util.hash_pandas_object(train[KEY], index=False).values.tobytes()).hexdigest()})
    # GPU holds compact flat inputs, no history bank; 49-column full training pool fits.
    tx = torch.as_tensor(x, device=device)
    target = {a: torch.as_tensor((train[f'r_{h}'].to_numpy(np.float32)/PATH_UNIT), device=device)
              for a, h in (('r1', 1), ('r10', 10))}
    del train, x
    for arm in ('r1', 'r10'):
        for seed in DIAGNOSTIC_SEEDS:
            name = f'{arm}_s{seed}'
            if (folder/f'{name}.json').exists():
                m = read_json(folder/f'{name}.json')
                if m['binding'] != binding:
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
                    err = model(tx[sl])-target[arm][sl]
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
            write_json(folder/f'{name}.json', {'binding': binding, 'loss': history,
                       'files': {f'{name}.{ext}': file_sha(folder/f'{name}.{ext}') for ext in ('pt', 'npy')}})
            del model, opt
    write_json(folder/'complete.json', {'binding': binding,
               'files': {f.name: file_sha(f) for f in folder.iterdir() if f.name != 'complete.json'}})
    del tx, target
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print(f'{year}: paired weights, normalization, candidates and scores sealed', flush=True)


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
    columns = feature_columns()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.preflight:
        for year in args.years:
            f = load_year(year, cal, columns)
            start = cal.searchsorted(f'{year}-01-01')
            print({'year': year, 'rows': len(f), 'R1_R10_common': int((np.isfinite(f.r_1)&np.isfinite(f.r_10)).sum()),
                   'cut': cal[start-17], 'max_endpoint': cal[start-1], 'device': str(device)}, flush=True)
        return
    freeze()
    # Keep a nonblocking process lock for the entire training request.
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
