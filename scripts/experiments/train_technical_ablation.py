"""D：配对的年度 R10 技术输入消融，封存后再评价。"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch import nn

from config import pipeline as cfg
from config.research import (DIAGNOSTIC_BATCH_DAYS, DIAGNOSTIC_EPOCHS, DIAGNOSTIC_REUSED_YEARS,
                             DIAGNOSTIC_SEEDS, DIAGNOSTIC_TRAIN_START, DIAGNOSTIC_YEARS, KEY,
                             NORM_ROWS, PATH_UNIT)
from core.data.calendar import trading_calendar
from core.data.research import dev_file
from core.data.technical_expression import CHANNELS, LOOKBACK, STATES, TECHNICAL, expression_panels
from core.eval.fold_archive import file_sha, read_json, write_json
from core.models.annual_fit import NEURAL_RECIPE
from core.models.norm import NormStats
from core.models.technical_ablation import ARMS, PATCH, PATCH_WIDTH, new_ablation_model, parameter_counts

ROOT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment'
OUT = ROOT/'stage_d_v1'
REFERENCE = ROOT/'stage_c_v1'
PILOT = ROOT/'stage_d_preflight_v5'
COMPARISONS = (('D1', 'D0'), ('D1', 'D2'))
NAMES = tuple(f'{arm}_s{s}' for arm in ARMS for s in DIAGNOSTIC_SEEDS)


@dataclass(frozen=True)
class Block:
    rows: slice
    first: np.ndarray
    last: np.ndarray
    stock: np.ndarray
    offset: np.ndarray


@dataclass
class AnnualData:
    keys: pd.DataFrame
    values: np.ndarray
    r10: np.ndarray
    common: np.ndarray
    days: np.ndarray
    slots: np.ndarray
    codes: np.ndarray
    bank: torch.Tensor

    @classmethod
    def from_panel(cls, panel, device):
        f = panel.frame
        x = f[[*TECHNICAL, *STATES]].to_numpy(dtype=np.float32, copy=True)
        x[~np.isfinite(x)] = np.nan
        bank = torch.as_tensor(panel.bank, device=device)
        return cls(f[KEY], x, f.r_10.to_numpy(np.float32), np.isfinite(f.r_1) & np.isfinite(f.r_10),
                   panel.date_index, panel.indices, pd.factorize(f.code)[0], bank)

    def blocks(self, rows, first_day):
        labels = (self.days[rows] - first_day) // DIAGNOSTIC_BATCH_DAYS
        edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(rows)]
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            sl = slice(int(a), int(b))
            take = rows[sl]
            _, index = np.unique(self.codes[take], return_inverse=True)
            slots = self.slots[take]
            first = np.full(index.max() + 1, np.iinfo(slots.dtype).max, dtype=slots.dtype)
            last = np.zeros_like(first)
            np.minimum.at(first, index, slots)
            np.maximum.at(last, index, slots)
            offset = slots - first[index]
            if last.max() >= len(self.bank) or offset.max() >= DIAGNOSTIC_BATCH_DAYS:
                raise ValueError('quote blocks must span at most eight market days')
            yield Block(sl, first, last, index, offset)


@dataclass
class Split:
    bank: torch.Tensor
    x: np.ndarray
    y: np.ndarray
    blocks: list[Block]

    def inputs(self, block, arm):
        device = self.bank.device
        x = torch.as_tensor(self.x[block.rows], device=device)
        technical, state = x[:, :len(TECHNICAL)], x[:, len(TECHNICAL):]
        if arm == 'D2':
            return technical, state
        first = torch.as_tensor(block.first, device=device)
        last = torch.as_tensor(block.last, device=device)
        period = torch.arange(1 - LOOKBACK, DIAGNOSTIC_BATCH_DAYS, device=device, dtype=first.dtype)
        indices = torch.minimum(first[:, None] + period, last[:, None])
        bars = self.bank.index_select(0, indices.flatten()).view(*indices.shape, -1)
        return technical, state, bars, torch.as_tensor(block.stock, device=device), torch.as_tensor(block.offset, device=device)


def split(data, rows, first_day, norms):
    return Split(data.bank, norms.transform(data.values[rows]), data.r10[rows] / PATH_UNIT,
                 list(data.blocks(rows, first_day)))


def optimizer_for(model, device):
    return torch.optim.AdamW(model.parameters(), lr=NEURAL_RECIPE['lr'],
                             weight_decay=NEURAL_RECIPE['weight_decay'], fused=device.type == 'cuda')


def train_step(model, x, block, optimizer):
    device = x.bank.device
    target = torch.as_tensor(x.y[block.rows], device=device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        score = model(*x.inputs(block, model.arm))
    loss = (score.float() - target).square().mean()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), NEURAL_RECIPE['grad_clip'], foreach=True)
    optimizer.step()
    return loss.detach()


@torch.inference_mode()
def predict(model, x):
    model.eval()
    return np.concatenate([model(*x.inputs(b, model.arm)).cpu().numpy() for b in x.blocks]) * PATH_UNIT


def fit(model, seed, train, log):
    model.train()
    opt = optimizer_for(model, train[0].bank.device)
    work = [(x, b) for x in train for b in x.blocks]
    n = sum(len(x.y) for x in train)
    rng = np.random.default_rng(seed)
    losses = []
    for epoch in range(DIAGNOSTIC_EPOCHS):
        start = time.perf_counter()
        total = torch.zeros((), device=train[0].bank.device)
        for i in rng.permutation(len(work)):
            x, b = work[i]
            total += train_step(model, x, b, opt) * (b.rows.stop - b.rows.start)
        mse = float(total.item() / n)
        if not np.isfinite(mse):
            raise ValueError('nonfinite training loss')
        losses.append(mse)
        log(f'epoch {epoch+1}/{DIAGNOSTIC_EPOCHS} mse={mse:.6g} {time.perf_counter()-start:.1f}s')
    return losses


def fit_norms(pools):
    edges = np.r_[0, np.cumsum([len(rows) for _, rows in pools])]
    ids = np.linspace(0, edges[-1]-1, min(NORM_ROWS, edges[-1]), dtype=np.int64)
    raw = np.concatenate([d.values[r[ids[(ids >= a) & (ids < b)] - a]]
                          for (d, r), a, b in zip(pools, edges[:-1], edges[1:], strict=True)])
    if not np.isfinite(raw).any(axis=0).all():
        raise ValueError('feature without finite training observations')
    return NormStats.fit(raw)


def initialize():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def first_day(cal, year):
    return int(cal.searchsorted(f'{year}-01-01'))


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def pilot(cal, device):
    path = dev_file(PILOT/'throughput.json')
    if path.exists():
        raise FileExistsError(path)
    evidence = {'device': str(device), 'sources': fingerprints(sources()), 'years': {}}
    for year, panel in expression_panels((2012, 2024), cal):
        d = AnnualData.from_panel(panel, device)
        train_rows = np.flatnonzero(d.common)
        norms = fit_norms([(d, train_rows)])
        train = split(d, train_rows, first_day(cal, year), norms)
        train.y[:] = .1
        test = split(d, np.arange(len(d.keys)), first_day(cal, year), norms)
        sample = [train.blocks[i] for i in np.linspace(0, len(train.blocks)-1, 16, dtype=int)]
        result = {}
        for arm in ARMS:
            m = new_ablation_model(arm, 7).to(device)
            opt = optimizer_for(m, device)
            initial = train_step(m, train, sample[0], opt)
            synchronize(device)
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            loss = torch.stack([train_step(m, train, b, opt) for b in sample])
            synchronize(device)
            step_seconds = time.perf_counter() - start
            start = time.perf_counter()
            scores = predict(m, test)
            predict_seconds = time.perf_counter() - start
            if not torch.isfinite(initial).item() or not torch.isfinite(loss).all().item() or not np.isfinite(scores).all():
                raise ValueError('pilot returned nonfinite values')
            result[arm] = {'parameters': parameter_counts(m), 'train_seconds': step_seconds,
                           'train_blocks': len(sample), 'train_rows': sum(b.rows.stop-b.rows.start for b in sample),
                           'inference_rows': len(scores), 'inference_seconds': predict_seconds,
                           'peak_cuda_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0}
            print(f'pilot {year} {arm}: {result[arm]}', flush=True)
            del m, opt, scores
        evidence['years'][str(year)] = result
        del d, train, test, panel
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, evidence)


def sources():
    paths = [Path(__file__).resolve(), *(cfg.ROOT / file for file in (
        'config/pipeline.py', 'config/research.py', 'core/data/calendar.py', 'core/data/technical_expression.py',
        'core/models/technical_ablation.py', 'core/models/annual_fit.py', 'core/models/norm.py',
        'core/labels/return_path.py', 'core/eval/trend_alignment.py', 'core/eval/model_diagnostics.py',
        'scripts/eval/evaluate_technical_ablation.py'))]
    paths += [dev_file(p) for p in (cfg.CLEAN_DIR/'market_daily.parquet', ROOT/'stage_ab_v1/protocol.json',
                                  REFERENCE/'protocol.json', REFERENCE/'sources.json')]
    paths += [dev_file(cfg.CLEAN_DIR/f'daily_{y}.parquet') for y in range(2009, 2025)]
    paths += [dev_file(cfg.FEATURES_DIR/f'features_{y}.parquet') for y in range(DIAGNOSTIC_TRAIN_START, 2025)]
    paths += [dev_file(REFERENCE/str(y)/n) for y in DIAGNOSTIC_YEARS
              for n in ('complete.json', 'panel.json', 'universe.parquet')]
    return paths


def fingerprints(paths):
    return {p.relative_to(cfg.ROOT).as_posix(): file_sha(p) for p in paths}


def freeze(device):
    stamp = fingerprints(sources())
    coverage = PILOT/'coverage.json'
    throughput = PILOT/'throughput.json'
    if read_json(throughput)['sources'] != stamp:
        raise ValueError('throughput pilot must use the exact registered inputs and source')
    audit = read_json(coverage)
    for p, sha in audit['sources'].items():
        if file_sha(cfg.ROOT/p) != sha:
            raise ValueError('coverage audit has a different data implementation')
    for year in ('2012', '2024'):
        columns = audit[year]['all_33_feature_reconstruction']
        if set(columns) != set(TECHNICAL) or not audit[year]['path_finite'] or any(
                v['finite_mask_mismatch_rows'] or v['numeric_outside_tolerance_rows'] or not v['valid_rows']
                for v in columns.values()):
            raise ValueError(f'{year}: D reconstruction gate not passed')
    stamp.update(fingerprints([coverage, throughput]))
    protocol = {
        'id': OUT.name, 'years': list(DIAGNOSTIC_YEARS), 'seeds': list(DIAGNOSTIC_SEEDS), 'arms': list(ARMS),
        'parameters': {a: parameter_counts(new_ablation_model(a, 7)) for a in ARMS},
        'path': {'rows': LOOKBACK, 'channels': list(CHANNELS), 'patch_rows': PATCH, 'patch_width': PATCH_WIDTH},
        'snapshots': list(TECHNICAL), 'shared_states': list(STATES),
        'skew20': 'local centered unbiased skew, min 16 non-suspended returns; no rolling numeric state',
        'recipe': NEURAL_RECIPE | {'precision': 'CUDA BF16 autocast, FP32 scoring with high matmul precision'},
        'device': str(device), 'torch_version': torch.__version__, 'pandas_version': pd.__version__,
        'train': '2010 onward, exact C common R1/R10 keys, R10 MSE only, annual price cap and T+16 before evaluation',
        'test': 'exact archived C candidate keys in archived row order, including unobservable forward returns',
        'normalization': f'training-only NormStats, same {NORM_ROWS} equally spaced rows across arms',
        'primary': 'D1-D0 R10 Top5 same-day pool excess (pre-cost, complete-case, no replacement)',
        'secondary': 'D1-D2 same endpoint', 'bh_family': [f'{a}_minus_{b}' for a, b in COMPARISONS],
        'blocks': [30, 20, 40], 'bootstrap_reps': 2000, 'old_selection_years': list(DIAGNOSTIC_REUSED_YEARS),
        'gate': 'two-sided BH q<.05, 95% annual CI same sign, >=10/13 and >=9/11 after excluding 2021/22',
        'execution': 'frozen stage_ab_v1 proxy, diagnostics only, no cost or rule changes',
        'oos_access': False, 'production_change': False,
    }
    for name, value in (('protocol.json', protocol), ('sources.json', stamp)):
        path = OUT/name
        if path.exists():
            if read_json(path) != value:
                raise ValueError(f'{name} changed; cannot mix archives')
        else:
            write_json(path, value)
    return {n: file_sha(OUT/f'{n}.json') for n in ('protocol', 'sources')}


def verify_files(folder, manifest, names):
    if set(manifest['files']) != set(names):
        raise ValueError(f'manifest missing expected artifacts: {folder}')
    for name, sha in manifest['files'].items():
        if file_sha(dev_file(folder/name)) != sha:
            raise ValueError(f'archive hash mismatch: {folder/name}')


def binding_for(year, cal, data, provenance):
    first = first_day(cal, year)
    cutoff = first - 17
    pools = [(d, np.flatnonzero(d.common & (d.days <= cutoff))) for y, d in data.items() if y < year]
    reference = REFERENCE/str(year)
    ref = read_json(reference/'complete.json')['files']
    verify_files(reference, {'files': {n: ref[n] for n in ('panel.json', 'universe.parquet')}},
                 ('panel.json', 'universe.parquet'))
    prior = read_json(reference/'panel.json')
    count = sum(len(rows) for _, rows in pools)
    hasher = hashlib.sha256()
    for d, rows in pools:
        if np.any(d.days[rows] + 16 >= first):
            raise ValueError('forward endpoint crosses evaluation boundary')
        hasher.update(pd.util.hash_pandas_object(d.keys.iloc[rows], index=False).to_numpy().tobytes())
    train_hash = hasher.hexdigest()
    if count != prior['binding']['train_rows'] or train_hash != prior['training_keys_sha256']:
        raise ValueError(f'{year}: training keys differ from frozen C')
    universe = pd.read_parquet(reference/'universe.parquet', columns=KEY)
    d = data[year]
    end = cal.get_loc(universe.date.iat[-1])
    rows = np.flatnonzero((d.days >= first) & (d.days <= end))
    pd.testing.assert_frame_equal(d.keys.iloc[rows].reset_index(drop=True), universe, check_dtype=False)
    binding = {'year': year, 'train_rows': count, 'test_rows': len(rows), 'train_cut': str(cal[cutoff]),
               'test_first': str(cal[first]), 'training_keys_sha256': train_hash,
               **{f'{n}_sha256': h for n, h in provenance.items()}}
    return binding, pools, rows, universe


def run_fold(year, cal, data, provenance, device):
    folder = OUT/str(year)
    folder.mkdir(exist_ok=True)
    common_files = ('norms.json', 'universe.parquet')
    expected = ['panel.json', *common_files, *(f'{name}.{ext}' for name in NAMES for ext in ('pt', 'npy', 'json'))]
    complete = folder/'complete.json'
    if complete.exists():
        archived = read_json(complete)
        if any(archived['binding'][f'{n}_sha256'] != h for n, h in provenance.items()):
            raise ValueError('fold provenance changed')
        verify_files(folder, archived, expected)
        print(f'{year}: verified sealed models', flush=True)
        return
    binding, pools, rows, universe = binding_for(year, cal, data, provenance)
    record_path = folder/'panel.json'
    if record_path.exists():
        record = read_json(record_path)
        if record['binding'] != binding:
            raise ValueError('fold candidate binding changed')
        verify_files(folder, record, common_files)
        norms = NormStats.from_dict(read_json(folder/'norms.json'))
    else:
        norms = fit_norms(pools)
        write_json(folder/'norms.json', norms.to_dict())
        universe.to_parquet(folder/'universe.parquet', index=False)
        write_json(record_path, {'binding': binding, 'files': {n: file_sha(folder/n) for n in common_files}})
    panel_sha = file_sha(record_path)
    train = [split(d, r, int(d.days[0]), norms) for d, r in pools]
    test = split(data[year], rows, first_day(cal, year), norms)
    total = sum(len(x.blocks) for x in train)
    print(f'{year}: {binding["train_rows"]:,} training rows, {binding["test_rows"]:,} candidates, {total} blocks', flush=True)
    for arm in ARMS:
        for seed in DIAGNOSTIC_SEEDS:
            name = f'{arm}_s{seed}'
            manifest = folder/f'{name}.json'
            files = (f'{name}.pt', f'{name}.npy')
            temp = folder/f'{name}.partial'
            m = new_ablation_model(arm, seed).to(device)
            if manifest.exists():
                record = read_json(manifest)
                if record['binding'] != binding or record['panel_sha256'] != panel_sha:
                    raise ValueError('arm binding changed')
                if files[1] in record['files']:
                    verify_files(folder, record, files)
                    del m
                    continue
                verify_files(folder, record, files[:1])
                m.load_state_dict(torch.load(folder/files[0], map_location=device, weights_only=True))
            else:
                losses = fit(m, seed, train, lambda msg: print(f'{year}/{name}: {msg}', flush=True))
                torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, temp)
                os.replace(temp, folder/files[0])
                record = {'binding': binding, 'panel_sha256': panel_sha, 'loss': losses,
                          'files': {files[0]: file_sha(folder/files[0])}}
                write_json(manifest, record)
            scores = predict(m, test)
            if scores.shape != (len(rows),) or not np.isfinite(scores).all():
                raise ValueError('incomplete prediction coverage')
            with temp.open('wb') as stream:
                np.save(stream, scores, allow_pickle=False)
            os.replace(temp, folder/files[1])
            record['files'][files[1]] = file_sha(folder/files[1])
            write_json(manifest, record)
            del m, scores
    write_json(complete, {'binding': binding, 'files': {n: file_sha(folder/n) for n in expected}})
    print(f'{year}: sealed six weights and scores', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--years', type=int, nargs='+', choices=DIAGNOSTIC_YEARS, default=DIAGNOSTIC_YEARS)
    ap.add_argument('--pilot', action='store_true')
    args = ap.parse_args()
    dev_file(OUT).mkdir(exist_ok=True)
    with (OUT/'run.lock').open('a+b') as lock:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = initialize()
        cal = pd.Index(trading_calendar())
        if args.pilot:
            pilot(cal, device)
            return
        stamps = freeze(device)
        years = sorted(set(args.years))
        data = {}
        for year, panel in expression_panels(range(DIAGNOSTIC_TRAIN_START, years[-1]+1), cal):
            data[year] = AnnualData.from_panel(panel, device)
            del panel
            print(f'{year}: data ready', flush=True)
            if year in years:
                run_fold(year, cal, data, stamps, device)


if __name__ == '__main__':
    main()
