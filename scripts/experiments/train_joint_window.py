"""固定 joint/MSE，比较年度滚动训练窗口；全历史复用损失轴档案。"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa
import torch

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS
from core.data.annual_panel import load_annual_panel, fit_annual_norms
from core.data.calendar import trading_calendar
from core.data.research import feature_columns
from core.eval.fold_archive import file_sha, read_json, write_json, exclusive_run
from core.eval.joint_energy_fit import fit_neural_energy
from core.models.annual_fit import TrainingPanel, HistoryBank, make_neural, predict_neural
from core.models.joint_loss import EnergyObjective, load_mature_energy
from scripts.experiments.train_joint_loss import OUT as BASE, ANNUAL, SOURCE_FILES, checked

OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/joint_window_v1'
YEARS = tuple(range(2015, 2025))
WINDOWS = (1, 3, 5)
SOURCES = (*SOURCE_FILES, 'scripts/experiments/train_joint_window.py')


def training_years(year, window):
    if year not in YEARS or window not in WINDOWS:
        raise ValueError('unregistered fold/window')
    return list(range(year-window, year))


def run_fold(year, cal, cols, device, sources):
    base = BASE/str(year)
    reference = read_json(base/'binding.json')
    for path, sha in reference['sources'].items():
        if file_sha(cfg.ROOT/path) != sha:
            raise ValueError(f'baseline source changed: {path}')
    for seed in DIAGNOSTIC_SEEDS:
        checked(base, base/f'mse_s{seed}.json', reference)
    folder = OUT/str(year)
    folder.mkdir(parents=True, exist_ok=True)
    first = cal.searchsorted(f'{year}-01-01')
    cutoff, label_cut = str(cal[first-8]), str(cal[first-1])
    if reference['signal_cut'] != cutoff or reference['label_cut'] != label_cut:
        raise ValueError('baseline boundary mismatch')
    binding = {'year': year, 'signal_cut': cutoff, 'label_cut': label_cut,
               'sources': sources, 'baseline_manifest_sha': {
                   str(seed): file_sha(base/f'mse_s{seed}.json') for seed in DIAGNOSTIC_SEEDS},
               'inputs': reference['inputs'], 'columns': cols,
               'epochs': 8, 'loss': 'mse', 'windows': list(WINDOWS),
               'norm': 'fit_annual_norms on window only; 60d warmup allowed',
               'torch': str(torch.__version__), 'device': str(device)}
    if (folder/'binding.json').exists() and read_json(folder/'binding.json') != binding:
        raise ValueError('refuse changed experiment binding')
    write_json(folder/'binding.json', binding)
    manifests = [folder/f'w{w}_s{s}.json' for w in WINDOWS for s in DIAGNOSTIC_SEEDS]
    if all(p.exists() for p in manifests):
        for p in manifests:
            checked(folder, p, binding)
        print(year, 'verified', flush=True)
        return
    print(year, 'loading up to five years', flush=True)
    raw = {y: load_annual_panel(cal, y, cols) for y in range(year-5, year)}
    test = load_annual_panel(cal, year, cols)
    universe = pd.read_parquet(base/'universe.parquet')
    if not universe.astype(str).equals(test.raw.keys.astype(str)):
        raise ValueError('candidate keys/order mismatch')
    universe.to_parquet(folder/'universe.parquet', index=False)
    for window in WINDOWS:
        name = f'w{window}'
        manifests = [folder/f'{name}_s{s}.json' for s in DIAGNOSTIC_SEEDS]
        if all(p.exists() for p in manifests):
            for p in manifests:
                checked(folder, p, binding)
            continue
        selected = [raw[y] for y in training_years(year, window)]
        limits = [p.days_through(cutoff) for p in selected]
        # Same normalization algorithm as the baseline, never borrowing older fit rows.
        norms = fit_annual_norms(selected, limits)
        norm_raw = {k: v.to_dict() for k, v in norms.items()}
        if year == 2015 and window == 5 and norm_raw != read_json(base/'norms.json'):
            raise ValueError('identical 2010..2014 window does not reproduce baseline norms')
        write_json(folder/f'{name}_norms.json', norm_raw)
        fit = [TrainingPanel(p, norms['rank'].transform(p.raw.rank[:p.rows_through(n)]), n)
               for p, n in zip(selected, limits, strict=True)]
        targets = [load_mature_energy(p, label_cut) for p in fit]
        energies = [e for e, _ in targets]
        write_json(folder/f'{name}_audit.json', {str(y): audit for y, (_, audit) in
                   zip(training_years(year, window), targets, strict=True)})
        evaluate = TrainingPanel(test, norms['rank'].transform(test.raw.rank), len(test.raw.parts))
        banks = [HistoryBank(p, norms, device) for p in fit]
        test_bank = HistoryBank(evaluate, norms, device)
        for seed in DIAGNOSTIC_SEEDS:
            prefix = f'{name}_s{seed}'
            manifest = folder/f'{prefix}.json'
            if manifest.exists():
                checked(folder, manifest, binding)
                continue
            start = time.perf_counter()
            if year == 2015 and window == 5:
                # Identical training recipe/data: reuse rather than repeat training.
                score = np.load(base/f'mse_s{seed}.npy', allow_pickle=False)
                checkpoint = None
            else:
                model = make_neural('joint', seed, len(cols))
                history = fit_neural_energy(model, 'joint', seed, fit, energies, banks, device,
                    lambda msg: print(f'{year}/{prefix} {msg}', flush=True),
                    objective=EnergyObjective('mse', fit, energies, seed))
                checkpoint = folder/f'{prefix}.pt'
                torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                            'binding': binding, 'window': window, 'seed': seed,
                            'norms': norm_raw, 'train_mse': history}, checkpoint.with_suffix('.partial'))
                os.replace(checkpoint.with_suffix('.partial'), checkpoint)
                score = predict_neural(model, 'joint', evaluate, test_bank, device)
                del model
            if score.shape != (len(universe),) or not np.isfinite(score).all():
                raise ValueError('incomplete scores')
            score_file = folder/f'{prefix}.npy'
            with score_file.with_suffix('.partial').open('wb') as stream:
                np.save(stream, score.astype(np.float32), allow_pickle=False)
            os.replace(score_file.with_suffix('.partial'), score_file)
            files = [score_file, folder/f'{name}_norms.json', folder/f'{name}_audit.json', folder/'universe.parquet']
            if checkpoint is not None:
                files.append(checkpoint)
            write_json(manifest, {'binding': binding, 'seed': seed, 'window': window,
                'reused_checkpoint': str(base/f'mse_s{seed}.pt') if checkpoint is None else None,
                'elapsed_seconds': time.perf_counter()-start,
                'files': {p.name: file_sha(p) for p in files}})
            print(year, prefix, 'sealed', flush=True)
        del banks, test_bank, fit, energies, targets, evaluate, selected
        gc.collect(); torch.cuda.empty_cache()
    del raw, test
    gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', default=list(YEARS))
    args = ap.parse_args()
    if not set(args.years) <= set(YEARS):
        raise ValueError('unregistered years')
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high'); pa.set_cpu_count(4); pa.set_io_thread_count(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal = pd.Index(trading_calendar()); cal = cal[cal <= cfg.SPLIT['val_end']]
    sources = {p: file_sha(cfg.ROOT/p) for p in SOURCES}
    inputs = read_json(BASE/'2024/binding.json')['inputs']
    with exclusive_run(ANNUAL.parent/'joint_window_v1.lock'):
        for p, sha in inputs.items():
            if file_sha(cfg.ROOT/p) != sha:
                raise ValueError(f'baseline data changed: {p}')
        for year in sorted(set(args.years)):
            run_fold(year, cal, feature_columns(), device, sources)
        for p, sha in {**inputs, **sources}.items():
            if file_sha(cfg.ROOT/p) != sha:
                raise ValueError(f'input/source changed during run: {p}')
        print('ALL WINDOW FOLDS SEALED; hashes unchanged', flush=True)


if __name__ == '__main__':
    main()
