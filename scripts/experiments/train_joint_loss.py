"""joint 损失轴：修正标签成熟边界后三臂同窗训练，立即封存权重与分数。"""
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
from config.research import DIAGNOSTIC_SEEDS, DIAGNOSTIC_YEARS, DIAGNOSTIC_TRAIN_START
from core.data.annual_panel import load_annual_panel
from core.data.calendar import trading_calendar
from core.data.research import feature_columns
from core.eval.fold_archive import file_sha, read_json, write_json, exclusive_run
from core.eval.joint_energy_fit import fit_neural_energy
from core.models.annual_fit import TrainingPanel, HistoryBank, make_neural, predict_neural
from core.models.joint_loss import RECIPE, EnergyObjective, load_mature_energy
from core.models.norm import NormStats

OUT = cfg.ACTIVE_DATA_DIR / 'experiments/dual_alpha/joint_loss_v1'
ANNUAL = cfg.ACTIVE_DATA_DIR / 'experiments/model_diagnostics/annual_r1_joint_v2'
SOURCE_FILES = (
    'scripts/experiments/train_joint_loss.py', 'core/models/joint_loss.py',
    'core/eval/joint_energy_fit.py', 'core/models/annual_fit.py',
    'core/models/multibranch.py', 'core/models/norm.py', 'core/data/annual_panel.py',
    'core/data/research.py', 'config/research.py',
)


def checked(folder, manifest, binding):
    rec = read_json(manifest)
    if rec['binding'] != binding:
        raise ValueError(f'archive binding mismatch: {manifest}')
    for name, sha in rec['files'].items():
        if Path(name).name != name or file_sha(folder / name) != sha:
            raise ValueError(f'archive file mismatch: {name}')
    return rec


def run_fold(year, cal, cols, device, sources, input_shas):
    folder = OUT / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    first = cal.searchsorted(f'{year}-01-01')
    cutoff, label_cut = str(cal[first-8]), str(cal[first-1])
    norm_file = ANNUAL / str(year) / 'norms.json'
    universe_file = ANNUAL / str(year) / 'universe.parquet'
    binding = {'year': year, 'train_start': DIAGNOSTIC_TRAIN_START,
               'signal_cut': cutoff, 'label_cut': label_cut, 'recipe': RECIPE,
               'columns': cols, 'sources': sources, 'inputs': input_shas,
               'norm_sha': file_sha(norm_file), 'universe_sha': file_sha(universe_file),
               'seeds': list(DIAGNOSTIC_SEEDS), 'torch': str(torch.__version__),
               'device': str(device)}
    manifests = [folder / f'{arm}_s{seed}.json' for arm in RECIPE['arms'] for seed in DIAGNOSTIC_SEEDS]
    if all(p.exists() for p in manifests):
        for manifest in manifests:
            checked(folder, manifest, binding)
        print(f'{year}: verified, skip', flush=True)
        return
    if (folder / 'binding.json').exists() and read_json(folder / 'binding.json') != binding:
        raise ValueError(f'{year}: refuse to mix experiment definitions')
    write_json(folder / 'binding.json', binding)
    norm_raw = read_json(norm_file)
    write_json(folder / 'norms.json', norm_raw)
    norms = {k: NormStats.from_dict(v) for k, v in norm_raw.items()}
    print(f'{year}: loading train {DIAGNOSTIC_TRAIN_START}..{year-1}', flush=True)
    raw = [load_annual_panel(cal, y, cols) for y in range(DIAGNOSTIC_TRAIN_START, year)]
    fit = [TrainingPanel(p, norms['rank'].transform(p.raw.rank[:p.rows_through(p.days_through(cutoff))]),
                         p.days_through(cutoff)) for p in raw]
    targets = [load_mature_energy(p, label_cut) for p in fit]
    energies = [e for e, _ in targets]
    audits = {str(y): a for y, (_, a) in zip(range(DIAGNOSTIC_TRAIN_START, year), targets, strict=True)}
    write_json(folder / 'label_audit.json', audits)
    print(f'{year}: mature={sum(a["mature"] for a in audits.values())}, '
          f'excluded={sum(a["excluded_immature"] for a in audits.values())}', flush=True)
    test = load_annual_panel(cal, year, cols)
    universe = pd.read_parquet(universe_file, columns=['date', 'code'])
    if not universe.astype(str).reset_index(drop=True).equals(test.raw.keys.astype(str).reset_index(drop=True)):
        raise ValueError('candidate order differs from annual archive')
    test.raw.keys.to_parquet(folder / 'universe.parquet', index=False)
    evaluate = TrainingPanel(test, norms['rank'].transform(test.raw.rank), len(test.raw.parts))
    banks = [HistoryBank(p, norms, device) for p in fit]
    test_bank = HistoryBank(evaluate, norms, device)
    for arm in RECIPE['arms']:
        for seed in DIAGNOSTIC_SEEDS:
            name = f'{arm}_s{seed}'
            manifest = folder / f'{name}.json'
            if manifest.exists():
                checked(folder, manifest, binding)
                continue
            started = time.perf_counter()
            model = make_neural('joint', seed, len(cols))
            history = fit_neural_energy(model, 'joint', seed, fit, energies, banks, device,
                lambda msg: print(f'  {year}/{name} {msg}', flush=True),
                objective=EnergyObjective(arm, fit, energies, seed))
            # Archive before evaluation. Each state is sufficient to reproduce future scores.
            checkpoint = folder / f'{name}.pt'
            pending = checkpoint.with_suffix('.partial')
            torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        'binding': binding, 'arm': arm, 'seed': seed, 'norms': norm_raw,
                        'train_mse': history}, pending)
            os.replace(pending, checkpoint)
            score = predict_neural(model, 'joint', evaluate, test_bank, device)
            if score.shape != (len(universe),) or not np.isfinite(score).all():
                raise ValueError(f'{name}: invalid scores')
            target = folder / f'{name}.npy'
            with target.with_suffix('.partial').open('wb') as stream:
                np.save(stream, score.astype(np.float32), allow_pickle=False)
            os.replace(target.with_suffix('.partial'), target)
            files = [checkpoint, target, folder/'norms.json', folder/'universe.parquet', folder/'label_audit.json']
            write_json(manifest, {'binding': binding, 'arm': arm, 'seed': seed,
                                  'elapsed_seconds': time.perf_counter()-started,
                                  'files': {p.name: file_sha(p) for p in files}})
            print(f'{year}/{name}: sealed {time.perf_counter()-started:.1f}s', flush=True)
            del model
    del banks, test_bank, fit, raw, evaluate, test, energies, targets
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', nargs='+', type=int, default=list(DIAGNOSTIC_YEARS))
    args = ap.parse_args()
    if not set(args.years) <= set(DIAGNOSTIC_YEARS):
        raise ValueError('only registered development years allowed')
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high'); pa.set_cpu_count(4); pa.set_io_thread_count(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal = pd.Index(trading_calendar())
    cal = cal[cal <= cfg.SPLIT['val_end']]
    cols = feature_columns()
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {p: file_sha(cfg.ROOT / p) for p in SOURCE_FILES}
    # Snapshot input files once; all arms/folds bind to this same read-only snapshot.
    last = max(DIAGNOSTIC_YEARS)
    paths = [cfg.MARKET_FEATURE_PANEL, cfg.META_DIR/'feature_whitelist.csv']
    paths += [cfg.CLEAN_DIR/f'daily_{y}.parquet' for y in range(2009, last+1)]
    paths += [cfg.FEATURES_DIR/f'features_{y}.parquet' for y in range(2010, last+1)]
    paths += [cfg.LABELS_CAUSAL_DIR/f'labels_causal_{y}.parquet' for y in range(2010, last)]
    with exclusive_run(ANNUAL.parent / 'joint_loss_v1.lock'):
        print('Hashing development inputs', flush=True)
        input_shas = {str(p.relative_to(cfg.ROOT)): file_sha(p) for p in paths}
        for year in sorted(set(args.years)):
            run_fold(year, cal, cols, device, sources, input_shas)
        if any(file_sha(cfg.ROOT/p) != sha for p, sha in sources.items()):
            raise RuntimeError('training source changed during run')
        if any(file_sha(cfg.ROOT/p) != sha for p, sha in input_shas.items()):
            raise RuntimeError('training data changed during run')
        print('ALL REQUESTED FOLDS SEALED; source/data hashes unchanged', flush=True)


if __name__ == '__main__':
    main()
