"""信息流 v1 预登记三折双 seed：隔离源码，权重先封存，三输出逐键归档。"""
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
from core.data.annual_panel import load_annual_panel
from core.data.calendar import trading_calendar
from core.data.research import feature_columns
from core.eval.fold_archive import file_sha, read_json, write_json, exclusive_run
from core.eval.temporal_joint_fit import load_path_targets, fit_temporal, predict_temporal
from core.models.annual_fit import HistoryBank, TrainingPanel
from core.models.joint_loss import load_mature_energy
from core.models.norm import NormStats
from core.models.temporal_joint import make_temporal_model
from scripts.experiments.train_joint_loss import OUT as BASE, SOURCE_FILES, checked

OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/temporal_joint_v1'
YEARS = (2015, 2019, 2024)
ARMS = ('baseline_multi', 'temporal_score', 'temporal_multi')
SOURCES = (*SOURCE_FILES, 'core/models/temporal_joint.py', 'core/eval/temporal_joint_fit.py',
           'core/labels/return_path.py', 'scripts/experiments/train_temporal_joint.py')
RECIPE = {'years': list(YEARS), 'arms': list(ARMS), 'seeds': list(DIAGNOSTIC_SEEDS),
          'epochs': 8, 'block_days': 8, 'lr': .001, 'weight_decay': .0001, 'grad_clip': 5,
          'train_start': 2010, 'horizon': 10, 'score': 'mature energy_raw MSE / .05',
          'stock_path': 'R_h - candidate pool finite mean M_h', 'market': 'M_h; >=50 labels',
          'aux_weights': [.2, .2], 'pool': 'T candidates; all input peers',
          'accumulation': 'one-day forward/backward, block-global finite denominators; one step per 8 days',
          'scope': 'engineering/exploratory pilot only, no promotion; no head exponent sweep'}


def run_fold(year, cal, cols, device, sources, preflight):
    baseline = BASE/str(year)
    old = read_json(baseline/'binding.json')
    if any(file_sha(cfg.ROOT/p) != sha for p, sha in old['sources'].items()):
        raise ValueError('sealed baseline source changed')
    for seed in DIAGNOSTIC_SEEDS:
        checked(baseline, baseline/f'mse_s{seed}.json', old)
    folder = OUT/str(year); folder.mkdir(parents=True, exist_ok=True)
    binding = {'recipe': RECIPE, 'sources': sources, 'baseline': file_sha(baseline/'binding.json'),
               'year': year, 'inputs': old['inputs'], 'norm_sha': file_sha(baseline/'norms.json'),
               'universe_sha': file_sha(baseline/'universe.parquet'),
               'signal_cut': old['signal_cut'], 'label_cut': old['label_cut'],
               'torch': str(torch.__version__), 'device': str(device)}
    if (folder/'binding.json').exists() and read_json(folder/'binding.json') != binding:
        if any(folder.glob('*.pt')) or any(folder.glob('*.npz')) or any(
                (folder/f'{a}_s{s}.json').exists() for a in ARMS for s in DIAGNOSTIC_SEEDS):
            raise ValueError('refuse to mix experiment bindings')
        print(f'{year}: replacing preflight-only metadata; no trained artifacts exist', flush=True)
    if not preflight and all((folder/f'{a}_s{s}.json').exists() for a in ARMS for s in DIAGNOSTIC_SEEDS):
        for a in ARMS:
            for s in DIAGNOSTIC_SEEDS:
                checked(folder, folder/f'{a}_s{s}.json', binding)
        print(f'{year}: sealed, skip', flush=True); return
    write_json(folder/'binding.json', binding)
    norms_raw = read_json(baseline/'norms.json')
    norms = {k: NormStats.from_dict(v) for k, v in norms_raw.items()}
    write_json(folder/'norms.json', norms_raw)
    raw = [load_annual_panel(cal, y, cols) for y in range(2010, year)]
    fit = [TrainingPanel(p, norms['rank'].transform(p.raw.rank[:p.rows_through(p.days_through(old['signal_cut']))]),
                         p.days_through(old['signal_cut'])) for p in raw]
    mature = [load_mature_energy(p, old['label_cut']) for p in fit]
    target = [load_path_targets(p, cal, old['label_cut']) for p in fit]
    energies = [e for e, _ in mature]
    paths = [p for p, _, _ in target]; markets = [m for _, m, _ in target]
    write_json(folder/'label_audit.json', {str(y): {'energy': e[1], 'path': p[2]}
               for y, e, p in zip(range(2010, year), mature, target, strict=True)})
    test = load_annual_panel(cal, year, cols)
    universe = pd.read_parquet(baseline/'universe.parquet')
    if not universe.equals(test.raw.keys):
        raise ValueError('candidate order mismatch')
    universe.to_parquet(folder/'universe.parquet', index=False)
    evaluate = TrainingPanel(test, norms['rank'].transform(test.raw.rank), len(test.raw.parts))
    banks = [HistoryBank(p, norms, device) for p in fit]
    test_bank = HistoryBank(evaluate, norms, device)
    print(f'{year}: inputs ready, mature={sum(a[1]["mature"] for a in mature)}', flush=True)
    if preflight:
        p, bank = fit[-1], banks[-1]
        ds = slice(0, 1); rs = p.rows(ds)
        for arm in ARMS:
            model = make_temporal_model(arm, 7).to(device)
            torch.cuda.reset_peak_memory_stats() if device.type == 'cuda' else None
            started = time.perf_counter()
            for _ in range(3):
                out = model.block_outputs(torch.as_tensor(p.rank[rs], device=device), *bank.inputs(ds, rs))
                loss = sum(v.float().square().mean() for v in out.values())
                loss.backward(); model.zero_grad(set_to_none=True)
            if device.type == 'cuda': torch.cuda.synchronize()
            print(arm, 'parameters', sum(v.numel() for v in model.parameters()),
                  'seconds/day', (time.perf_counter()-started)/3,
                  'peak_GiB', torch.cuda.max_memory_allocated()/2**30 if device.type == 'cuda' else None,
                  flush=True)
        return
    for arm in ARMS:
        for seed in DIAGNOSTIC_SEEDS:
            name = f'{arm}_s{seed}'; manifest = folder/f'{name}.json'
            if manifest.exists(): checked(folder, manifest, binding); continue
            if (folder/f'{name}.pt').exists():
                raise ValueError(f'orphan checkpoint: inspect rather than overwrite {name}')
            model = make_temporal_model(arm, seed)
            start = time.perf_counter()
            history = fit_temporal(model, arm, seed, fit, banks, energies, paths, markets, device,
                lambda msg: print(f'{year}/{name} {msg}', flush=True))
            checkpoint = folder/f'{name}.pt'
            torch.save({'state_dict': {k: v.detach().cpu() for k,v in model.state_dict().items()},
                        'binding': binding, 'norms': norms_raw, 'train_loss': history,
                        'arm': arm, 'seed': seed}, checkpoint.with_suffix('.partial'))
            os.replace(checkpoint.with_suffix('.partial'), checkpoint)
            outputs = predict_temporal(model, evaluate, test_bank, device)
            archive = folder/f'{name}.npz'
            if any(not np.isfinite(v).all() for v in outputs.values()):
                raise ValueError('nonfinite predictions')
            with archive.with_suffix('.partial').open('wb') as stream:
                np.savez(stream, **outputs)
            os.replace(archive.with_suffix('.partial'), archive)
            files = [checkpoint, archive, folder/'norms.json', folder/'universe.parquet', folder/'label_audit.json']
            write_json(manifest, {'binding': binding, 'arm': arm, 'seed': seed,
                'seconds': time.perf_counter()-start, 'parameters': sum(p.numel() for p in model.parameters()),
                'files': {p.name: file_sha(p) for p in files}})
            print(f'{year}/{name}: sealed in {time.perf_counter()-start:.1f}s', flush=True)
            del model
    del banks, test_bank, raw, fit, evaluate, test, target, paths, markets, energies
    gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--years', nargs='+', type=int, default=list(YEARS))
    ap.add_argument('--preflight', action='store_true'); args = ap.parse_args()
    if not set(args.years) <= set(YEARS): raise ValueError('unregistered pilot years')
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high'); pa.set_cpu_count(4); pa.set_io_thread_count(2)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal = pd.Index(trading_calendar()); cal = cal[cal <= cfg.SPLIT['val_end']]
    sources = {p: file_sha(cfg.ROOT/p) for p in SOURCES}
    with exclusive_run(cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/temporal_joint_v1.lock'):
        inputs = read_json(BASE/'2024/binding.json')['inputs']
        print('Verifying read-only development inputs', flush=True)
        if any(file_sha(cfg.ROOT/p) != sha for p, sha in inputs.items()):
            raise ValueError('baseline input snapshot changed')
        for year in sorted(set(args.years)):
            run_fold(year, cal, feature_columns(), device, sources, args.preflight)
        if any(file_sha(cfg.ROOT/p) != sha for p, sha in sources.items()):
            raise ValueError('source changed during run')
        if any(file_sha(cfg.ROOT/p) != sha for p, sha in inputs.items()):
            raise ValueError('input changed during run')
        print('PREFLIGHT COMPLETE' if args.preflight else 'ALL PILOT FOLDS SEALED', flush=True)


if __name__ == '__main__':
    main()
