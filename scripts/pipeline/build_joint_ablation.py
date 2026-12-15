"""四路 joint 输入消融：逐路从零重训，逐年 WF，energy_raw 同监督。"""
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

from config import pipeline as cfg
from config.research import (DIAGNOSTIC_SEEDS, DIAGNOSTIC_TRAIN_START, HISTORY,
                             DIAGNOSTIC_ID, DIAGNOSTIC_YEARS)
from core.data.annual_panel import load_annual_panel
from core.data.calendar import trading_calendar
from core.data.research import feature_columns
from core.eval.fold_archive import file_sha, read_json, write_json
from core.models.annual_fit import TrainingPanel, HistoryBank, make_neural
from core.models.norm import NormStats
from core.eval.joint_energy_fit import panel_energy, fit_neural_energy
from core.eval.joint_ablation import ablated_forward, ABLATIONS

ARCHIVE = cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics'/DIAGNOSTIC_ID
OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/joint_ablation'
PURGE = 7


def run_fold(year: int, cal: pd.Index, cols: list[str], device):
    cutoff = cal[cal.searchsorted(f'{year}-01-01') - PURGE - 1]
    train_raw = [load_annual_panel(cal, y, cols) for y in range(DIAGNOSTIC_TRAIN_START, year)]
    test_raw = load_annual_panel(cal, year, cols)
    limits = [p.days_through(cutoff) for p in train_raw]
    norms = {k: NormStats.from_dict(v) for k, v in
             read_json(ARCHIVE/str(year)/'norms.json').items()}
    fit = [TrainingPanel(p, norms['rank'].transform(p.raw.rank[:p.rows_through(n)]), n)
           for p, n in zip(train_raw, limits, strict=True)]
    energies = [panel_energy(p)[:len(p.rank)] for p in fit]
    evaluate = TrainingPanel(test_raw, norms['rank'].transform(test_raw.raw.rank),
                             len(test_raw.raw.parts))
    universe = test_raw.raw.keys
    device_t = torch.device(device)

    for ablate in ABLATIONS:
        for seed in DIAGNOSTIC_SEEDS:
            folder = OUT/ablate/str(year)
            mp = folder/f'joint_s{seed}.npy'
            if mp.is_file():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            banks = [HistoryBank(p, norms, device_t) for p in fit]
            test_bank = HistoryBank(evaluate, norms, device_t)
            torch.manual_seed(seed)
            model = make_neural('joint', seed, evaluate.rank.shape[1])
            fwd = lambda m, a, d, dt, b, dv: ablated_forward(m, a, d, dt, b, dv, ablate)
            fit_neural_energy(model, 'joint', seed, fit, energies, banks, device_t,
                              lambda m: print(f'  {ablate}/{year}/s{seed} {m}', flush=True),
                              forward_fn=fwd)
            model.eval()
            with torch.inference_mode():
                scores = []
                for dates in evaluate.blocks():
                    s = fwd(model, 'joint', evaluate, dates, test_bank, device_t)
                    scores.append(s.float().cpu().numpy())
                score = np.concatenate(scores)*0.05
            if score.shape != (len(universe),) or not np.isfinite(score).all():
                raise ValueError(f'{ablate}/{year}/s{seed}: incomplete scores')
            tmp = mp.with_suffix('.partial')
            with tmp.open('wb') as fh:
                np.save(fh, score.astype(np.float32), allow_pickle=False)
            os.replace(tmp, mp)
            write_json(folder/f'joint_s{seed}.json', {'ablation': ablate, 'year': year,
                       'seed': seed, 'target': 'energy_raw', 'rows': len(score),
                       'elapsed': round(time.perf_counter()-t0, 1)})
            print(f'{ablate}/{year}/s{seed} done {time.perf_counter()-t0:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', default=list(DIAGNOSTIC_YEARS))
    args = ap.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high'); pa.set_cpu_count(4); pa.set_io_thread_count(2)
    cal = pd.Index(trading_calendar())
    cols = feature_columns()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    for y in sorted(set(args.years)):
        run_fold(y, cal, cols, device)


if __name__ == '__main__':
    main()
