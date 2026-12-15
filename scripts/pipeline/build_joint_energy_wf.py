"""energy_raw 监督下逐年 WF 重训 joint/mlp/gbdt 三臂，同边界同候选对照。

复用 annual_r1_joint_v2 的 AnnualPanel/HistoryBank/norms 结构	PURGE/年度 quote cap，
只把标签从 R1 换成 energy_raw。这样 joint(四路结构) 与 mlp/gbdt(单路) 在同一
energy 监督、同一数据边界下比较，回答"四支路结构值不值"。
"""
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
import lightgbm as lgb
import torch

from config import pipeline as cfg
from config.research import (DIAGNOSTIC_SEEDS, DIAGNOSTIC_TRAIN_START, HISTORY, PATH_UNIT,
                             DIAGNOSTIC_ID, DIAGNOSTIC_YEARS)
from core.data.annual_panel import load_annual_panel
from core.data.calendar import trading_calendar
from core.data.research import feature_columns
from core.eval.fold_archive import file_sha, read_json, write_json
from core.models.annual_fit import TrainingPanel, HistoryBank, make_neural, predict_neural, _forward
from core.models.norm import NormStats
from core.eval.joint_energy_fit import panel_energy, fit_neural_energy

ARCHIVE = cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics'/DIAGNOSTIC_ID
OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/joint_energy'
PURGE = 7
ARMS = ('gbdt', 'mlp', 'joint')


def norm_from_archive(year: int) -> dict:
    return {k: NormStats.from_dict(v) for k, v in
            read_json(ARCHIVE/str(year)/'norms.json').items()}


def run_fold(year: int, cal: pd.Index, cols: list[str], device):
    folder = OUT/str(year)
    stamp = folder/'complete.json'
    if stamp.is_file():
        rec = read_json(stamp)
        for n, sha in rec['files'].items():
            if file_sha(folder/n) != sha:
                raise ValueError('archive corrupted')
        print(f'{year}: verified', flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    cal_i = cal
    cutoff = cal_i[cal_i.searchsorted(f'{year}-01-01') - PURGE - 1]
    train_panels = [load_annual_panel(cal_i, y, cols) for y in range(DIAGNOSTIC_TRAIN_START, year)]
    test_panel = load_annual_panel(cal_i, year, cols)
    limits = [p.days_through(cutoff) for p in train_panels]
    norm = norm_from_archive(year)

    fit = [TrainingPanel(p, norm['rank'].transform(p.raw.rank[:p.rows_through(n)]), n)
           for p, n in zip(train_panels, limits, strict=True)]
    energies = [panel_energy(p)[:len(p.rank)] for p in fit]
    # 标签终点必须在评价年之前：训练年 quote cap 已保证，另做显式核验
    for p, n, e in zip(train_panels, limits, energies, strict=True):
        last_label_day = p.raw.dates[n-1]
        if last_label_day >= f'{year}-01-01':
            raise ValueError(f'{year}: training label reaches evaluation year')
    evaluate = TrainingPanel(test_panel, norm['rank'].transform(test_panel.raw.rank),
                             len(test_panel.raw.parts))
    universe = test_panel.raw.keys
    write_json(folder/'binding.json', {'year': year, 'train_cut': str(cutoff),
               'train_rows': sum(len(e) for e in energies), 'test_rows': len(universe),
               'target': 'energy_raw', 'purge': PURGE})

    device_t = torch.device(device)
    banks, test_bank = [None]*len(fit), None
    gbdt_ds = None
    for arm in ARMS:
        for seed in DIAGNOSTIC_SEEDS:
            name = f'{arm}_s{seed}'
            mp = folder/f'{name}.npy'
            if mp.is_file():
                continue
            t0 = time.perf_counter()
            if arm == 'gbdt':
                if gbdt_ds is None:
                    x = np.concatenate([p.rank[np.isfinite(e)] for p, e in zip(fit, energies)])
                    y = np.concatenate([e[np.isfinite(e)]/PATH_UNIT for e in energies])
                    gbdt_ds = lgb.Dataset(x, label=y, params={'max_bin': 63, 'num_threads': 4}).construct()
                booster = lgb.train({'objective': 'regression', 'learning_rate': .05, 'num_leaves': 31,
                                     'min_data_in_leaf': 200, 'feature_fraction': .6, 'bagging_fraction': .65,
                                     'bagging_freq': 1, 'lambda_l2': 1., 'verbose': -1, 'num_threads': 4,
                                     'seed': seed}, gbdt_ds, num_boost_round=160)
                score = booster.predict(evaluate.rank, num_threads=4)*PATH_UNIT
            else:
                if arm == 'joint' and test_bank is None:
                    banks = [HistoryBank(p, norm, device_t) for p in fit]
                    test_bank = HistoryBank(evaluate, norm, device_t)
                model = make_neural(arm, seed, evaluate.rank.shape[1])
                fit_neural_energy(model, arm, seed, fit, energies, banks, device_t,
                                  lambda m: print(f'  {year}/{name} {m}', flush=True))
                score = predict_neural(model, arm, evaluate, test_bank, device_t)
            if score.shape != (len(universe),) or not np.isfinite(score).all():
                raise ValueError(f'{name}: incomplete scores')
            tmp = mp.with_suffix('.partial')
            with tmp.open('wb') as fh:
                np.save(fh, score.astype(np.float32), allow_pickle=False)
            os.replace(tmp, mp)
            print(f'{year}/{name} done {time.perf_counter()-t0:.1f}s', flush=True)
    write_json(stamp, {'files': {p.name: file_sha(p) for p in folder.iterdir() if p.name != 'complete.json'}})
    print(f'{year}: sealed', flush=True)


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
