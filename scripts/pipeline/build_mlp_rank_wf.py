"""energy_raw 同监督下逐年 WF 重训 MLP rank，落盘供模型族对照。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS
from core.data.calendar import trading_calendar
from core.eval.dual_alpha_target import load_energy_panel
from core.eval.mlp_rank_wf import score_year
from core.eval.fold_archive import read_json, file_sha, write_json

OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/target_compare/mlp'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', required=True)
    args = ap.parse_args()
    years = sorted(set(args.years))
    cal = pd.Index(trading_calendar())
    t0 = time.perf_counter()
    panel, feat = load_energy_panel(list(range(2009, max(years)+1)))
    print(f'energy panel {len(panel)} rows {time.perf_counter()-t0:.1f}s', flush=True)
    for year in years:
        for seed in DIAGNOSTIC_SEEDS:
            folder = OUT/f'{year}_s{seed}'
            stamp = folder/'complete.json'
            if stamp.is_file() and read_json(stamp)['score_sha256'] == file_sha(folder/'rank.parquet'):
                print(f'mlp {year} s{seed}: verified', flush=True)
                continue
            t = time.perf_counter()
            s = score_year(year, panel, feat, seed, cal)
            folder.mkdir(parents=True, exist_ok=True)
            s[['date', 'code', 'rank']].to_parquet(folder/'rank.parquet', index=False)
            write_json(stamp, {'score_sha256': file_sha(folder/'rank.parquet'), 'rows': len(s),
                               'target': 'energy', 'model': 'mlp', 'seed': seed, 'year': year,
                               'train_last': str(s['train_last'].iat[0]),
                               'train_rows': int(s['train_rows'].iat[0]),
                               'max_train_end': str(s['max_train_end'].iat[0])})
            print(f'mlp {year} s{seed}: rows={len(s)} train_end={s["max_train_end"].iat[0]} {time.perf_counter()-t:.1f}s', flush=True)


if __name__ == '__main__':
    main()
