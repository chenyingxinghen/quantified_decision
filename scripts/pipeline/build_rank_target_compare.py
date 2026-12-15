"""模型对齐执行：energy_raw 监督 vs R10 监督，逐年 walk-forward 打分落盘。

两版只换监督标签，特征/超参/seed/打分候选/边界规则完全一致。
"""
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
from core.eval.dual_alpha_target import load_energy_panel, load_r10_panel, score_year
from core.eval.fold_archive import file_sha, read_json, write_json

OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/target_compare'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', required=True)
    ap.add_argument('--target', choices=['energy', 'r10'], required=True)
    ap.add_argument('--rounds', type=int, default=300)
    args = ap.parse_args()
    years = sorted(set(args.years))
    cal = pd.Index(trading_calendar())
    t0 = time.perf_counter()
    if args.target == 'energy':
        panel, feat = load_energy_panel(list(range(2009, max(years)+1)))
    else:
        panel, feat = load_r10_panel(list(range(2009, max(years)+1)), cal)
    print(f'{args.target} panel {len(panel)} rows {time.perf_counter()-t0:.1f}s', flush=True)
    for year in years:
        for seed in DIAGNOSTIC_SEEDS:
            folder = OUT/args.target/f'{year}_s{seed}'
            stamp = folder/'complete.json'
            if stamp.is_file() and read_json(stamp)['score_sha256'] == file_sha(folder/'rank.parquet'):
                print(f'{args.target} {year} s{seed}: verified', flush=True)
                continue
            t = time.perf_counter()
            s = score_year(year, panel, feat, seed, cal, args.rounds)
            folder.mkdir(parents=True, exist_ok=True)
            s[['date', 'code', 'rank']].to_parquet(folder/'rank.parquet', index=False)
            write_json(stamp, {'score_sha256': file_sha(folder/'rank.parquet'), 'rows': len(s),
                               'target': args.target, 'seed': seed, 'year': year,
                               'train_last': str(s['train_last'].iat[0]),
                               'train_rows': int(s['train_rows'].iat[0]),
                               'max_train_end': str(s['max_train_end'].iat[0]),
                               'rounds': args.rounds})
            print(f'{args.target} {year} s{seed}: rows={len(s)} train_end={s["max_train_end"].iat[0]} {time.perf_counter()-t:.1f}s', flush=True)


if __name__ == '__main__':
    main()
