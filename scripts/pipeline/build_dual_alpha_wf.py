"""逐年 walk-forward 重训 rank，落盘无前视的 rank 分数。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from core.data.research import feature_columns
from core.eval.dual_alpha_wf import load_label_panel, wf_scores
from core.eval.fold_archive import file_sha, read_json, write_json
from config.research import DIAGNOSTIC_SEEDS
from config import pipeline as cfg

OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/wf_rank'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', required=True)
    ap.add_argument('--rounds', type=int, default=300)
    args = ap.parse_args()
    years = sorted(set(args.years))
    t0 = time.perf_counter()
    panel, feat = load_label_panel(list(range(2009, max(years)+1)))
    print(f'label panel {len(panel)} rows {time.perf_counter()-t0:.1f}s', flush=True)
    for year in years:
        for seed in DIAGNOSTIC_SEEDS:
            folder = OUT/f'{year}_s{seed}'
            stamp = folder/'complete.json'
            if stamp.is_file():
                rec = read_json(stamp)
                if rec['score_sha256'] == file_sha(folder/'rank.parquet'):
                    print(f'{year} s{seed}: verified', flush=True)
                    continue
            t = time.perf_counter()
            s = wf_scores(year, panel, feat, seed, args.rounds)
            folder.mkdir(parents=True, exist_ok=True)
            s[['date', 'code', 'rank']].to_parquet(folder/'rank.parquet', index=False)
            write_json(stamp, {'score_sha256': file_sha(folder/'rank.parquet'),
                               'rows': len(s), 'seed': seed, 'year': year,
                               'train_last': str(s['train_last'].iat[0]),
                               'train_rows': int(s['train_rows'].iat[0]),
                               'rounds': args.rounds})
            print(f'{year} s{seed}: rows={len(s)} train_last={s["train_last"].iat[0]} {time.perf_counter()-t:.1f}s', flush=True)


if __name__ == '__main__':
    main()
