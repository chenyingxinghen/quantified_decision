"""落盘 2013-2024 的 rank/industry/market 三路点时信号。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pyarrow as pa

from config import pipeline as cfg
from core.data.dual_alpha_signals import FIRST_YEAR, LAST_YEAR, SEEDS, build_signals
from core.eval.fold_archive import file_sha, read_json, write_json

OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/signals'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', default=list(range(FIRST_YEAR, LAST_YEAR+1)))
    args = ap.parse_args()
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    for year in args.years:
        for seed in SEEDS:
            folder = OUT/f'{year}_s{seed}'
            signal, meta = build_signals(year, seed, device)
            stamp = folder/'complete.json'
            if stamp.is_file() and read_json(stamp)['signal_sha256'] == file_sha(folder/'signals.parquet'):
                print(f'{year} s{seed}: verified', flush=True)
                continue
            t0 = time.perf_counter()
            folder.mkdir(parents=True, exist_ok=True)
            signal.to_parquet(folder/'signals.parquet', index=False)
            write_json(stamp, {'signal_sha256': file_sha(folder/'signals.parquet'), 'meta': meta})
            print(f'{year} s{seed}: rows={len(signal)} {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
