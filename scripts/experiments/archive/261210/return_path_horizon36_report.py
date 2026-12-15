"""Read-only §36 report builder for a completed attempt with a stopped summary write."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
from scripts.experiments.return_path_horizon36 import DEST, YEARS, SEEDS, paired_summary
from scripts.experiments.return_path_joint_protocol import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', choices=('attempt02',), default='attempt02')
    args = parser.parse_args()
    root = DEST / args.attempt
    daily = {}
    for year in YEARS:
        daily[year] = {}
        for arm in ('r5', 'r7'):
            for seed in SEEDS:
                key = f'{arm}_s{seed}'
                path = root / f'wf{year}' / f'{key}_test_daily.parquet'
                frame = pd.read_parquet(path).set_index('date')
                daily[year][key] = frame
    summary = {'protocol': 's36_matched_r5_vs_r7_fixed8', 'paired_test': paired_summary(daily)}
    out = root / 'recomputed_report.json'
    if json.loads(out.read_text(encoding='utf-8')) != summary:
        raise ValueError('逐日 Parquet 复算与封存的 §36 报告不一致')
    print(json.dumps({'report': str(out), 'sha256': sha256(out), **summary},
                     ensure_ascii=False, indent=2, allow_nan=False))

if __name__ == '__main__':
    main()
