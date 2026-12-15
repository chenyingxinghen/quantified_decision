"""Read-only recomputation of the §37 paired summary from archived daily files."""
from __future__ import annotations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scripts.experiments.return_path_horizon37 import DEST, YEARS, SEEDS, paired_summary
from scripts.experiments.return_path_joint_protocol import sha256


def main():
    root = DEST / 'attempt01'
    complete = json.loads((root / 'complete.json').read_text(encoding='utf-8'))
    summary = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
    if sha256(root / 'summary.json') != complete['summary_sha256']:
        raise ValueError('summary SHA-256 与 complete.json 不符')
    daily = {}
    for year in YEARS:
        daily[year] = {}
        for arm in ('r3', 'r7'):
            for seed in SEEDS:
                key = f'{arm}_s{seed}'
                path = root / f'wf{year}' / f'{key}_test_daily.parquet'
                daily[year][key] = pd.read_parquet(path).set_index('date')
    fresh = paired_summary(daily)
    if fresh != summary['paired_test']:
        raise ValueError('逐日 Parquet 复算与封存配对摘要不一致')
    print(json.dumps({'summary_sha256': complete['summary_sha256'], 'models': 8,
                      'decision': fresh['decision'],
                      'wic3_top5': fresh['wic3_top5'],
                      'top5_excess_r3': fresh['top5_excess_r3']},
                     ensure_ascii=False, indent=2, allow_nan=False))

if __name__ == '__main__':
    main()
