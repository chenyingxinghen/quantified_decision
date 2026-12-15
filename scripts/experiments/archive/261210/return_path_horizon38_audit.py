"""Read-only Train-fold coverage/rank-correlation audit for §38; no training or saving."""
from __future__ import annotations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scripts.experiments.return_path_controls_data import _load_segment, fold_ranges
from scripts.experiments.return_path_joint_data import feature_columns
from scripts.experiments.return_path_joint_full import train_axis
from scripts.experiments.return_path_joint_protocol import sha256

ROOT = Path(__file__).resolve().parents[2]


def main():
    axis = train_axis()
    cols = feature_columns()
    out = {'scope': '2021/2022 Train fit folds only; no Val, DEV, OOS, model or account', 'folds': {}}
    for year in (2021, 2022):
        spans = fold_ranges(axis, year)
        raw, truth = _load_segment(axis, 'fit', spans['fit'], cols)
        valid = np.isfinite(truth)
        all_h = valid.all(axis=1)
        pair_counts = {}
        pair_spearman = {}
        for h in range(7):
            for k in range(h + 1, 7):
                name = f'R{h+1}_R{k+1}'
                vals = []
                for sl in raw.parts:
                    m = valid[sl, h] & valid[sl, k]
                    if m.sum() < 20:
                        continue
                    a = pd.Series(truth[sl, h][m]).rank().to_numpy()
                    b = pd.Series(truth[sl, k][m]).rank().to_numpy()
                    if a.std() and b.std():
                        vals.append(float(np.corrcoef(a, b)[0, 1]))
                pair_counts[name] = int((valid[:, h] & valid[:, k]).sum())
                pair_spearman[name] = {'mean_daily_spearman': float(np.mean(vals)) if vals else None,
                                       'days': len(vals)}
        files = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted({
            *(ROOT / f'data/clean/daily_{y}.parquet' for y in range(int(spans['fit'].warm[:4]), int(spans['fit'].end[:4])+1)),
            *(ROOT / f'data/features/features_{y}.parquet' for y in range(int(spans['fit'].warm[:4]), int(spans['fit'].end[:4])+1)),
            ROOT / 'data/features/market_panel_dev.parquet', ROOT / 'data/_meta/feature_whitelist.csv'})}
        out['folds'][str(year)] = {
            'fit_start': spans['fit'].start, 'fit_end': spans['fit'].end,
            'candidate_rows': int(len(raw.keys)), 'signal_days': int(len(raw.parts)),
            'finite_rows_by_horizon': {f'R{i+1}': int(valid[:, i].sum()) for i in range(7)},
            'all_R1_to_R7_finite_rows': int(all_h.sum()),
            'all_horizon_coverage_of_R7': float(all_h.sum() / max(1, valid[:, 6].sum())),
            'pairwise_joint_rows': pair_counts,
            'pairwise_mean_daily_spearman': pair_spearman,
            'input_sha256': files,
        }
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))

if __name__ == '__main__':
    main()
