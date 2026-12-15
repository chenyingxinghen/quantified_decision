"""四路 joint 输入消融的排序质量评价。

完整 joint vs 遮掉 stage/industry/market 后从零重训的 joint，
同 energy_raw 标签、同 annual 边界、同候选，只评 Rank IC 与 Top-K 超额。
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS, DIAGNOSTIC_YEARS
from core.data.calendar import trading_calendar
from scripts.eval.evaluate_rank_quality import r10_labels, rank_metrics
from core.eval.fold_archive import read_json

ROOT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha'
FULL = ROOT/'joint_energy'
ABL = ROOT/'joint_ablation'
ANNUAL = cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/annual_r1_joint_v2'


def main():
    cal = pd.Index(trading_calendar())
    arms = ['full', 'no_stage', 'no_industry', 'no_market']
    rows = []
    for year in DIAGNOSTIC_YEARS:
        folder = ANNUAL/str(year)
        universe = pd.read_parquet(folder/'universe.parquet', columns=['date', 'code'])
        r10 = r10_labels(year, universe, cal)
        for arm in arms:
            per_seed = []
            for seed in DIAGNOSTIC_SEEDS:
                base = FULL if arm == 'full' else ABL/arm
                p = base/str(year)/f'joint_s{seed}.npy'
                s = np.load(p, allow_pickle=False)
                if len(s) != len(universe):
                    raise ValueError(f'coverage {arm}/{year}/s{seed}')
                per_seed.append(rank_metrics(universe, s, r10, universe['date']))
            avg = {k: float(np.mean([x[k] for x in per_seed])) for k in per_seed[0]}
            avg.update({'year': year, 'arm': arm})
            rows.append(avg)
        print(f'{year}: done', flush=True)
    d = pd.DataFrame(rows)
    out = ROOT/'evaluation'
    d.to_csv(out/'joint_ablation.csv', index=False)
    print('\n=== 消融排序质量（年等权，双seed平均）===')
    for arm, sub in d.groupby('arm'):
        line = f'{arm:12s} IC={sub.ic.mean():+.4f}'
        for k in (5, 20, 50):
            line += f'  Top{k}={sub[f"top{k}"].mean()*100:+.3f}pp'
        print(line)
    piv = d.pivot(index='year', columns='arm', values='ic')
    print('\n=== 遮掉该路后 IC 变化（消融 − full，负=该路有正贡献）===')
    for arm in ('no_stage', 'no_industry', 'no_market'):
        delta = piv[arm]-piv['full']
        print(f'  {arm:12s} 年均={delta.mean():+.4f} 负年={int((delta<0).sum())}/13')


if __name__ == '__main__':
    main()
