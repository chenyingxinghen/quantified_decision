"""逐年评价 rank+industry 双 alpha 在扣费账户上的实测净收益。

不是显著性检验：直接报告每个权重组合在每一年、双 seed 的账户期末净收益，
看什么配置在什么年份真的赚钱、什么年份亏。市场交互单独一列。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config.research import DIAGNOSTIC_SEEDS
from core.eval.dual_alpha import account_frame, evaluate_weights

YEARS = list(range(2009, 2025))

# 权重组合：(名字, w_rank, w_ind, w_market)
COMBOS = [
    ('rank_only', 1.0, 0.0, 0.0),
    ('ind_only', 0.0, 1.0, 0.0),
    ('r1_i0p25', 1.0, 0.25, 0.0),
    ('r1_i0p5', 1.0, 0.5, 0.0),
    ('r1_i1', 1.0, 1.0, 0.0),
    ('r1_i0p5_m0p5', 1.0, 0.5, 0.5),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', default=YEARS)
    args = ap.parse_args()
    rows = []
    for year in args.years:
        bars = account_frame(year)
        days = sorted(bars.date.unique())
        for name, wr, wi, wm in COMBOS:
            per_seed = []
            for seed in DIAGNOSTIC_SEEDS:
                m = evaluate_weights(year, seed, bars, days, wr, wi, wm)
                per_seed.append(m['net_return'])
            rows.append({'year': year, 'combo': name,
                         'net_mean': float(np.mean(per_seed)),
                         's7': per_seed[0], 's27': per_seed[1],
                         'pos_seed': int(sum(p > 0 for p in per_seed))})
        print(f'{year}: done', flush=True)
    d = pd.DataFrame(rows)
    out = Path('data/experiments/dual_alpha/evaluation')
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out/'annual_net.csv', index=False)
    print('\n=== 每年双seed平均净收益(%) ===')
    piv = d.pivot(index='year', columns='combo', values='net_mean')*100
    print(piv.round(2).to_string())
    print('\n=== 全期均值 / 正年数 / 双seed均正年数 ===')
    for name, *_ in COMBOS:
        s = d[d.combo == name]
        print(f'{name:16s} mean={100*s.net_mean.mean():+7.2f}%  pos_years={int((s.net_mean>0).sum()):2d}/{len(s)}  both_seed_pos={int((s.pos_seed==2).sum()):2d}')


if __name__ == '__main__':
    main()
