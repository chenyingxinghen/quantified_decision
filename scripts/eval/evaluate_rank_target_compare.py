"""模型对齐执行：energy_raw 监督 vs R10 监督的账户净收益配对评价。

固定执行契约（五槽十日、买卖各 0.5%、失败不递补），只换 rank 的监督目标。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS
from core.eval.fold_archive import read_json
from core.eval.four_target_returns import evaluate
from core.eval.dual_alpha import account_frame

ROOT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/target_compare'
SIGNALS = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/signals'
CONTRACT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_ab_v1/protocol.json'
KEY = ['date', 'code']


def build(year: int, seed: int, target: str) -> pd.DataFrame:
    rank = pd.read_parquet(ROOT/target/f'{year}_s{seed}'/'rank.parquet')
    sig = pd.read_parquet(SIGNALS/f'{year}_s{seed}'/'signals.parquet')
    m = rank.merge(sig[KEY], on=KEY, how='inner', validate='one_to_one')
    if len(m) != len(rank):
        raise ValueError('signal keys mismatch')
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', default=list(range(2012, 2025)))
    args = ap.parse_args()
    contract = read_json(CONTRACT)['execution']
    rows = []
    for year in args.years:
        bars = account_frame(year)
        days = sorted(bars.date.unique())
        for target in ('energy', 'r10'):
            per_seed, exc = [], []
            for seed in DIAGNOSTIC_SEEDS:
                f = build(year, seed, target)
                score = f['rank'].groupby(f['date']).rank(pct=True).to_numpy(float)
                use = bars[bars.date.between(f.date.min(), f.date.max())]
                m, _, _ = evaluate(use, sorted(use.date.unique()), f, score, contract)
                per_seed.append(m['net_return']); exc.append(m['top5_excess'])
            rows.append({'year': year, 'target': target,
                         'net_mean': float(np.mean(per_seed)), 's7': per_seed[0], 's27': per_seed[1],
                         'excess_pp': float(np.mean(exc))*100})
        print(f'{year}: done', flush=True)
    d = pd.DataFrame(rows)
    out = Path('data/experiments/dual_alpha/evaluation')
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out/'target_compare.csv', index=False)

    piv = d.pivot(index='year', columns='target', values='net_mean')*100
    delta = piv['r10'] - piv['energy']
    print('\n=== 逐年账户净收益(%) ===')
    print(piv.round(2).assign(delta=delta.round(2)).to_string())
    print('\n=== 汇总 ===')
    for t in ('energy', 'r10'):
        s = d[d.target == t]
        print(f'{t:8s} mean={100*s.net_mean.mean():+7.2f}% pos={int((s.net_mean>0).sum())}/13 '
              f'exc={s.excess_pp.mean():+.3f}pp')
    print(f'r10-energy 年均差={delta.mean():+.2f}pp 正年={int((delta>0).sum())}/13')


if __name__ == '__main__':
    main()
