"""用无前视的 walk-forward rank + 封存 industry/market 评价双 alpha。

这是唯一可信的开发期标尺：rank 每年只用评价年之前的因果标签重训。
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
from core.eval.dual_alpha import account_frame, evaluate_weights
from core.eval.fold_archive import read_json
from core.eval.four_target_returns import evaluate
from core.labels.return_path import BAR_COLUMNS

WF = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/wf_rank'
SIG = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/signals'
CONTRACT = json_path = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_ab_v1/protocol.json'
KEY = ['date', 'code']
COMBOS = [
    ('rank_only', 1.0, 0.0), ('ind_only', 0.0, 1.0),
    ('r1_i0p25', 1.0, 0.25), ('r1_i0p5', 1.0, 0.5), ('r1_i1', 1.0, 1.0),
]


def build_frame(year: int, seed: int) -> pd.DataFrame:
    wf = pd.read_parquet(WF/f'{year}_s{seed}'/'rank.parquet')
    sig = pd.read_parquet(SIG/f'{year}_s{seed}'/'signals.parquet')
    m = wf.merge(sig[KEY+['industry', 'market']], on=KEY, how='left', validate='one_to_one')
    if m.industry.isna().any():
        # 保留候选、行业贡献置零（与既有四路口径一致）
        m['industry'] = m['industry'].fillna(m['industry'].mean())
    return m


def score(f: pd.DataFrame, wr: float, wi: float) -> np.ndarray:
    d = f['date']
    r = f['rank'].groupby(d).rank(pct=True).to_numpy(float)
    i = f['industry'].groupby(d).rank(pct=True).fillna(.5).to_numpy(float)
    return (wr*r + wi*i).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--years', type=int, nargs='+', default=list(range(2012, 2025)))
    args = ap.parse_args()
    contract = read_json(CONTRACT)['execution']
    rows = []
    for year in args.years:
        bars = account_frame(year)
        days = sorted(bars.date.unique())
        for name, wr, wi in COMBOS:
            per_seed, exc = [], []
            for seed in DIAGNOSTIC_SEEDS:
                f = build_frame(year, seed)
                use = bars[bars.date.between(f.date.min(), f.date.max())]
                sc = score(f, wr, wi)
                m, _, _ = evaluate(use, sorted(use.date.unique()), f, sc, contract)
                per_seed.append(m['net_return']); exc.append(m['top5_excess'])
            rows.append({'year': year, 'combo': name,
                         'net_mean': float(np.mean(per_seed)),
                         's7': per_seed[0], 's27': per_seed[1],
                         'excess_pp': float(np.mean(exc))*100})
        print(f'{year}: done', flush=True)
    d = pd.DataFrame(rows)
    out = Path('data/experiments/dual_alpha/evaluation')
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out/'annual_net_wf.csv', index=False)
    print('\n=== walk-forward 每年双seed平均净收益(%) ===')
    print((d.pivot(index='year', columns='combo', values='net_mean')*100).round(2).to_string())
    print('\n=== 全期均值 / 正年数 ===')
    for name, *_ in COMBOS:
        s = d[d.combo == name]
        print(f'{name:12s} mean={100*s.net_mean.mean():+7.2f}% pos={int((s.net_mean>0).sum())}/{len(s)} '
              f'exc={s.excess_pp.mean():+.3f}pp')


if __name__ == '__main__':
    main()
