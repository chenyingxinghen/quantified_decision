"""现成年度 WF 分数做模型族对照：MLP vs GBDT，同一候选、同一账户契约。

annual_r1_joint_v2 已严格逐年扩窗前推，mlp_s*/gbdt_s* 同 univrese、同 49 列。
这里只换评分，不改任何训练或执行。
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from core.eval.fold_archive import read_json, file_sha
from core.eval.four_target_returns import evaluate
from core.eval.dual_alpha import account_frame

ROOT = cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/annual_r1_joint_v2'
CONTRACT = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_ab_v1/protocol.json'
SEEDS = (7, 27)
YEARS = range(2012, 2025)


def main():
    contract = read_json(CONTRACT)['execution']
    rows = []
    for year in YEARS:
        folder = ROOT/str(year)
        rec = read_json(folder/'complete.json')
        universe = pd.read_parquet(folder/'universe.parquet', columns=['date', 'code'])
        if len(universe) != rec['test_rows']:
            raise ValueError(f'universe rows mismatch: {year}')
        bars = account_frame(year)
        days = sorted(bars.date.unique())
        for arm in ('gbdt', 'mlp'):
            net, exc = [], []
            for seed in SEEDS:
                score = np.load(folder/f'{arm}_s{seed}.npy', allow_pickle=False)
                if len(score) != len(universe) or not np.isfinite(score).all():
                    raise ValueError(f'score mismatch {year}/{arm}/s{seed}')
                m, _, _ = evaluate(bars, days, universe, score, contract)
                net.append(m['net_return']); exc.append(m['top5_excess'])
            rows.append({'year': year, 'arm': arm, 'net': float(np.mean(net)),
                         's7': net[0], 's27': net[1], 'excess_pp': float(np.mean(exc))*100})
        print(f'{year}: done', flush=True)
    d = pd.DataFrame(rows)
    out = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/evaluation'
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out/'tree_vs_nn_account.csv', index=False)
    piv = d.pivot(index='year', columns='arm', values='net')*100
    delta = piv['mlp']-piv['gbdt']
    print('\n=== 逐年账户净收益(%) ===')
    print(piv.assign(delta=delta).round(2).to_string())
    print('\n=== 汇总 ===')
    for arm in ('gbdt', 'mlp'):
        s = d[d.arm == arm]
        print(f'{arm:5s} mean={100*s.net.mean():+7.2f}% pos={int((s.net>0).sum())}/13 excess={s.excess_pp.mean():+.3f}pp')
    print(f'MLP-GBDT 年均差={delta.mean():+.2f}pp 正年={int((delta>0).sum())}/13')


if __name__ == '__main__':
    main()
