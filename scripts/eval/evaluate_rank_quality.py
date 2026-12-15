"""只评排序质量：Rank IC + Top-K 费前超额。不含执行侧（费用/成交/槽位/卖点）。

回答一个问题：哪种模型配置把截面收益排得最准。账户净收益受执行侧影响，
由原项目 quantified_decision 的回测交易可视化诊断，不在本尺内。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS
from core.data.calendar import trading_calendar
from core.eval.fold_archive import read_json
from core.labels.return_path import BAR_COLUMNS, build_return_paths

TC = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/target_compare'
ANNUAL = cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/annual_r1_joint_v2'
SIG = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/signals'
YEARS = range(2012, 2025)
TOPS = (5, 20, 50)


def r10_labels(year: int, universe: pd.DataFrame, cal: pd.Index) -> np.ndarray:
    bars = pd.concat([pd.read_parquet(cfg.CLEAN_DIR/f'daily_{y}.parquet', columns=list(BAR_COLUMNS))
                      for y in (year, year+1) if (cfg.CLEAN_DIR/f'daily_{y}.parquet').exists()],
                     ignore_index=True)
    axis = cal[cal <= f'{year+1}-12-31']
    ye = str(cal[cal <= f'{year}-12-31'][-1])
    lab = build_return_paths(bars, axis, start=f'{year}-01-01', end=ye, label_end=axis[-1],
                             horizon=10, terminal_only=True)
    return universe.merge(lab[['date', 'code', 'r_10']], on=['date', 'code'], how='left')['r_10'].to_numpy(float)


def rank_metrics(universe: pd.DataFrame, score: np.ndarray, r10: np.ndarray, date: pd.Series) -> dict:
    out = {'ic': [], **{f'top{k}': [] for k in TOPS}}
    for d, idx in date.groupby(date).indices.items():
        idx = np.asarray(idx)
        y = r10[idx]; s = score[idx]
        ok = np.isfinite(y) & np.isfinite(s)
        if ok.sum() < 50:
            continue
        y, s = y[ok], s[ok]
        out['ic'].append(float(np.corrcoef(rankdata(s), rankdata(y))[0, 1]))
        order = np.lexsort((idx[ok], -s))  # 同分按候选行序(代码)打破
        for k in TOPS:
            sel = order[:k]
            out[f'top{k}'].append(float(y[sel].mean() - y.mean()))
    return {k: (float(np.nanmean(v)) if v else np.nan) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--group', choices=['target', 'family', 'family_same', 'joint', 'joint_energy'], required=True)
    args = ap.parse_args()
    cal = pd.Index(trading_calendar())
    rows = []
    for year in YEARS:
        # 统一候选：annual_r1 的 universe（已与树/NN分数对齐）
        folder = ANNUAL/str(year)
        universe = pd.read_parquet(folder/'universe.parquet', columns=['date', 'code'])
        r10 = r10_labels(year, universe, cal)
        if args.group == 'joint_energy':
            # 同 energy_raw 监督、同 annual panel 边界：GBDT / MLP / 完整四路 joint
            specs = []
            je = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/joint_energy'/str(year)
            for arm in ('gbdt', 'mlp', 'joint'):
                for seed in DIAGNOSTIC_SEEDS:
                    s = np.load(je/f'{arm}_s{seed}.npy', allow_pickle=False)
                    if len(s) != len(universe):
                        raise ValueError(f'joint_energy coverage mismatch {year}/{arm}/s{seed}')
                    specs.append((f'{arm}_s{seed}', s))
        elif args.group == 'joint':
            # 四支路设计全貌：现役GBDT / MLP / 静态四路 / 完整四路，同一R1监督WF同池
            specs = []
            for arm in ('gbdt', 'mlp', 'joint_static', 'joint'):
                for seed in DIAGNOSTIC_SEEDS:
                    s = np.load(folder/f'{arm}_s{seed}.npy', allow_pickle=False)
                    specs.append((f'{arm}_s{seed}', s))
        elif args.group == 'family_same':
            # 同一 energy_raw 监督、同一 WF 边界，只换模型族：GBDT vs MLP
            specs = []
            for arm in ('energy', 'mlp'):
                for seed in DIAGNOSTIC_SEEDS:
                    p = TC/arm/f'{year}_s{seed}'/'rank.parquet'
                    if not p.exists():
                        specs = []
                        break
                    f = pd.read_parquet(p)
                    m = universe.merge(f, on=['date', 'code'], how='left', validate='one_to_one')
                    if len(m) != len(universe) or m['rank'].isna().any():
                        raise ValueError(f'coverage mismatch {arm}/{year}/s{seed}')
                    specs.append((f'{arm}_s{seed}', m['rank'].to_numpy(float)))
            if not specs:
                print(f'{year}: family_same scores not ready, skip', flush=True)
                continue
        elif args.group == 'target':
            specs = []
            for tgt in ('energy', 'r10'):
                for seed in DIAGNOSTIC_SEEDS:
                    p = TC/tgt/f'{year}_s{seed}'/'rank.parquet'
                    if not p.exists():
                        specs = []
                        break
                    f = pd.read_parquet(p)
                    m = universe.merge(f, on=['date', 'code'], how='left', validate='one_to_one')
                    if len(m) != len(universe) or m['rank'].isna().any():
                        raise ValueError(f'coverage mismatch {tgt}/{year}/s{seed}')
                    specs.append((f'{tgt}_s{seed}', m['rank'].to_numpy(float)))
            if not specs:
                print(f'{year}: target scores not ready, skip', flush=True)
                continue
        else:
            specs = []
            for arm in ('gbdt', 'mlp'):
                for seed in DIAGNOSTIC_SEEDS:
                    s = np.load(folder/f'{arm}_s{seed}.npy', allow_pickle=False)
                    specs.append((f'{arm}_s{seed}', s))
        for name, score in specs:
            m = rank_metrics(universe, score, r10, universe['date'])
            arm = name.split('_s')[0]
            if args.group == 'family_same' and arm == 'energy':
                arm = 'gbdt'          # target_compare/energy 就是现役 GBDT(lambdarank)
            m.update({'year': year, 'arm': arm, 'seed': name})
            rows.append(m)
        print(f'{year}: done', flush=True)
    d = pd.DataFrame(rows)
    out = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/evaluation'
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out/f'rank_quality_{args.group}.csv', index=False)
    # 双seed平均后按arm汇总，年份等权
    g = d.groupby(['arm', 'year'])[['ic', *[f'top{k}' for k in TOPS]]].mean().reset_index()
    print(f'\n=== 排序质量汇总（{args.group}，年等权，双seed平均）===')
    for arm, sub in g.groupby('arm'):
        line = f'{arm:10s} IC={sub.ic.mean():+.4f}'
        for k in TOPS:
            line += f'  Top{k}={sub[f"top{k}"].mean()*100:+.3f}pp'
        print(line)
    piv = g.pivot(index='year', columns='arm', values='ic')
    base = 'gbdt' if 'gbdt' in piv.columns else piv.columns[0]
    print(f'\nIC差(相对 {base}):')
    for arm in piv.columns:
        if arm == base:
            continue
        delta = piv[arm]-piv[base]
        print(f'  {arm}-{base}: 年均={delta.mean():+.4f} 正年={int((delta>0).sum())}/{len(delta)}')
    print(f'产物: {out}/rank_quality_{args.group}.csv')


if __name__ == '__main__':
    main()
