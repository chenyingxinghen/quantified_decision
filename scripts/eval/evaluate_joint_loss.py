"""只读 joint_loss_v1 档案；排序、头部、分层与配对不确定性。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS, DIAGNOSTIC_YEARS
from core.data.calendar import trading_calendar
from core.eval.fold_archive import file_sha, read_json, write_json
from core.labels.return_path import BAR_COLUMNS, build_return_paths
from scripts.experiments.train_joint_loss import OUT, SOURCE_FILES

METRICS = ['ic', 'top5', 'top20', 'top50']


def daily_metrics(universe, score, label, direction):
    rows = []
    for date, ids in universe.groupby('date', sort=True).indices.items():
        ids = np.asarray(ids)
        s, y = score[ids], label[ids]
        valid = np.isfinite(y)
        if valid.sum() < 50:
            continue
        ys, ss = y[valid], s[valid]
        ic = float(np.corrcoef(rankdata(ss), rankdata(ys))[0, 1])
        order = np.lexsort((universe.code.iloc[ids].astype(str).to_numpy(), -s))
        valid_order = order[valid[order]]
        record = {'date': date, 'regime': direction[date], 'ic': ic, 'n_label': int(valid.sum())}
        for k in (5, 20, 50):
            picked = y[order[:k]]
            observed = np.isfinite(picked)
            record[f'top{k}'] = float(picked[observed].mean()-ys.mean()) if observed.any() else np.nan
            record[f'coverage{k}'] = float(observed.mean())
            record[f'legacy_top{k}'] = float(y[valid_order[:k]].mean()-ys.mean())
        rows.append(record)
    return pd.DataFrame(rows)


def annual_ci(values):
    x = np.asarray(values, dtype=float)
    mean = x.mean()
    se = x.std(ddof=1)/np.sqrt(len(x))
    half = student_t.ppf(.975, len(x)-1)*se
    p = 2*student_t.sf(abs(mean/se), len(x)-1) if se else float(mean == 0)
    return {'mean': float(mean), 'median': float(np.median(x)), 'positive_years': int((x>0).sum()),
            'years': len(x), 'ci_low': float(mean-half), 'ci_high': float(mean+half), 'p': float(p)}


def block_ci(groups, block, repeats=2000):
    rng = np.random.default_rng(71027)
    sampled = []
    for x in groups:
        x = np.asarray(x, dtype=float)
        if not len(x) or not np.isfinite(x).all():
            raise ValueError('paired block bootstrap requires complete finite daily differences')
        starts = rng.integers(0, len(x), size=(repeats, int(np.ceil(len(x)/block))))
        ids = (starts[..., None] + np.arange(block)) % len(x)
        sampled.append(x[ids.reshape(repeats, -1)[:, :len(x)]].mean(axis=1))
    boot = np.mean(sampled, axis=0)
    lo, hi = np.quantile(boot, [.025, .975])
    return {'low': float(lo), 'high': float(hi), 'repeats': repeats}


def bh(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty(len(p)); result[order] = adjusted.clip(0, 1)
    return result


def summarize(daily):
    annual_seed = daily.groupby(['year', 'arm', 'seed'])[METRICS].mean().reset_index()
    annual = annual_seed.groupby(['year', 'arm'])[METRICS].mean().reset_index()
    paired = []
    for arm in ('huber', 'mixed'):
        left = daily[daily.arm.eq(arm)]
        right = daily[daily.arm.eq('mse')]
        m = left.merge(right, on=['year', 'date', 'seed', 'regime'], suffixes=('_new', '_base'), validate='one_to_one')
        if len(m) != len(left) or len(m) != len(right):
            raise ValueError('paired dates differ')
        for metric in METRICS:
            m[metric] = m[f'{metric}_new'] - m[f'{metric}_base']
        p = m[['year', 'date', 'seed', 'regime', *METRICS]].copy()
        p['arm'] = arm
        paired.append(p)
    pairs = pd.concat(paired, ignore_index=True)
    # Average seeds on exactly the same date before annual and block summaries.
    counts = pairs.groupby(['arm', 'year', 'date']).seed.nunique()
    if not counts.eq(len(DIAGNOSTIC_SEEDS)).all():
        raise ValueError('incomplete paired seeds')
    day = pairs.groupby(['arm', 'year', 'date', 'regime'])[METRICS].mean().reset_index()
    summary = {}
    tests = []
    for arm in ('huber', 'mixed'):
        sub = day[day.arm.eq(arm)]
        summary[arm] = {}
        for metric in METRICS:
            years = sub.groupby('year')[metric].mean()
            rec = annual_ci(years)
            rec['without_2015'] = annual_ci(years.drop(index=2015))
            rec['without_2021_2022'] = annual_ci(years.drop(index=[2021, 2022]))
            rec['blocks'] = {str(b): block_ci([g[metric].to_numpy() for _, g in sub.groupby('year')], b)
                             for b in (20, 30, 40)}
            rec['regimes'] = {regime: annual_ci(g.groupby('year')[metric].mean())
                              for regime, g in sub.groupby('regime')}
            summary[arm][metric] = rec
            if metric in ('ic', 'top5'):
                tests.append((arm, metric, rec['p']))
    for (arm, metric, _), q in zip(tests, bh([p for _, _, p in tests]), strict=True):
        summary[arm][metric]['q'] = float(q)
    for arm in summary:
        summary[arm]['broad_improvement'] = all(
            summary[arm][metric]['mean'] > 0 and summary[arm][metric]['q'] < .05
            and all(r['mean'] > 0 for r in summary[arm][metric]['regimes'].values())
            for metric in ('ic', 'top5'))
    return annual_seed, annual, pairs, summary


def main():
    cal = pd.Index(trading_calendar())
    cal = cal[cal <= cfg.SPLIT['val_end']]
    rows = []
    bindings = {}
    source_sha = {p: file_sha(cfg.ROOT/p) for p in SOURCE_FILES}
    for year in DIAGNOSTIC_YEARS:
        folder = OUT/str(year)
        binding = read_json(folder/'binding.json')
        if binding['sources'] != source_sha:
            raise ValueError('training source changed since archive')
        bindings[str(year)] = binding
        universe = pd.read_parquet(folder/'universe.parquet')
        # Never read next-year/OOS quotes beyond the development hard cap.
        years = range(year, min(year+1, 2024)+1)
        bars = pd.concat([pd.read_parquet(cfg.CLEAN_DIR/f'daily_{y}.parquet',
                         columns=[*BAR_COLUMNS, 'pctChg']) for y in years], ignore_index=True)
        axis = cal[cal <= f'{min(year+1, 2024)}-12-31']
        labels = build_return_paths(bars, axis, start=f'{year}-01-01', end=str(universe.date.max()),
                                   label_end=str(axis[-1]), horizon=10, terminal_only=True)
        y = universe.merge(labels[['date', 'code', 'r_10']], on=['date', 'code'],
                           how='left', validate='one_to_one').r_10.to_numpy(float)
        now = universe.merge(bars[['date', 'code', 'pctChg']], on=['date', 'code'],
                             how='left', validate='one_to_one')
        direction = now.groupby('date').pctChg.mean().map(lambda v: 'up' if v > 0 else 'down').to_dict()
        for arm in ('mse', 'huber', 'mixed'):
            for seed in DIAGNOSTIC_SEEDS:
                manifest = read_json(folder/f'{arm}_s{seed}.json')
                if manifest['binding'] != binding:
                    raise ValueError('arm binding mismatch')
                for name, sha in manifest['files'].items():
                    if Path(name).name != name or file_sha(folder/name) != sha:
                        raise ValueError(f'archive hash mismatch {year}/{name}')
                score = np.load(folder/f'{arm}_s{seed}.npy', allow_pickle=False)
                if score.shape != y.shape or not np.isfinite(score).all():
                    raise ValueError('invalid score coverage')
                d = daily_metrics(universe, score, y, direction)
                d['year'], d['arm'], d['seed'] = year, arm, seed
                rows.append(d)
        print(f'{year}: evaluated', flush=True)
    daily = pd.concat(rows, ignore_index=True)
    annual_seed, annual, pairs, summary = summarize(daily)
    target = OUT/'evaluation'
    target.mkdir(exist_ok=True)
    daily.to_parquet(target/'daily.parquet', index=False)
    pairs.to_parquet(target/'paired_daily.parquet', index=False)
    annual_seed.to_csv(target/'annual_seed.csv', index=False)
    annual.to_csv(target/'annual.csv', index=False)
    write_json(target/'summary.json', summary)
    write_json(target/'binding.json', {'folds': bindings, 'development_quote_cap': cfg.SPLIT['val_end'],
               'evaluation_source_sha': file_sha(Path(__file__)), 'bootstrap': 'circular within-year date blocks'})
    print(annual.groupby('arm')[METRICS].mean().to_string(), flush=True)
    for arm, rec in summary.items():
        print(arm, 'broad improvement:', rec['broad_improvement'])
        for metric in METRICS:
            r = rec[metric]
            print(metric, 'delta', r['mean'], 'positive years', r['positive_years'],
                  'CI', (r['ci_low'], r['ci_high']), 'q', r.get('q'))


if __name__ == '__main__':
    main()
