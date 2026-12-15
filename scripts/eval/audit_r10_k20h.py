"""Evaluate the K20H5 comparison plan on the two sealed development folds."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from core.eval.fold_archive import file_sha, read_json, write_json
from scripts.experiments import train_r10_k20h as train

OUT = train.OUT.parent/'r10_k20h_audit_v1'
KEYS = ['year', 'seed', 'date']
METRICS = ['r10_ic', 'excess', 'net_excess', 'loss10', 'down_ic']
CONTROLS = ['K20', 'D', 'H']


def load():
    inputs = {str(p):file_sha(p) for p in (Path(__file__), train.PLAN)}
    frames = []
    for root, years, arms in [(train.OUT, (2014, 2018), [train.ARM]),
                              (train.head.OUT, (2014, 2018), ['K20', 'H']),
                              (train.head.CONTROL, (None,), ['D'])]:
        for year in years:
            folder = root if year is None else root/str(year)
            train.head.cov.verify(folder)
            inputs[str(folder/'complete.json')] = file_sha(folder/'complete.json')
            if root == train.OUT:
                binding = read_json(folder/'binding.json')
                for p in [train.PLAN, train.head.OUT/str(year)/'complete.json', train.head.CONTROL/'complete.json']:
                    if binding['hashes'][str(p)] != file_sha(p):
                        raise ValueError(p)
            d = pd.read_parquet(folder/'daily.parquet')
            frames.append(d.loc[d.arm.isin(arms) & d['mode'].eq('live'), KEYS+METRICS+['arm','market10','top5']])
    return pd.concat(frames, ignore_index=True), inputs


def paired(d):
    w = d.pivot(index=KEYS, columns='arm', values=METRICS+['market10','top5']).sort_index()
    if (w.top5.isna().any().any() or set(w.top5.columns) != {*CONTROLS, train.ARM}
            or w.market10.nunique(axis=1, dropna=False).max() != 1):
        raise ValueError('unpaired data')
    values = w[METRICS].astype(float)
    scale = np.where(values.columns.get_level_values(0).isin(['excess','net_excess','loss10']), 100., 1.)
    values = values.mul(scale, axis=1)
    new = values.xs(train.ARM, level='arm', axis=1)
    return pd.concat({arm:new-values.xs(arm, level='arm', axis=1) for arm in CONTROLS}, axis=1)


def bootstrap(effects, repeats=10000):
    rng = np.random.default_rng(20261214)
    samples = []
    for _, frame in effects.groupby(level=0):
        t = frame.droplevel('year').unstack('seed')
        n = len(t)
        x = t.to_numpy().reshape(n, len(effects.columns), 2)
        batches = []
        for offset in range(0, repeats, 250):
            starts = rng.integers(n, size=(min(250, repeats-offset), (n+19)//20, 1))
            ix = ((starts + np.arange(20)) % n).reshape(len(starts), -1)[:, :n]
            batches.append(np.nanmean(x[ix], axis=1).mean(axis=2))
        samples.append(np.concatenate(batches))
    ci = np.quantile(np.mean(samples, axis=0), [.025, .975], axis=0)
    return pd.DataFrame(ci.T, index=effects.columns, columns=['lower','upper'])


def passes(detail):
    return bool(detail.r10_ic.mean() > 0 and detail.excess.mean() > 0
                and detail.excess.gt(0).sum() >= 3 and detail.loss10.mean() < 0)


def main():
    d, inputs = load()
    effects = paired(d)
    groups = effects.groupby(level=['year','seed']).mean()
    if set(groups.index) != {(y,s) for y in (2014,2018) for s in (7,27)} or groups.isna().any().any():
        raise ValueError('incomplete comparisons')
    summary = bootstrap(effects)
    summary['delta'] = groups.mean()
    summary['positive_groups'] = groups.gt(0).sum()
    summary['days'] = effects.count()
    summary.index.names = ['control','metric']
    passed = passes(groups['K20'])
    print(groups['K20'].round(7).to_string())
    print(summary.round(7).to_string())
    print('Candidate', passed)
    OUT.mkdir(exist_ok=True)
    summary.to_csv(OUT/'summary.csv')
    groups.columns.names = ['control', 'metric']
    groups.stack(level='control').to_csv(OUT/'groups.csv')
    write_json(OUT/'complete.json', dict(complete=True, candidate=passed, inputs=inputs,
               outputs={name:file_sha(OUT/name) for name in ('summary.csv','groups.csv')}))


if __name__ == '__main__':
    main()
