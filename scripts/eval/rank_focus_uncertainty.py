"""Exploratory uncertainty for the paired R10 focus screen, resampling trading dates."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from core.eval.fold_archive import read_json, file_sha, write_json
from scripts.eval.audit_rank_focus import OUT as SOURCE, INDEX, f

OUT = SOURCE.parent/'rank_focus_uncertainty_v1'


def bootstrap(daily, block, repeats=10000):
    rng = np.random.default_rng(20261214)
    gains = []
    for _, group in daily.groupby('year'):
        table = group.pivot(index=['date','seed'], columns='k', values='net_excess')
        if not table.columns.tolist() == [0,*f.LEVELS] or group.seed.nunique()!=2:
            raise ValueError('missing arm or seed')
        diff = table.sub(table[0], axis=0).drop(columns=0)
        diff.loc[table.isna().any(axis=1)] = np.nan
        cube = diff.unstack('seed').to_numpy().reshape(-1,len(f.LEVELS),2)
        # Draw the same date blocks for both seeds and all models. Missing days stay missing.
        n = len(cube)
        samples = []
        for start in range(0,repeats,250):
            starts = rng.integers(n,size=(min(250,repeats-start),(n+block-1)//block))
            positions = ((starts[:,:,None]+np.arange(block))%n).reshape(len(starts),-1)[:,:n]
            samples.append(np.nanmean(cube[positions],axis=1).mean(axis=-1))
        gains.append(np.concatenate(samples))
    return np.mean(gains,axis=0)


def main():
    manifest = read_json(SOURCE/'complete.json')
    if not manifest['complete'] or any(file_sha(SOURCE/name)!=digest for name,digest in manifest['outputs'].items()):
        raise ValueError('source drift')
    d = pd.read_parquet(SOURCE/'daily.parquet')
    live = d.loc[d['mode']=='live']
    result = []
    for block in [10,20]:
        draws = bootstrap(live,block)
        lo, hi = np.quantile(draws,[.025,.975],axis=0)
        for j,k in enumerate(f.LEVELS):
            result.append(dict(k=k,block=block,lower=lo[j],upper=hi[j]))
    cols = [f'{metric}_{k}' for metric in ['gap90','win90'] for k in f.LEVELS]
    common = live.pivot(index=INDEX,columns='k',values=cols).dropna()
    groups = common.groupby(level=[0,1]).mean()
    print(pd.DataFrame(result).to_string(index=False))
    print('cross-scale shared observations',len(common))
    OUT.mkdir()
    groups.to_csv(OUT/'same_dates.csv')
    pd.DataFrame(result).to_csv(OUT/'intervals.csv',index=False)
    write_json(OUT/'complete.json',dict(complete=True,inputs={str(p):file_sha(p) for p in
               [Path(__file__),SOURCE/'complete.json']},outputs={p.name:file_sha(p) for p in OUT.iterdir()}))


if __name__=='__main__':
    main()
