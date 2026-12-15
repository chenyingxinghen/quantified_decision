"""Reconstruct sampled R10 pairs and measure coverage of the full pool's true leaders."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from config.research import DIAGNOSTIC_BATCH_DAYS
from core.eval.fold_archive import read_json, file_sha, write_json
from scripts.experiments import train_r10_coverage as train

f = train.f
OUT = train.OUT.parent/'r10_coverage_draws_v1'


def panels_for(year):
    panels, work = [], []
    for i,y in enumerate(range(2010,year)):
        data = pd.read_parquet(f.ref.TARGET_ROOT/str(year)/f'train_{y}.parquet',columns=['date','r_10','common'])
        target = data.r_10.to_numpy(float)
        all_days = list(data.groupby('date',sort=False).indices.values())
        common = data.common.to_numpy(bool)
        full_days = [a[np.isfinite(target[a])] for a in all_days]
        old_days = [a[common[a]] for a in all_days]
        truth = np.stack([f.attention(target,full_days,k) for k in (5,50)])
        panels.append((target,truth,full_days,old_days))
        work.extend((i,slice(a,a+DIAGNOSTIC_BATCH_DAYS)) for a in range(0,len(all_days),DIAGNOSTIC_BATCH_DAYS))
    return panels,work


def replay(year,seed,full,panels,work):
    rng = np.random.default_rng(seed)
    pair_rng = np.random.default_rng(seed+100003)
    masks,seen = [], []
    for target,truth,whole,old in panels:
        masks.append(f.attention(target,whole if full else old,50))
        seen.append(np.zeros(len(target),dtype=bool))
    totals = sum((truth.sum(axis=1) for _,truth,_,_ in panels))
    results = []
    for epoch in range(1,9):
        counts = np.zeros(4,dtype=int)
        covered = np.zeros(2)
        cross_covered = np.zeros(2)
        for j in rng.permutation(len(work)):
            i,ds = work[j]
            target,truth,whole,old = panels[i]
            days = (whole if full else old)[ds]
            (a,b,_,_),c = f.make_pairs(target,days,masks[i],pair_rng)
            counts += c
            # Each day belongs to only one block. Count each stock at most once per day.
            hit = np.unique(np.concatenate([a,b]))
            seen[i][hit] = True
            covered += truth[:,hit].sum(axis=1)
            cross = masks[i][a] != masks[i][b]
            cross_hit = np.unique(np.concatenate([a[cross],b[cross]]))
            cross_covered += truth[:,cross_hit].sum(axis=1)
        root = train.OUT if full else f.OUT
        p = root/str(year)/f'k50_s{seed}_e{epoch:02}.json'
        if counts.tolist() != read_json(p)['counts']:
            raise ValueError(p)
        cumulative = sum((panel[1][:,hit].sum(axis=1) for panel,hit in zip(panels,seen,strict=True)))
        row = dict(year=year,seed=seed,pool='full' if full else 'common',epoch=epoch,
                   crosses=counts[2]/counts[0], days=counts[0])
        for name,values in [('hit',covered),('cross',cross_covered),('cumulative',cumulative)]:
            row[name+'_5'],row[name+'_50'] = values/totals
        results.append(row)
    return results


def main():
    train.verify(train.OUT,'files')
    train.verify(f.OUT,'files')
    train.verify(f.ref.TARGET_ROOT)
    rows = []
    for year in f.base.YEARS:
        panels,work = panels_for(year)
        for seed in f.base.SEEDS:
            for full in (False,True):
                rows.extend(replay(year,seed,full,panels,work))
    frame = pd.DataFrame(rows)
    print(frame.groupby(['year','pool'])[['crosses','hit_5','hit_50','cross_5','cross_50']].mean().to_string())
    print(frame.query('epoch==8').groupby(['year','pool'])[['cumulative_5','cumulative_50']].mean().to_string())
    OUT.mkdir()
    frame.to_csv(OUT/'draws.csv',index=False)
    inputs = [Path(__file__), train.OUT/'complete.json',f.OUT/'complete.json',f.ref.TARGET_ROOT/'complete.json']
    write_json(OUT/'complete.json',dict(complete=True,inputs={str(p):file_sha(p) for p in inputs},
               outputs={'draws.csv':file_sha(OUT/'draws.csv')}))


if __name__=='__main__':
    main()
