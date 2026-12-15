"""Reproduce the eight epochs of Bottom20 pair exposure on CPU, using settlement reasons."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from core.eval.fold_archive import file_sha, read_json, write_json
from core.models.annual_fit import BATCH_DAYS
from scripts.experiments import train_r10_boundary_supervision as run

rep, f = run.rep, run.f
OUT = run.OUT.parent / 'r10_boundary_exposure_v1'
KEY = ['date', 'code']


def panels(year, folder):
    cal = pd.Index(rep.trading_calendar())
    start = cal.searchsorted(f'{year}-01-01')
    audit = read_json(folder/'label_audit.json')
    work, events = [], []
    for i, sy in enumerate(range(2010, year)):
        end = min(cal[start-8], cal[cal.str.startswith(str(sy))][-3])
        keys = pd.read_parquet(rep.cfg.FEATURES_DIR/f'features_{sy}.parquet', columns=KEY,
                               filters=[('date','<=',end)])
        tradable = pd.read_parquet(rep.cfg.CLEAN_DIR/f'daily_{sy}.parquet', columns=KEY,
                                   filters=[('is_tradable','==',1),('date','<=',end)])
        keys = keys.merge(tradable, on=KEY, validate='1:1').sort_values(KEY, ignore_index=True)
        lab = run.settled.r10.load_r10(keys, cal, cal[start-1])
        if lab.r10_reason.value_counts().to_dict() != audit[i]['path']['r10_reasons']:
            raise ValueError((year,sy,'settlement mismatch'))
        gone = lab.r10_reason.eq('delisted').to_numpy()
        y = lab.r_10.to_numpy(float)
        np.testing.assert_array_equal(gone, y == -.5)
        events.append(lab.loc[gone,KEY].assign(panel=i, row=np.flatnonzero(gone)))
        days = list(lab.groupby('date', sort=False).indices.values())
        ids = [a[np.isfinite(y[a])] for a in days]
        top, bottom = f.attention(y,ids,20), f.attention(-y,ids,20)
        for j in range(0,len(days),BATCH_DAYS):
            work.append((i, y, ids[j:j+BATCH_DAYS], top, bottom, gone))
    return work, pd.concat(events, ignore_index=True)


def replay(year, seed, folder, work, events):
    order, pairs = np.random.default_rng(seed), np.random.default_rng(seed+100003)
    hits = dict.fromkeys(zip(events.panel,events.row),0)
    digest = file_sha(folder/'binding.json')
    records = []
    for epoch in range(1,rep.EPOCHS+1):
        total = np.zeros(4,dtype=np.int64)
        seen = set()
        count = 0
        for j in order.permutation(len(work)):
            i,y,ids,top,bottom,gone = work[j]
            (a,b,sign,_), stats = f.make_pairs(y,ids,top,pairs)
            total += stats
            cross = bottom[a] != bottom[b]
            count += int(cross.sum())
            for side,loses in ((a,sign<0),(b,sign>0)):
                seen.update((i,int(v)) for v in side[cross & loses & gone[side]])
        for key in seen:
            hits[key] += 1
        ckpt = rep.restore(rep.checkpoint(folder,run.ARM_SYM,seed,epoch),digest)
        counts = [*total.tolist(),int(total[2]),count,len(seen)]
        if (counts != ckpt['counts'] or order.bit_generator.state != ckpt['rng']
                or pairs.bit_generator.state != ckpt['pair_rng']):
            raise ValueError((year,seed,epoch,counts,ckpt['counts']))
        records.append(dict(year=year,seed=seed,epoch=epoch,bottom_pairs=count,exposed=len(seen),
                            cumulative=sum(n>0 for n in hits.values()),total=len(hits)))
    print(records[-1],flush=True)
    return records,events.assign(year=year,seed=seed,epochs=[hits[k] for k in zip(events.panel,events.row)])


def main():
    if (OUT/'complete.json').exists():
        rep.coverage.verify(OUT)
        return
    inputs = {str(Path(__file__)):file_sha(Path(__file__))}
    rows, details = [], []
    for year in (2020,2022):
        folder = run.OUT/str(year)
        for p in [folder/'binding.json',folder/'label_audit.json',*folder.glob('K20H5_SYM*.pt')]:
            inputs[str(p)] = file_sha(p)
        work,events = panels(year,folder)
        for seed in rep.SEEDS:
            records,d = replay(year,seed,folder,work,events)
            rows.extend(records)
            details.append(d)
        del work
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
    pd.concat(details,ignore_index=True).to_parquet(OUT/'events.parquet',index=False)
    write_json(OUT/'complete.json',dict(complete=True,inputs=inputs,outputs={name:file_sha(OUT/name)
                                         for name in ('summary.csv','events.parquet')}))


if __name__ == '__main__':
    main()
