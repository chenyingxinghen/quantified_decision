"""Evaluate all-mature R10 arms against both sealed common-pool controls."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.experiments import train_r10_coverage as train

f, prior = train.f, train.prior
OUT = train.OUT.parent/'r10_coverage_audit_v1'
INDEX = ['year','seed','date']
ARMS = ['A','B','C','D']
METRICS = ['net_excess','net','gross_excess','excess','r10_ic','energy_ic','down_ic',
           'coverage','filled','blocked','loss10','stop_loss','take_profit','time_stop',
           'stop_loss_pnl','take_profit_pnl','time_stop_pnl','hold','gap_50','gap90_50',
           'win90_50','hit_50','random_hit_50','gap_5','win_5','hit_5']


def evaluate(year,folder,meta):
    fold = f.base.Fold(year,folder)
    for name in ('norms.json','label_audit.json','validation_universe.parquet'):
        if file_sha(folder/name) != file_sha(train.OUT/str(year)/name):
            raise ValueError(name)
    p = f.ref.SCREEN/f'labels_{year}.parquet'
    if file_sha(p) != read_json(p.parent/'complete.json')['outputs'][p.name]:
        raise ValueError(p)
    labels = pd.read_parquet(p).set_index(prior.exits.KEY)
    if not labels.index.equals(pd.MultiIndex.from_frame(fold.panels[-1].panel.raw.keys[prior.exits.KEY])):
        raise ValueError('label alignment')
    pool = labels.groupby(level='date')[['net','gross','r_10']].mean()
    for seed in f.base.SEEDS:
        for k,arm in zip(train.ARMS,['C','D'],strict=True):
            p = train.OUT/str(year)/f'k{k}_s{seed}_e08.pt'
            saved,_ = train.load(p,meta,year,seed,k,8)
            for mode in ('live','off'):
                model = f.ref.trial.Context(mode).cuda()
                model.load_state_dict(saved['state_dict'])
                daily = prior.measure(model,fold,labels,pool)
                print(year,seed,arm,mode,len(daily),flush=True)
                yield daily.assign(year=year,seed=seed,mode=mode,k=k,arm=arm)
                del model


def effects(w):
    a,b,c,d = (w[k] for k in ARMS)
    return pd.DataFrame({'B-A':b-a,'D-C':d-c,'C-A':c-a,'D-B':d-b,'D-A':d-a,
                         'interaction':(d-c)-(b-a)})


def paired(daily,metric):
    wide = daily.pivot(index=INDEX,columns=['mode','arm'],values=metric).astype(float)
    live = wide['live'][ARMS].copy()
    live.loc[live.isna().any(axis=1)] = np.nan
    both = wide.dropna()
    return live, both['live'][ARMS]-both['off'][ARMS]


def bootstrap(live,block,repeats=10000):
    rng = np.random.default_rng(20261214)
    draws = []
    for _,g in effects(live).groupby(level='year'):
        # Time blocks use the original calendar, sharing draws across seeds and model arms.
        table = g.droplevel('year').unstack('seed')
        if table.shape[1]!=2*len(g.columns):
            raise ValueError('seed mismatch')
        x = table.to_numpy().reshape(len(table),len(g.columns),2)
        n = len(x)
        batches = []
        for offset in range(0,repeats,250):
            starts = rng.integers(n,size=(min(250,repeats-offset),(n+block-1)//block))
            idx = ((starts[:,:,None]+np.arange(block))%n).reshape(len(starts),-1)[:,:n]
            batches.append(np.nanmean(x[idx],axis=1).mean(axis=2))
        draws.append(np.concatenate(batches))
    ci = np.quantile(np.mean(draws,axis=0),[.025,.975],axis=0)
    return pd.DataFrame(dict(effect=g.columns,block=block,lower=ci[0],upper=ci[1]))


def summarize(daily):
    check = daily.pivot(index=INDEX,columns=['mode','arm'],values='top5')
    if check.isna().any().any() or set(check.columns)!=set((m,k) for m in ['live','off'] for k in ARMS):
        raise ValueError('unpaired signal days')
    rows, detail = [], []
    for metric in METRICS:
        live, switch = paired(daily,metric)
        for scope,frame in [('live',live.dropna()),('live_minus_off',switch)]:
            t = pd.concat([frame,effects(frame)],axis=1)
            groups = t.groupby(level=['year','seed'])
            summary = groups.mean()
            rows.append(dict(scope=scope,metric=metric,days=len(frame),groups=len(summary),
                             **summary.mean().to_dict()))
            detail.append(summary.assign(scope=scope,metric=metric,days=groups.size()).reset_index())
    live,_ = paired(daily,'net_excess')
    if live.dropna().groupby(level=['year','seed']).ngroups != 4:
        raise ValueError('missing primary group')
    delta = effects(live)
    months = delta.index.get_level_values('date').str[:7]
    omitted = pd.DataFrame([dict(omitted=m,**delta[months!=m].groupby(level=[0,1]).mean().mean().to_dict())
                            for m in months.unique()])
    cis = pd.concat([bootstrap(live,b) for b in (10,20)],ignore_index=True)
    return dict(summary=pd.DataFrame(rows),detail=pd.concat(detail,ignore_index=True),
                omit_month=omitted,intervals=cis)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(f.ref.LOCK):
        meta = train.snapshot()
        if meta != read_json(train.OUT/'binding.json'):
            raise ValueError('coverage binding')
        manifest = train.verify(train.OUT,'files')
        for year in f.base.YEARS:
            for seed in f.base.SEEDS:
                for epoch in range(1,9):
                    for k in train.ARMS:
                        p = train.OUT/str(year)/f'k{k}_s{seed}_e{epoch:02}.pt'
                        if read_json(p.with_suffix('.json'))['sha'] != manifest['files'][str(p.relative_to(train.OUT))]:
                            raise ValueError(p)
        prior_days = pd.read_parquet(prior.OUT/'daily.parquet')
        old = prior_days.loc[prior_days.k.isin(train.ARMS)].copy()
        old['arm'] = old.k.map({0:'A',50:'B'})
        frames = [old]
        for year in f.base.YEARS:
            with TemporaryDirectory() as tmp:
                frames.extend(evaluate(year,Path(tmp),meta))
            torch.cuda.empty_cache()
        daily = pd.concat(frames,ignore_index=True)
        if daily.groupby(INDEX).market10.nunique(dropna=False).max()!=1:
            raise ValueError('different market reference')
        tables = summarize(daily)
        OUT.mkdir()
        daily.to_parquet(OUT/'daily.parquet',index=False)
        for key,table in tables.items():
            table.to_csv(OUT/f'{key}.csv',index=False)
        inputs = {str(p):file_sha(p) for p in [Path(__file__),train.OUT/'complete.json',prior.OUT/'complete.json']}
        write_json(OUT/'complete.json',dict(complete=True,inputs=inputs,outputs={p.name:file_sha(p) for p in OUT.iterdir()}))
        print(tables['summary'].query('metric=="net_excess"').to_string(index=False))


if __name__=='__main__':
    main()
