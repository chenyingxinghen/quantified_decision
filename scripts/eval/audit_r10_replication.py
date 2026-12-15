"""Audit the expanded-year R10 A/C/D replication."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from core.eval.fold_archive import file_sha, read_json, write_json
from scripts.experiments import train_r10_replication as exp

ROOT = exp.OUT
OUT = ROOT.parent/'r10_replication_audit_v1'
INDEX = ['year','seed','date']
ARMS = ['A','C','D']
METRICS = ['net_excess','excess','r10_ic','down_ic','loss10','stop_loss_pnl','take_profit_pnl','time_stop_pnl',
           'gap90_50','hit_50','gap90_5','hit_5']

def effects(w):
    a,c,d=(w[k] for k in ARMS)
    return pd.DataFrame({'C-A':c-a,'D-C':d-c,'D-A':d-a})

def load_new():
    frames=[]
    for year in exp.YEARS:
        d=pd.read_parquet(ROOT/str(year)/'daily.parquet')
        if set(d.arm)!=set(ARMS) or set(d.seed)!=set(exp.SEEDS): raise ValueError(year)
        frames.append(d)
    return pd.concat(frames,ignore_index=True)

def load_old():
    p=ROOT.parent/'r10_coverage_audit_v1'/'daily.parquet'
    d=pd.read_parquet(p)
    return d.loc[d.arm.isin(ARMS)].copy()

def paired(daily,metric):
    w=daily.pivot(index=INDEX,columns='arm',values=metric)[ARMS]
    w=w.dropna()
    return w

def summarize(daily):
    rows=[]
    for metric in METRICS:
        w=paired(daily,metric)
        e=effects(w)
        by=e.groupby(level=['year','seed']).mean()
        rows.append(dict(metric=metric,days=len(w),groups=len(by),years=by.index.get_level_values(0).nunique(),
                         **by.mean().to_dict()))
    detail=[]
    for metric in METRICS:
        w=paired(daily,metric); e=effects(w)
        detail.append(e.groupby(level=['year','seed']).mean().assign(metric=metric).reset_index())
    return pd.DataFrame(rows),pd.concat(detail,ignore_index=True)

def bootstrap(daily,metric,block,repeats=10000):
    w=paired(daily,metric); e=effects(w)
    vals=[]
    rng=np.random.default_rng(20261214)
    for year,g in e.groupby(level='year'):
        t=g.droplevel('year').unstack('seed')
        if t.shape[1] != 2*len(e.columns): raise ValueError('seed')
        x=t.to_numpy().reshape(len(t),len(e.columns),2)
        n=len(x); out=[]
        for off in range(0,repeats,250):
            starts=rng.integers(n,size=(min(250,repeats-off),(n+block-1)//block))
            idx=((starts[:,:,None]+np.arange(block))%n).reshape(len(starts),-1)[:,:n]
            out.append(np.nanmean(x[idx],axis=1).mean(axis=2))
        vals.append(np.concatenate(out))
    q=np.quantile(np.mean(vals,axis=0),[.025,.975],axis=0)
    return pd.DataFrame({'metric':metric,'block':block,'effect':e.columns,'lower':q[0],'upper':q[1]})

def main():
    new=load_new(); old=load_old(); all6=pd.concat([old,new],ignore_index=True)
    tables=[]
    for scope,d in [('new',new),('old',old),('all',all6)]:
        s,det=summarize(d);s.insert(0,'scope',scope);det.insert(0,'scope',scope)
        tables.append((s,det))
    summary=pd.concat([x[0] for x in tables],ignore_index=True)
    detail=pd.concat([x[1] for x in tables],ignore_index=True)
    intervals=pd.concat([bootstrap(new,m,b) for m in ['net_excess','excess','r10_ic','down_ic'] for b in (10,20)],ignore_index=True)
    # Direction gates are only evaluated on the independent expanded folds.
    nd=detail.query('scope=="new"')
    gates=[]
    for metric in ['net_excess','excess','r10_ic']:
        x=nd[nd.metric.eq(metric)]
        for effect in ['D-C','D-A']:
            values=x.set_index(['year','seed'])[effect].groupby(level=0).mean()
            gates.append(dict(metric=metric,effect=effect,positive_years=int((values>0).sum()),years=len(values),
                              mean=float(values.mean())))
    gate=pd.DataFrame(gates)
    OUT.mkdir(exist_ok=True)
    for name,frame in [('summary',summary),('detail',detail),('intervals',intervals),('gate',gate)]: frame.to_csv(OUT/f'{name}.csv',index=False)
    meta={'complete':True,'inputs':{str(ROOT/'complete.json'):file_sha(ROOT/'complete.json'),
                                    str(ROOT.parent/'r10_coverage_audit_v1'/'complete.json'):file_sha(ROOT.parent/'r10_coverage_audit_v1'/'complete.json'),
                                    str(Path(__file__)):file_sha(Path(__file__))},
          'outputs':{p.name:file_sha(p) for p in OUT.iterdir() if p.is_file()}}
    write_json(OUT/'complete.json',meta)
    print(summary.query('metric in ["net_excess","excess","r10_ic","down_ic","loss10"]').to_string(index=False))
    print(gate.to_string(index=False))

if __name__=='__main__': main()
