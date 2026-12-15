"""Tabulate direct score gradients, paired validation diagnostics and original head exposure."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from core.eval.fold_archive import file_sha, write_json
from scripts.eval import audit_r10_score_grad as grad
from scripts.eval import replay_r10_tail_scores as replay

OUT = grad.refs.ROOT / 'r10_tail_diagnostics_v1'


def matches(data):
    """Only compare different outcomes on the same day. Average days, not all pairs."""
    rows = []
    for (year,date), day in data.groupby(['year','date']):
        up = day.r_10.ge(.10).to_numpy()
        gone = day.r10_reason.eq('delisted').to_numpy()
        vol = day.vol.to_numpy()
        for name, down in [('delist',gone), ('loss',day.r_10.le(-.10).to_numpy() & ~gone)]:
            if not (up.any() and down.any()):
                continue
            u, v = vol[up,None], vol[down]
            similar = (np.minimum(u,v)>0) & (np.maximum(u,v)<=1.1*np.minimum(u,v))
            for matched, mask in [(False,np.ones_like(similar)),(True,similar)]:
                if not mask.any():
                    continue
                rec = dict(year=year,date=date,group=name,matched=matched,pairs=mask.sum(),
                           stocks=day.code.to_numpy()[down][mask.any(axis=0)])
                for key in ['cs49','extra','k7','k27','close','log_mktcap_cs','vol']:
                    val = day[key].to_numpy(float)
                    diff = val[up,None]-val[down]
                    if key == 'vol':  # How far would simply preferring less volatility get us?
                        diff = -diff
                    observed = diff[mask & np.isfinite(diff)]
                    rec[key] = ((observed>0)+.5*(observed==0)).mean() if len(observed) else np.nan
                rec['k20h5'] = .5*(rec['k7']+rec['k27'])
                rows.append(rec)
    df = pd.DataFrame(rows)
    by = df.groupby(['year','group','matched'])
    means = by[['cs49','extra','k20h5','close','log_mktcap_cs','vol']].mean()
    counts = by.agg(days=('date','size'), pairs=('pairs','sum'), cap_days=('log_mktcap_cs','count'),
                    down_codes=('stocks',lambda s:len(np.unique(np.concatenate(s.tolist())))))
    return counts.join(means).reset_index(), df.drop(columns='stocks')


def head_counts(data,head):
    # Codes break score ties consistently with the original probe's high/low baskets.
    data = data.sort_values(['date','code']).copy()
    g = data.groupby('date').cs49
    data['low'] = g.rank(ascending=False,method='first') > g.transform('size')-g.transform('size')//5
    z = head.merge(data,on=['year','date','code'],how='left',validate='m:1')
    if z.low.isna().any() or not z.delisted.eq(z.r10_reason.eq('delisted')).all():
        raise ValueError('head alignment')
    np.testing.assert_allclose(z.r10,z.r_10)
    z['group'] = np.select([z.delisted,z.r10.ge(.1),z.r10.le(-.1),z.r10.isna()],
                           ['delist','gain','loss','missing'],'middle')
    return z.groupby(['year','group']).agg(n=('low','size'),low=('low','sum'),codes=('code','nunique')).reset_index()


def gradients(d):
    d = d.assign(absolute=d.total.abs(),zero=d.total.eq(0),pos=d.total.gt(0),energy_ok=d.energy.notna(),
                 uniform_total=d.e+d.uniform+d.h, hminus=d.h.lt(0), shift=d.k-d.uniform)
    tail = d[d.extreme]
    groups = {'all_tail':tail, 'tail':tail, 'top5':tail[tail.pred_rank<=5], 'outside5':tail[tail.pred_rank>5],
              '10to20':tail[tail.y.abs().ge(.1)&tail.y.abs().lt(.2)],
              'best20':d[d.best], 'worst20':d[d.worst]}
    fields = ['energy_ok','zero','pos','e','k','uniform','shift','h','total','uniform_total','absolute','path10']
    rows = []
    for scope,z in groups.items():
        parts = z.groupby('group') if scope in ('tail','top5','outside5','10to20') else [('all',z)]
        for label,x in parts:
            rows.append(dict(scope=scope,group=label,n=len(x),energy_n=x.energy_ok.sum(),hminus=x.hminus.sum(),
                             **x[fields].mean().to_dict()))
    return pd.DataFrame(rows)


def verify(folder):
    m = grad.rep.coverage.verify(folder)
    for p,h in m['inputs'].items():
        if file_sha(Path(p))!=h:
            raise ValueError(p)


def main():
    if (OUT/'complete.json').exists():
        verify(OUT)
        return
    sources = [Path(__file__)]
    for folder in [grad.OUT,replay.OUT,replay.probe.OUT,replay.six.OUT]:
        verify(folder)
        sources.append(folder/'complete.json')
    pred = pd.read_parquet(replay.probe.OUT/'predictions.parquet')
    scores = pd.read_parquet(replay.OUT/'scores.parquet')
    d = pred.merge(scores,how='left',on=['date','code'],validate='1:1')
    if d[['k7','k27','cs49','extra','vol']].isna().any().any():
        raise ValueError('missing scores')
    table, daily = matches(d)
    head = pd.read_csv(replay.six.OUT/'tail_head.csv',dtype={'code':str})
    counts = head_counts(d,head[head.arm.eq('K20H5')&head.year.isin(replay.probe.YEARS)])
    results = []
    for mode in ('fixed','replay'):
        for year in (2020,2022):
            for seed in (7,27):
                frame = pd.read_parquet(grad.OUT/f'{mode}_{year}_{seed}.parquet')
                results.append(gradients(frame).assign(mode=mode,year=year,seed=seed))
    stats = pd.concat(results,ignore_index=True)
    means = stats.drop(columns=['year','seed']).groupby(['mode','scope','group']).mean().reset_index()
    OUT.mkdir(exist_ok=True)
    outputs = {}
    for key,frame in [('pairs',table),('days',daily),('heads',counts),('gradients',stats),('mean',means)]:
        p = OUT/f'{key}.csv'
        frame.to_csv(p,index=False)
        outputs[p.name] = file_sha(p)
    write_json(OUT/'complete.json',dict(complete=True,inputs={str(p):file_sha(p) for p in sources},outputs=outputs))
    print(table.round(4).to_string(index=False))
    print(counts.to_string(index=False))
    print(means[means['mode'].eq('fixed')|means.scope.isin(['tail','all_tail'])].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
