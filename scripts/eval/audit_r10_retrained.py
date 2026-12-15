"""Paired R10 retraining evaluation. Both sides use the settled validation labels."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.models.norm import NormStats
from scripts.eval import audit_r10_settled as prior
from scripts.eval.audit_r10_k20h import bootstrap
from scripts.experiments import train_r10_settled as train

rep, ref = train.rep, prior.ref
ROOT = train.OUT/'A_C_D_K20_K20H5'
OUT = train.OUT.parent/'r10_retrained_audit_v1'
KEY = ['date','code']
IDX = ['year','seed','date']
ARMS = ['A','C','D','K20','K20H5']
PAIRS = [(a,'old_'+a) for a in rep.ARMS] + [('D','A'),('K20H5','K20'),('K20H5','D')]


def positions(frame, lab):
    """Include every original pick in risk counts, even on incomplete days."""
    joined = frame.reset_index(drop=True)
    picks = joined[['date']].assign(code=joined.top5.str.split('|')).explode('code')
    if picks.reset_index().duplicated(['index','code']).any() or not picks.groupby(level=0).size().eq(5).all():
        raise ValueError('invalid top five')
    outcomes = lab.set_index(KEY).loc[pd.MultiIndex.from_frame(picks[KEY]),['r_10','r10_reason']]
    values = outcomes.r_10.to_numpy(float).reshape(-1,5)
    why = outcomes.r10_reason.to_numpy().reshape(-1,5)
    joined['unknown'] = (~np.isfinite(values)).sum(axis=1)
    joined['delisted'] = (why=='delisted').sum(axis=1)
    joined['resumed'] = (why=='resumed').sum(axis=1)
    market = lab.groupby('date').r_10.mean().reindex(joined.date).to_numpy()
    np.testing.assert_allclose(values.mean(axis=1)-market,joined.excess,atol=1e-6)
    return joined


def paired(daily, pairs=PAIRS):
    wide = daily.pivot(index=IDX,columns='arm',values=['ic','excess','delisted','unknown']).sort_index()
    if wide.unknown.isna().any().any():
        raise ValueError('missing model dates')
    details, effects = [], {}
    for arm, control in pairs:
        left, right = (wide.xs(a,axis=1,level='arm') for a in (arm,control))
        name = f'{arm}-{control}'
        diff = left-right
        diff['delist_effect'] = (-.1*diff.delisted).where(diff.excess.notna())
        diff['other_effect'] = diff.excess-diff.delist_effect
        effects[name] = diff[['ic','excess','delist_effect','other_effect']]
        for (year,seed), part in diff.groupby(level=['year','seed']):
            record = dict(pair=name,year=year,seed=seed,ic_days=part.ic.count(),
                          excess_days=part.excess.count(),positions=len(part)*5)
            for prefix,side in [('left',left),('right',right)]:
                sub = side.loc[part.index]
                record[prefix+'_ic'] = sub.ic.where(part.ic.notna()).mean()
                record[prefix+'_excess'] = sub.excess.where(part.excess.notna()).mean()
                record[prefix+'_delisted'] = sub.delisted.sum()
                record[prefix+'_unknown'] = sub.unknown.sum()
                record[prefix+'_paired_delisted'] = sub.delisted.where(part.excess.notna()).sum()
            details.append(record)
    return pd.DataFrame(details), pd.concat(effects,axis=1)


@torch.no_grad()
def ranks(folder, panel, bank, lab, frame, inputs):
    """Rank from 1 = highest. Percentile 100 = highest predicted score."""
    events = lab.r10_reason.eq('delisted').to_numpy()
    codes = lab.code.to_numpy(str)
    digest = file_sha(folder/'binding.json')
    result = []
    for (name,seed), days in frame.groupby(['arm','seed']):
        arm = name.removeprefix('old_')
        path = rep.checkpoint(folder,arm,seed,rep.EPOCHS)
        prior.check(folder,[path.name,path.with_suffix('.json').name],inputs)
        model = rep.f.ref.trial.Context('live').cuda()
        model.load_state_dict(rep.restore(path,digest)['state_dict'])
        model.eval()
        for day,row in zip(range(panel.days),days.sort_values('date').itertuples(),strict=True):
            ds = slice(day,day+1)
            s = panel.rows(ds)
            if lab.date.iat[s.start] != row.date:
                raise ValueError('unaligned replay')
            if not events[s].any():
                continue
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out = model.block_outputs(torch.as_tensor(panel.rank[s],device='cuda'),*bank.inputs(ds,s))
            score = out['score'].float().cpu().numpy()
            order = np.lexsort((codes[s],-score))
            if '|'.join(codes[s][order[:5]]) != row.top5 or not np.isfinite(score).all():
                raise ValueError(('replay mismatch',name,seed,row.date))
            for rank in np.flatnonzero(events[s][order]):
                result.append(dict(year=row.year,seed=seed,date=row.date,arm=name,code=codes[s][order[rank]],
                                   rank=rank+1,n=len(order),percentile=100*(1-rank/(len(order)-1))))
    return pd.DataFrame(result)


def load_year(year, inputs):
    current, old = ROOT/str(year),rep.OUT/str(year)
    for folder in (current,old):
        prior.check(folder,['labels.parquet','binding.json','norms.json','daily.parquet',
                            'validation_universe.parquet','label_audit.json'],inputs)
    for name in ['norms.json','validation_universe.parquet']:
        if file_sha(current/name)!=file_sha(old/name):
            raise ValueError(name)
    bound = read_json(current/'binding.json')
    if bound['arms'] != ARMS or bound['hashes'][str(train.PLAN)]!=file_sha(train.PLAN):
        raise ValueError('training plan')
    lab = pd.read_parquet(current/'labels.parquet')
    original = pd.read_parquet(old/'labels.parquet').drop(columns='r_10')
    if not lab[original.columns].equals(original):
        raise ValueError('changed universe or ATR')
    changes = pd.read_parquet(prior.OUT/f'changes_{year}.parquet')
    cols = KEY+['r_10','r10_date','r10_reason']
    if not lab.loc[lab.r10_reason.ne('scheduled'),cols].reset_index(drop=True).equals(changes[cols]):
        raise ValueError('changed settlement')
    columns = IDX+['arm','top5','excess','ic']
    before = pd.read_parquet(prior.OUT/'daily.parquet',columns=columns,filters=[('year','=',year)])
    before['arm'] = 'old_'+before.arm
    after = pd.read_parquet(current/'daily.parquet').rename(columns={'r10_ic':'ic'})[columns]
    daily = positions(pd.concat([before,after],ignore_index=True),lab)
    if set(after.arm)!=set(ARMS) or set(before.arm)!={'old_'+a for a in rep.ARMS}:
        raise ValueError('model grid')
    norms = {k:NormStats.from_dict(v) for k,v in read_json(current/'norms.json').items()}
    cal = pd.Index(ref.trading_calendar())
    raw = ref.load_annual_panel(cal[cal<=f'{year}-12-31'],year,ref.feature_columns())
    if not raw.raw.keys[KEY].reset_index(drop=True).equals(lab[KEY]):
        raise ValueError('panel alignment')
    panel = ref.TrainingPanel(raw,norms['rank'].transform(raw.raw.rank),len(raw.raw.parts))
    bank = ref.HistoryBank(panel,norms,torch.device('cuda'))
    frames = [ranks(folder,panel,bank,lab,frame,inputs) for folder,frame in [(old,before),(current,after)]]
    ranked = pd.concat(frames,ignore_index=True)
    if len(ranked)!=lab.r10_reason.eq('delisted').sum()*len(rep.SEEDS)*(len(ARMS)+len(rep.ARMS)):
        raise ValueError('incomplete delisting ranks')
    return daily,ranked


def main():
    if (OUT/'complete.json').exists():
        meta = rep.coverage.verify(OUT)
        for k,v in meta['inputs'].items():
            if file_sha(Path(k))!=v:
                raise ValueError(k)
        print(pd.read_csv(OUT/'summary.csv').to_string(index=False))
        return
    inputs = {str(p):file_sha(p) for p in (Path(__file__),Path(prior.__file__),train.PLAN,
              rep.cfg.ROOT/'scripts/eval/audit_r10_k20h.py')}
    prior.check(prior.OUT,['daily.parquet','changes_2020.parquet','changes_2022.parquet'],inputs)
    frames = [load_year(y,inputs) for y in (2020,2022)]
    daily, ranked = [pd.concat(parts,ignore_index=True) for parts in zip(*frames)]
    groups, effects = paired(daily)
    if set(groups[['year','seed']].itertuples(index=False,name=None))!={(y,s) for y in (2020,2022) for s in rep.SEEDS}:
        raise ValueError('incomplete years or seeds')
    stats = bootstrap(effects)
    stats.index.names = ['pair','metric']
    stats['delta'] = effects.groupby(level=['year','seed']).mean().mean()
    stats['n'] = effects.count()
    stats['positive_groups'] = effects.groupby(level=['year','seed']).mean().gt(0).sum()
    print(stats.round(7).to_string())
    OUT.mkdir(exist_ok=True)
    stats.to_csv(OUT/'summary.csv')
    groups.to_csv(OUT/'groups.csv',index=False)
    daily.to_parquet(OUT/'daily.parquet',index=False)
    ranked.to_parquet(OUT/'ranks.parquet',index=False)
    ranked.groupby(['year','seed','arm']).agg(n=('rank','size'),top5=('rank',lambda r:r.le(5).sum()),
           top20=('rank',lambda r:r.le(20).sum()),percentile=('percentile','mean')).to_csv(OUT/'delist.csv')
    write_json(OUT/'complete.json',dict(complete=True,inputs=inputs,outputs={p.name:file_sha(p)
               for p in OUT.iterdir() if p.suffix in ('.parquet','.csv')}))


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(rep.f.ref.LOCK):
        main()
