"""Paired six-year R10 audit. CPU reads sealed lists, GPU replays the full tail."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, read_json, file_sha, write_json
from core.models.norm import NormStats
from scripts.eval import audit_r10_tail_refs as refs
from scripts.eval.audit_r10_retrained import prior, ref, rep, bootstrap
from scripts.eval.replay_r10_head_risk import replace_top5

OUT = refs.ROOT / 'r10_six_tail_v1'
PLAN = refs.cfg.ROOT / 'docs/当前工作计划/R10六年复核与极端波动档诊断.md'
ARMS = ('A', 'K20H5')
IDX = ['year','seed','date']


def direction(score, y, gone):
    """Fraction of opposite-return pairs with winner ranked higher. Ties count half."""
    up = score[y >= .1]
    result = {}
    for name, mask in [('all', y <= -.1), ('other', (y <= -.1) & ~gone), ('delist', gone)]:
        diff = up[:, None] - score[mask]
        result[name+'_pairs'] = diff.size
        result[name+'_hit'] = ((diff > 0).sum() + .5*(diff == 0).sum()) / diff.size if diff.size else np.nan
    return result


def price(ids, y, gone, market):
    values = y[ids]
    return dict(excess=(values.mean()-market)*100, delisted=gone[ids].sum(),
                loss=((values <= -.1) & ~gone[ids]).sum(), gain=(values >= .1).sum(),
                unknown=np.isnan(values).sum())


def tail_head(old, tail, y, gone, codes):
    """An omitted winner is necessarily ranked below all five original positions."""
    winners = tail & (y >= .10) & (y >= np.nanmedian(y))
    winners[old] = False
    return [dict(code=codes[j],r10=y[j],delisted=gone[j],omitted_winners=int(winners.sum()))
            for j in old if tail[j]]


@torch.no_grad()
def evaluate(year, bars, full, inputs):
    folder = refs.panel(year)
    prior.check(folder,['labels.parquet','daily.parquet','label_audit.json','binding.json','norms.json'],inputs)
    bound = read_json(folder/'binding.json')
    if bound['year'] != year or bound['epochs'] != 8 or bound['seeds'] != [7,27]:
        raise ValueError('recipe')
    if full:
        for name, digest in bound['hashes'].items():
            if name not in inputs and file_sha(Path(name)) != digest:
                raise ValueError(name)
            if inputs.setdefault(name,digest) != digest:
                raise ValueError('mixed source hashes')
    lab = pd.read_parquet(folder/'labels.parquet',columns=refs.KEY+['r_10','r10_reason'])
    daily = pd.read_parquet(folder/'daily.parquet',filters=[('arm','in',list(ARMS))])
    lab = lab.merge(bars.loc[bars.date.str.startswith(str(year))],on=refs.KEY,how='left',validate='1:1')
    extreme = lab.groupby('date').vol.rank(pct=True).gt(.99).to_numpy()
    y, gone = lab.r_10.to_numpy(float), lab.r10_reason.eq('delisted').to_numpy()
    np.testing.assert_array_equal(y[gone], -.5)
    keys = pd.MultiIndex.from_frame(lab[refs.KEY])
    codes = lab.code.to_numpy(str)
    market = lab.groupby('date').r_10.mean()
    if full:
        norms = {k:NormStats.from_dict(v) for k,v in read_json(folder/'norms.json').items()}
        calendar = pd.Index(ref.trading_calendar())
        raw = ref.load_annual_panel(calendar[calendar <= f'{year}-12-31'],year,ref.feature_columns())
        if not raw.raw.keys[refs.KEY].reset_index(drop=True).equals(lab[refs.KEY]):
            raise ValueError('universe')
        panel = ref.TrainingPanel(raw,norms['rank'].transform(raw.raw.rank),len(raw.raw.parts))
        bank = ref.HistoryBank(panel,norms,torch.device('cuda'))
    rows, events, heads = [], [], []
    for arm in ARMS:
        for seed in (7,27):
            days = daily[daily.arm.eq(arm)&daily.seed.eq(seed)].sort_values('date')
            if days.date.tolist() != market.index.tolist():
                raise ValueError('date alignment')
            if full:
                ckpt = rep.checkpoint(folder,arm,seed,8)
                prior.check(folder,[ckpt.name,ckpt.with_suffix('.json').name],inputs)
                model = rep.f.ref.trial.Context('live').cuda()
                model.load_state_dict(rep.restore(ckpt,file_sha(folder/'binding.json'))['state_dict'])
                model.eval()
            for i, row in enumerate(days.itertuples()):
                chosen = row.top200.split('|')[:20]
                order = keys.get_indexer([(row.date,c) for c in chosen])
                if len(set(order)) != 20 or min(order)<0 or '|'.join(chosen[:5]) != row.top5:
                    raise ValueError('rank keys')
                old = order[:5]
                new = replace_top5(order,extreme)
                rec = dict(year=year,seed=seed,date=row.date,arm=arm,ic=row.r10_ic,
                           replacements=(old!=new).sum(),tail=extreme[old].sum())
                for prefix, ids in [('',old), ('screen_',new)]:
                    rec.update({prefix+k:v for k,v in price(ids,y,gone,market.at[row.date]).items()})
                    for j in ids[gone[ids]]:
                        events.append(dict(year=year,seed=seed,arm=arm,date=row.date,code=codes[j],screen=bool(prefix)))
                np.testing.assert_allclose(rec['excess'],100*row.excess,atol=1e-4)
                if full:
                    ds = slice(i,i+1)
                    s = panel.rows(ds)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        pred = model.block_outputs(torch.as_tensor(panel.rank[s],device='cuda'),*bank.inputs(ds,s))
                    score = pred['score'].float().cpu().numpy()
                    replay = np.lexsort((codes[s],-score))[:20]+s.start
                    if not np.isfinite(score).all() or not np.array_equal(replay[:5],old):
                        raise ValueError((year,seed,arm,row.date,'Top5 replay'))
                    rec['same20'] = np.array_equal(replay,order)
                    tail = extreme[s]
                    rec.update(direction(score[tail],y[s][tail],gone[s][tail]))
                    for pos in tail_head(old-s.start,tail,y[s],gone[s],codes[s]):
                        heads.append(dict(year=year,seed=seed,arm=arm,date=row.date,**pos))
                rows.append(rec)
    print('Verified',year,len(rows),flush=True)
    return pd.DataFrame(rows),events,heads


def summarize(daily):
    w = daily.pivot(index=IDX,columns='arm',values=['excess','ic','screen_excess','gain','loss','delisted'])
    e = pd.DataFrame(index=w.index)
    e['ic'] = w.ic.K20H5 - w.ic.A
    e['excess'] = w.excess.K20H5 - w.excess.A
    e['delist_effect'] = (-10*(w.delisted.K20H5-w.delisted.A)).where(e.excess.notna())
    e['remainder'] = e.excess - e.delist_effect
    for k in ['gain','loss']:
        e[k+'_pp'] = (20*(w[k].K20H5-w[k].A)).where(e.excess.notna())
    for a in ARMS:
        e['screen_'+a] = w.screen_excess[a] - w.excess[a]
        e['raw_'+a] = w.excess[a].where(e.excess.notna())
    e['screen_diff'] = w.screen_excess.K20H5 - w.screen_excess.A
    e['screen_vs_A'] = w.screen_excess.K20H5 - w.excess.A
    groups = e.groupby(level=['year','seed']).mean()
    annual = groups.groupby(level='year').mean()
    summary = bootstrap(e).assign(delta=groups.mean(),n=e.count(),positive_years=annual.gt(0).sum())
    loo = (annual.sum()-annual)/(len(annual)-1) if len(annual)>1 else annual*float('nan')
    return dict(groups=groups,annual=annual,summary=summary,drop_year=loo)


def main(full):
    sources = [Path(__file__),Path(refs.__file__),PLAN,Path(sys.modules[replace_top5.__module__].__file__),
               Path(sys.modules[bootstrap.__module__].__file__)]
    inputs = {str(p):file_sha(p) for p in sources}
    if full and (OUT/'complete.json').exists():
        meta = rep.coverage.verify(OUT)
        for p,h in meta['inputs'].items():
            if file_sha(Path(p))!=h:
                raise ValueError(p)
        print(pd.read_csv(OUT/'summary.csv').to_string(index=False))
        return
    bars = refs.volatility()
    frames, events, heads = [], [], []
    for year in refs.YEARS:
        if not full and not (refs.panel(year)/'complete.json').exists():
            continue
        frame, data, positions = evaluate(year,bars,full,inputs)
        frames.append(frame)
        events.extend(data)
        heads.extend(positions)
        if full:
            path = refs.OUT/f'{year}.csv'
            audit = read_json(refs.panel(year)/'label_audit.json')
            if pd.read_csv(path).active.sum() != sum(i['path']['finite_by_horizon'][9] for i in audit[:-1]):
                raise ValueError('reference alignment')
            inputs[str(path)] = file_sha(path)
    daily = pd.concat(frames,ignore_index=True)
    tables = summarize(daily)
    tables['positions'] = daily.groupby(['year','arm'])[['delisted','unknown','tail','replacements','screen_delisted','screen_unknown']].sum()
    if full:
        tables['direction'] = daily.groupby(['year','seed','arm'])[['all_hit','other_hit','delist_hit','same20']].mean()
        tables['counts'] = daily.groupby(['year','seed','arm'])[['all_pairs','other_pairs','delist_pairs']].sum()
        tables['days'] = daily.groupby(['year','seed','arm'])[['all_hit','other_hit','delist_hit']].count()
        OUT.mkdir(exist_ok=True)
        pd.DataFrame(heads).to_csv(OUT/'tail_head.csv',index=False)
        daily.to_parquet(OUT/'daily.parquet',index=False)
        pd.DataFrame(events).to_csv(OUT/'delist.csv',index=False)
        for name,table in tables.items():
            table.to_csv(OUT/f'{name}.csv')
        write_json(OUT/'complete.json',dict(complete=True,inputs=inputs,outputs={p.name:file_sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.csv')}))
    for name,table in tables.items():
        print(name,table.round(6).to_string(),sep='\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true',help='CPU only, skip unsealed years, do not archive')
    args = parser.parse_args()
    if args.partial:
        main(False)
    else:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision('high')
        with exclusive_run(rep.f.ref.LOCK):
            main(True)
