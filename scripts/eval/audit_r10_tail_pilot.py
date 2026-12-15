"""Compare the single K20H5T candidate to the three registered controls."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.models.norm import NormStats
from scripts.eval import audit_r10_six_tail as six
from scripts.experiments import train_r10_tail as train

refs, ref, rep = six.refs, six.ref, train.rep
PILOT = (2020, 2022)
OUT = refs.ROOT/'r10_tail_pilot_v1'


@torch.no_grad()
def replay(year, bars, inputs):
    folder = train.OUT/str(year)
    rep.coverage.verify(folder)
    inputs[str(folder/'complete.json')] = file_sha(folder/'complete.json')
    binding = read_json(folder/'binding.json')
    if binding['year'] != year or binding['arms'] != [train.ARM] or binding['seeds'] != [7, 27] or binding['epochs'] != 8:
        raise ValueError('unexpected trial')
    for name, digest in binding['hashes'].items():
        if inputs.setdefault(name, digest) != digest or file_sha(Path(name)) != digest:
            raise ValueError(name)
    lab = pd.read_parquet(folder/'labels.parquet',columns=refs.KEY+['r_10','r10_reason'])
    lab = lab.merge(bars.loc[bars.date.str.startswith(str(year))],on=refs.KEY,how='left',validate='1:1')
    tail = lab.groupby('date').vol.rank(pct=True).gt(.99).to_numpy()
    market = lab.groupby('date').r_10.mean()
    norms = {k:NormStats.from_dict(v) for k,v in read_json(folder/'norms.json').items()}
    calendar = pd.Index(ref.trading_calendar())
    raw = ref.load_annual_panel(calendar[calendar <= f'{year}-12-31'],year,ref.feature_columns())
    if not raw.raw.keys[refs.KEY].reset_index(drop=True).equals(lab[refs.KEY]):
        raise ValueError('universe')
    panel = ref.TrainingPanel(raw,norms['rank'].transform(raw.raw.rank),len(raw.raw.parts))
    bank = ref.HistoryBank(panel,norms,torch.device('cuda'))
    daily = pd.read_parquet(folder/'daily.parquet')
    result, counts = [], []
    for seed in rep.SEEDS:
        days = daily.loc[daily.seed.eq(seed)].sort_values('date')
        if days.date.tolist() != market.index.tolist():
            raise ValueError('date alignment')
        for epoch in range(1, rep.EPOCHS+1):
            ckpt = rep.checkpoint(folder,train.ARM,seed,epoch)
            n, switched = read_json(ckpt.with_suffix('.json'))['counts'][4:]
            counts.append(dict(year=year,seed=seed,epoch=epoch,mistakes=n,switched=switched))
        model = rep.f.ref.trial.Context('live').cuda()
        model.load_state_dict(rep.restore(ckpt,file_sha(folder/'binding.json'))['state_dict'])
        model.eval()
        for i, row in enumerate(days.itertuples()):
            ds = slice(i,i+1)
            s = panel.rows(ds)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred = model.block_outputs(torch.as_tensor(panel.rank[s],device='cuda'),*bank.inputs(ds,s))
            score = pred['score'].float().cpu().numpy()
            codes = lab.code.iloc[s].to_numpy(str)
            ids = np.lexsort((codes,-score))[:5]
            if not np.isfinite(score).all() or '|'.join(codes[ids]) != row.top5:
                raise ValueError((year,seed,row.date,'Top5 replay'))
            y = lab.r_10.iloc[s].to_numpy(float)
            gone = lab.r10_reason.iloc[s].eq('delisted').to_numpy()
            t = tail[s]
            rec = six.price(ids,y,gone,market.at[row.date])
            np.testing.assert_allclose(rec['excess'],row.excess*100,atol=1e-4)
            rec.update(six.direction(score[t],y[t],gone[t]))
            rec.update(year=year,date=row.date,seed=seed,arm=train.ARM,ic=row.r10_ic,tail=t[ids].sum())
            result.append(rec)
    return pd.DataFrame(result),counts


def compare(daily):
    cols = ['excess','ic','delist_hit','other_hit','all_hit','gain','loss','delisted','unknown','tail']
    w = daily.set_index(six.IDX+['arm']).sort_index()
    candidate, old, base = [w.xs(k,level='arm') for k in (train.ARM,'K20H5','A')]
    if not candidate.index.equals(old.index) or not old.index.equals(base.index) or not w.index.is_unique:
        raise ValueError('missing or repeated dates')
    screen = old.filter(regex='^screen_').rename(columns=lambda c:c[7:])
    e = pd.DataFrame(index=candidate.index)
    for name, control in [('K20H5',old),('A',base),('screen',screen)]:
        e['vs_'+name] = candidate.excess - control.excess
        if name != 'screen':
            e['ic_vs_'+name] = candidate.ic - control.ic
    groups = e.groupby(level=['year','seed']).mean()
    annual = groups.groupby(level='year').mean()
    summary = six.bootstrap(e).assign(delta=groups.mean(),n=e.count())
    direction = (candidate.delist_hit - old.delist_hit).groupby(level=['year','seed']).mean()
    passed = (annual.vs_K20H5.gt(0).all() and (summary.delta.loc[['vs_A','vs_screen','ic_vs_A']] > 0).all()
              and direction.notna().all() and direction.mean() > 0)
    groups['delist_hit_change'] = direction
    screen['arm'] = 'screen'
    all_lists = pd.concat([w[cols].reset_index(), screen.reset_index()],ignore_index=True)
    by = all_lists.groupby(['year','seed','arm'])
    positions = by[cols[5:]].sum(min_count=1).join(by[cols[:5]].mean())
    return dict(summary=summary,groups=groups,annual=annual,positions=positions),bool(passed)


def main():
    if (OUT/'complete.json').exists():
        meta = rep.coverage.verify(OUT)
        if any(file_sha(Path(k)) != v for k,v in meta['inputs'].items()):
            raise ValueError('input changed')
        print('continue',meta['passed'])
        print(pd.read_csv(OUT/'summary.csv').to_string(index=False))
        return
    rep.coverage.verify(six.OUT)
    inputs = {str(p):file_sha(p) for p in (Path(__file__),Path(six.__file__),six.OUT/'complete.json',train.PLAN)}
    old = pd.read_parquet(six.OUT/'daily.parquet')
    frames, counts = [old.loc[old.year.isin(PILOT)]], []
    bars = refs.volatility()
    for year in PILOT:
        frame, data = replay(year,bars,inputs)
        frames.append(frame)
        counts.extend(data)
    daily = pd.concat(frames,ignore_index=True)
    tables, passed = compare(daily)
    tables['triggers'] = pd.DataFrame(counts).set_index(['year','seed','epoch'])
    OUT.mkdir(exist_ok=True)
    daily.to_parquet(OUT/'daily.parquet',index=False)
    for name,table in tables.items():
        table.to_csv(OUT/f'{name}.csv')
        print(name,table.round(6).to_string(),sep='\n')
    write_json(OUT/'complete.json',dict(complete=True,inputs=inputs,passed=passed,
               outputs={p.name:file_sha(p) for p in OUT.iterdir() if p.suffix in ('.parquet','.csv')}))
    print('continue',passed)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(rep.f.ref.LOCK):
        main()
