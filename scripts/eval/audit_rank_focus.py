"""Paired out-of-fold evaluation of four R10 attention boundaries."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.eval import audit_atr_rank as exits
from scripts.experiments import train_rank_focus as f

OUT = f.OUT.parent/'rank_focus_audit_v1'
ARMS = (0, *f.LEVELS)
INDEX = ['year','seed','date']


def bands(order, y, k):
    if len(order) < 2*k:
        raise ValueError('not enough candidates')
    valid = np.isfinite(y)
    first, second = order[:k], order[k:2*k]
    left = y[first[valid[first]]]
    right = y[second[valid[second]]]
    out = dict(left_n=len(left), right_n=len(right), gap=np.nan, win=np.nan,
               gap90=np.nan, win90=np.nan, hit=np.nan, random_hit=np.nan)
    if len(left) == k:
        share = np.zeros(len(y))
        share[valid] = f.membership(y[valid],k)
        out.update(hit=share[first].mean(), random_hit=k/valid.sum())
    if min(len(left),len(right)) >= .9*k:
        gap = left.mean()-right.mean()
        delta = left[:,None]-right[None,:]
        win = (delta>0).mean()+.5*(delta==0).mean()
        out.update(gap90=gap,win90=win)
        if len(left)==len(right)==k:
            out.update(gap=gap,win=win)
    return out


def measure(model, fold, labels, pool):
    # Capture exactly the scores used by the previous Top5 evaluator.
    scores = []
    hook = model.score.register_forward_hook(lambda m,inputs,out: scores.append(out.detach().float().cpu().numpy().ravel()))
    try:
        frame, _ = f.base.measure(model,fold)
    finally:
        hook.remove()
    raw = fold.panels[-1].panel.raw
    codes = raw.keys.code.to_numpy(str)
    y = labels.r_10.to_numpy(float)
    rows = []
    for day, s in enumerate(scores):
        rs = raw.parts[day]
        order = np.lexsort((codes[rs],-s))
        if '|'.join(codes[rs][order[:5]]) != frame.top5.iat[day]:
            raise ValueError('wrong top five')
        row = dict(date=frame.date.iat[day], top200='|'.join(codes[rs][order[:200]]))
        for k in f.LEVELS:
            row.update({f'{key}_{k}':value for key,value in bands(order,y[rs],k).items()})
        rows.append(row)
    d = exits.score(frame,labels,pool)
    return d.merge(pd.DataFrame(rows),on='date',validate='1:1')


def evaluate(year, folder, binding):
    fold = f.base.Fold(year,folder)
    for name in ('norms.json','validation_universe.parquet','label_audit.json'):
        if file_sha(folder/name) != file_sha(f.OUT/str(year)/name):
            raise ValueError(name)
    p = f.ref.SCREEN/f'labels_{year}.parquet'
    if file_sha(p) != read_json(p.parent/'complete.json')['outputs'][p.name]:
        raise ValueError(p)
    labels = pd.read_parquet(p).set_index(exits.KEY)
    if not labels.index.equals(pd.MultiIndex.from_frame(fold.panels[-1].panel.raw.keys[exits.KEY])):
        raise ValueError('label alignment')
    pool = labels.groupby(level='date')[['net','gross','r_10']].mean()
    for seed in f.base.SEEDS:
        for k in ARMS:
            if k == 0:
                saved, _ = f.baseline(year,seed,8)
            else:
                path = f.OUT/str(year)/f'k{k}_s{seed}_e08.pt'
                saved = torch.load(path,map_location='cpu',weights_only=False)
                if (saved['epoch'],saved['year'],saved['k'],saved['seed'],saved['sources']) != (8,year,k,seed,binding['sources']):
                    raise ValueError(path)
            for mode in ('live','off'):
                model = f.ref.trial.Context(mode).cuda()
                model.load_state_dict(saved['state_dict'])
                d = measure(model,fold,labels,pool)
                if k==0 and mode=='live':
                    control = pd.read_parquet(f.ref.OUT/str(year)/f'r10_s{seed}.parquet')
                    print('baseline changed lists',sum(control.top5!=d.top5),flush=True)
                    if not control.date.equals(d.date) or not control.top5.equals(d.top5):
                        raise ValueError('baseline replay drift')
                print(year,seed,k,mode,len(d),flush=True)
                yield d.assign(year=year,seed=seed,k=k,mode=mode)
                del model


def compare(wide, left, right):
    paired = wide.dropna()
    delta = paired[left]-paired[right]
    by_seed = delta.groupby(level=[0,1]).mean()
    months = delta.index.get_level_values('date').str[:7]
    omit = [delta[months!=month].groupby(level=[0,1]).mean().mean() for month in months.unique()]
    means = paired.groupby(level=[0,1]).mean().mean()
    return dict(days=len(delta), left=means[left],right=means[right],delta=by_seed.mean(),
                positive=int((by_seed>0).sum()), worst_omit=min(omit,default=np.nan),
                **{f'd_{year}_{seed}':v for (year,seed),v in by_seed.items()})


def summarize(daily):
    live = daily.loc[daily['mode']=='live']
    metrics = ['net_excess','excess','energy_ic','r10_ic','stop_loss','take_profit','loss10','down_ic']
    rows = []
    for k in f.LEVELS:
        for metric in [*metrics,*(f'{name}_{k}' for name in ['gap','win','gap90','win90','hit','random_hit'])]:
            wide = live.pivot(index=INDEX,columns='k',values=metric)
            for scope, frame in [('common',wide),('paired',wide[[0,k]])]:
                rows.append(dict(k=k,metric=metric,scope=scope,**compare(frame,k,0)))
    for metric in metrics:
        wide = daily.pivot(index=INDEX,columns=['k','mode'],values=metric)
        for k in ARMS:
            rows.append(dict(k=k,metric=metric,scope='live_minus_off',**compare(wide,(k,'live'),(k,'off'))))
    return pd.DataFrame(rows)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(f.ref.LOCK):
        binding = f.snapshot()
        if binding != read_json(f.OUT/'binding.json'):
            raise ValueError('training binding')
        manifest = read_json(f.OUT/'complete.json')
        if not manifest['complete']:
            raise ValueError('incomplete')
        for key,digest in manifest['files'].items():
            p = f.OUT/key
            if file_sha(p)!=digest or (p.suffix=='.pt' and read_json(p.with_suffix('.json'))['sha']!=digest):
                raise ValueError(key)
        frames = []
        for year in f.base.YEARS:
            with TemporaryDirectory() as tmp:
                frames.extend(evaluate(year,Path(tmp),binding))
            torch.cuda.empty_cache()
        daily = pd.concat(frames,ignore_index=True)
        summary = summarize(daily)
        OUT.mkdir()
        daily.to_parquet(OUT/'daily.parquet',index=False)
        summary.to_csv(OUT/'summary.csv',index=False)
        print(summary.loc[summary.metric.eq('net_excess')].to_string(index=False))
        inputs={str(p):file_sha(p) for p in [Path(__file__),Path(exits.__file__),f.OUT/'complete.json']}
        write_json(OUT/'complete.json',dict(complete=True,inputs=inputs,outputs={p.name:file_sha(p) for p in OUT.iterdir()}))


if __name__ == '__main__':
    main()
