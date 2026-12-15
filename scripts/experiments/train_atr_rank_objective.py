"""Fixed 10/10/10, compare ranking labels on identical mature pairs."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from config import pipeline as cfg
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.eval.temporal_joint_fit import _term
from core.models.joint_loss import RECIPE, sample_pairs
from scripts.experiments import train_context10 as trial
from scripts.experiments import train_mixed_loss10 as refit

base = trial.base
OUT = base.OUT.parent / 'atr_rank_objective_v3'
TARGET_ROOT = cfg.DATA_DIR/'experiments/dual_alpha/input_value_v1/atr_train_targets_v3'
SCREEN = cfg.DATA_DIR/'experiments/dual_alpha/input_value_v1/atr_exit_screen_v1'
ARMS = ('energy','r10','atr_net')
LOCK = base.ev.archive.ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/input_value_v1.lock'


def snapshot():
    meta = refit.snapshot()
    target_manifest=read_json(TARGET_ROOT/'complete.json')
    if not target_manifest['complete']:
        raise ValueError('training target archive incomplete')
    meta['sources'].update({str(p):file_sha(p) for p in [Path(__file__),cfg.ROOT/'core/labels/atr_exit.py',
        cfg.ROOT/'scripts/pipeline/build_atr_train_targets.py', TARGET_ROOT/'complete.json']})
    meta.update(arms=list(ARMS), pair=dict(refit.RECIPE,pair_target='common_energy_r10_atr_net',
        equal_daily_draws=1024, tie_policy='exclude target ties from loss',
        same_pair_rng=True, pair_loss='mean over non-tied pairs'),
        target_manifest=file_sha(TARGET_ROOT/'complete.json'), train_folds=[2014,2018])
    return meta


def read_targets(panel, year, fold_year):
    path=TARGET_ROOT/str(fold_year)/f'train_{year}.parquet'
    frame=pd.read_parquet(path)
    keys=panel.panel.raw.keys.iloc[:len(panel.rank)].reset_index(drop=True)
    if not frame[['date','code']].equals(keys):
        raise ValueError(f'{year}: candidate keys differ')
    e,r,n=(frame[col].to_numpy(float) for col in ('energy','r_10','net'))
    common=np.isfinite(e)&np.isfinite(r)&np.isfinite(n)
    if not common.any(): raise ValueError(f'{year}: no common labels')
    return (e,r,n), [np.flatnonzero(common[s])+s.start for s in panel.panel.raw.parts[:panel.days]]


def pairs_for(target, ids, rng):
    a,b,_=sample_pairs(ids,0,rng)
    sign=np.sign(target[a]-target[b]); keep=sign!=0
    return a[keep],b[keep],sign[keep]


def train_epoch(run,fold,labels,ids,pair_rng):
    run.model.train(); non_tied=0
    for j in run.rng.permutation(len(fold.work)):
        i,ds=fold.work[j]; panel,bank=fold.panels[i],fold.banks[i]
        energy,path,market=fold.targets[i]
        y=labels[i]; days=ids[i]
        pairs=pairs_for(y, days[ds.start:ds.stop], pair_rng)
        non_tied += len(pairs[0])
        rs=panel.rows(ds)
        den=[torch.isfinite(x).sum() for x in (energy[rs],path[rs]-market[bank.day[rs]],market[ds])]
        run.opt.zero_grad(set_to_none=True); losses=[]
        for d in range(ds.start,ds.stop,2):
            one=slice(d,min(d+2,ds.stop)); rr=panel.rows(one)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=run.model.block_outputs(torch.as_tensor(panel.rank[rr],device='cuda'),*bank.inputs(one,rr))
            loss=(_term(out['score'],energy[rr],den[0])
                  +.2*_term(out['residual'],path[rr]-market[bank.day[rr]],den[1])
                  +.2*_term(out['market'],market[one],den[2])
                  +RECIPE['pair_weight']*refit.pair_term(out['score'],rr,pairs))
            losses.append(loss.detach());loss.backward()
        if not torch.isfinite(torch.cat((torch.stack(losses),run.model.clip()))).all():
            raise ValueError('nonfinite objective/gradient')
        run.opt.step()
    run.stream.synchronize()
    return non_tied


def training_pairs(panel,year,fold_year):
    vals,ids=read_targets(panel,year,fold_year)
    energy=vals[0]
    return vals, ids


def evidence(year,mode,seed,frame,label_frame):
    chosen=frame[['date','top5']].assign(code=frame.top5.str.split('|')).explode('code')
    merged=chosen.merge(label_frame,on=['date','code'],how='left',validate='1:1')
    means=label_frame.groupby('date')[['r_10','gross','net']].mean()
    pool=merged.groupby('date')[['r_10','gross','net']].mean()
    valid=merged.groupby('date')[['r_10','gross','net']].count().eq(5)
    excess=pool-means
    out=frame.merge(excess.add_suffix('_excess').reset_index(),on='date',how='left')
    out['gross_excess']=out['gross_excess'].where(valid.gross.to_numpy())
    out['net_excess']=out['net_excess'].where(valid.net.to_numpy())
    out['year'],out['seed'],out['objective']=year,seed,mode
    out['valid_exit']=valid.net.to_numpy()
    return out


def fit(year,meta):
    folder=OUT/str(year);folder.mkdir()
    fold=base.Fold(year,folder)
    for name in ('norms.json','label_audit.json','validation_universe.parquet'):
        if file_sha(folder/name)!=file_sha(base.ev.archive.ROOT/'routes'/str(year)/name):raise ValueError(name)
    train_targets=[]
    for i,panel in enumerate(fold.panels[:-1]):
        train_targets.append(training_pairs(panel,int(panel.panel.raw.keys.date.iat[0][:4]),year))
    validation=pd.read_parquet(SCREEN/f'labels_{year}.parquet')
    frames=[]
    for objective in ARMS:
      oi=ARMS.index(objective)
      for seed in base.SEEDS:
        targets=[x[0][oi] for x in train_targets]
        ids=[x[1] for x in train_targets]
        state=base.ev.archive.load_state('routes','fixed',year,seed,0,read_json(base.ev.OUT/'complete.json')['sources'])
        run=base.Run('fixed',seed,False);run.arm='fixed'
        run.model=trial.Context('live').cuda();run.model.load_state_dict(state)
        run.opt=torch.optim.AdamW(run.model.parameters(),lr=.001,weight_decay=.0001,fused=True)
        pair_rng=np.random.default_rng(seed+100003)
        for epoch in range(9):
            start=time.monotonic();count=train_epoch(run,fold,targets,ids,pair_rng) if epoch else 0
            p=folder/f'{objective}_s{seed}_e{epoch:02}.pt'
            torch.save({'state_dict':{k:v.cpu() for k,v in run.model.state_dict().items()},
                'optimizer':run.opt.state_dict(),'rng':run.rng.bit_generator.state,'pair_rng':pair_rng.bit_generator.state,
                'epoch':epoch,'seed':seed,'objective':objective,'sources':meta['sources']},p)
            write_json(p.with_suffix('.json'),dict(sha=file_sha(p),epoch=epoch,non_tied_pairs=count))
            print(year,objective,seed,epoch,count,f'{time.monotonic()-start:.1f}s',flush=True)
        daily,_=base.measure(run.model,fold)
        d=evidence(year,objective,seed,daily,validation)
        d.to_parquet(folder/f'{objective}_s{seed}.parquet',index=False)
        frames.append(d)
        del run
        torch.cuda.empty_cache()
    return frames


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('high')
    with exclusive_run(LOCK):
        meta=snapshot();OUT.mkdir();write_json(OUT/'binding.json',meta)
        frames=[]
        for year in (2014,2018):
            frames.extend(fit(year,meta))
        daily=pd.concat(frames,ignore_index=True);daily.to_parquet(OUT/'daily.parquet',index=False)
        rows=[]
        for (year,seed),g in daily.groupby(['year','seed']):
            for objective,h in g.groupby('objective'):
                for metric in ('energy_ic','r10_ic','excess','gross_excess','net_excess'):
                    col={'gross_excess':'gross_excess','net_excess':'net_excess'}.get(metric,metric)
                    rows.append(dict(year=year,seed=seed,objective=objective,metric=metric,n=h[col].notna().sum(),mean=h[col].mean()))
        pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
        if snapshot()!=meta:raise ValueError('inputs changed')
        files={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.is_file()}
        write_json(OUT/'complete.json',dict(complete=True,files=files))
        print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
