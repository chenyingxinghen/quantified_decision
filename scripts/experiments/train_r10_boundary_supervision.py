"""Controlled R10 tail-supervision comparisons on the sealed settled-label folds."""
import gc
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.eval.joint_energy_fit import EV
from scripts.experiments import train_r10_settled as settled

rep, f, combo, head = settled.rep, settled.f, settled.combo, settled.head
OUT = settled.OUT.parent/'r10_boundary_supervision_v1'
PLAN = rep.cfg.ROOT/'docs/当前工作计划/R10退市风险监督修正对照.md'
ARM_SYM = 'K20H5_SYM'
ARM_R10 = 'K20H5_R10H'
ARMS = (ARM_SYM, ARM_R10)
R10_COEF = .1
HUBER_DELTA = 1.
HUBER_MULTIPLIER = 2.


def make_symmetric_pairs(y, ids, top_focus, bottom_focus, parts, rng):
    pairs, counts = f.make_pairs(y, ids, top_focus, rng)
    a,b,sign,_ = pairs
    weights = np.full(len(a), .75, dtype=np.float32)
    day_stops = np.asarray([s.stop for s in parts], dtype=np.int64)
    day_id = np.searchsorted(day_stops, a, side='right')
    top = np.abs(top_focus[a]-top_focus[b]) > 0
    bottom = np.abs(bottom_focus[a]-bottom_focus[b]) > 0
    top_used = bottom_used = 0
    for day in np.unique(day_id):
        take = np.flatnonzero(day_id==day)
        n = len(take)
        t,bm = top[take],bottom[take]
        nt,nb = int(t.sum()),int(bm.sum())
        if nt and nb:
            shares = (.5,.5)
        elif nt:
            shares = (1.,0.)
        elif nb:
            shares = (0.,1.)
        else:
            weights[take] = 1.
            continue
        if nt:
            weights[take] += (.25*shares[0]*n/nt)*t
            top_used += nt
        if nb:
            weights[take] += (.25*shares[1]*n/nb)*bm
            bottom_used += nb
    # Every day's mean pair weight remains one, preserving rank-loss scale.
    for day in np.unique(day_id):
        w = weights[day_id==day]
        np.testing.assert_allclose(w.mean(),1.,rtol=1e-6,atol=1e-6)
    return (a,b,sign,weights),counts.tolist()+[top_used,bottom_used]


def train_epoch(run, fold, data, rng, arm):
    run.model.train()
    totals = np.zeros(6,dtype=np.int64)
    exposed = set()
    for j in run.rng.permutation(len(fold.work)):
        i,ds = fold.work[j]
        panel,bank = fold.panels[i],fold.banks[i]
        energy,path,market = fold.targets[i]
        y,ids,top_focus,targets,bottom_focus = data[i]
        parts = panel.panel.raw.parts[ds]
        if arm==ARM_SYM:
            pairs,counts = make_symmetric_pairs(y,ids[ds],top_focus,bottom_focus,parts,rng)
            a,b,sign,w = pairs
            day_id = np.searchsorted([s.stop for s in parts],a,side='right')
            bottom_cross = (np.abs(bottom_focus[a]-bottom_focus[b])>0)
            gone = y[a]==-.5; gone_b=y[b]==-.5
            for d in np.unique(day_id):
                ix = np.flatnonzero((day_id==d)&bottom_cross)
                if len(ix):
                    exposed.update((i, int(v)) for v in a[ix[gone[ix] & (y[a[ix]] < y[b[ix]])]])
                    exposed.update((i, int(v)) for v in b[ix[gone_b[ix] & (y[b[ix]] < y[a[ix]])]])
        else:
            pairs,base_counts = f.make_pairs(y,ids[ds],top_focus,rng)
            counts = base_counts.tolist()+[0,0]
        totals += counts
        rows=panel.rows(ds)
        den=[torch.isfinite(x).sum() for x in (energy[rows],path[rows]-market[bank.day[rows]],market[ds])]
        r10den=torch.isfinite(torch.as_tensor(y[rows],device='cuda',dtype=torch.float32)).sum()
        run.opt.zero_grad(set_to_none=True)
        losses=[]
        for d in range(ds.start,ds.stop,2):
            one=slice(d,min(d+2,ds.stop)); rr=panel.rows(one)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=run.model.block_outputs(torch.as_tensor(panel.rank[rr],device='cuda'),*bank.inputs(one,rr))
            rank=combo.mix_loss(out['score'],rr,pairs,targets[one],ds.stop-ds.start)
            loss=(f._term(out['score'],energy[rr],den[0])
                  +.2*f._term(out['residual'],path[rr]-market[bank.day[rr]],den[1])
                  +.2*f._term(out['market'],market[one],den[2])
                  +f.RECIPE['pair_weight']*rank)
            if arm==ARM_R10:
                target=torch.as_tensor(y[rr],device=out['score'].device,dtype=torch.float32)/.05
                valid=torch.isfinite(target)
                error=(out['score'].float()-target.masked_fill(~valid,0)).masked_fill(~valid,0)
                robust=(HUBER_MULTIPLIER*F.huber_loss(error,torch.zeros_like(error),reduction='none',delta=HUBER_DELTA)).sum()/r10den.clamp_min(1)
                loss=loss+R10_COEF*robust
            losses.append(loss.detach()); loss.backward()
        if not torch.isfinite(torch.cat((torch.stack(losses),run.model.clip()))).all():
            raise ValueError('nonfinite loss/gradient')
        run.opt.step()
    run.stream.synchronize()
    return totals.tolist()+[len(exposed)]


def verify_draws(folder,control,year,arm,seed):
    new_digest=file_sha(folder/'binding.json')
    old_digest=file_sha(control/'binding.json')
    for epoch in range(rep.EPOCHS+1):
        new=rep.restore(rep.checkpoint(folder,arm,seed,epoch),new_digest)
        old=rep.restore(rep.checkpoint(control,combo.ARM,seed,epoch),old_digest)
        if epoch==0 and any(not torch.equal(v,old['state_dict'][k]) for k,v in new['state_dict'].items()):
            raise ValueError(('initial state mismatch',year,arm,seed))
        if new['rng']!=old['rng'] or new['pair_rng']!=old['pair_rng'] or new['counts'][:4]!=old['counts']:
            raise ValueError(('draw mismatch',year,arm,seed,epoch))

def energy_audit(fold,full,folder,year):
    cal=pd.Index(rep.trading_calendar())
    first=cal.searchsorted(f'{year}-01-01'); cutoff=cal[first-1]
    rows=[]
    for i,(y,_) in enumerate(full):
        panel=fold.panels[i]
        keys=panel.panel.raw.keys.iloc[:len(y)][['date','code']].reset_index(drop=True)
        gone=np.isfinite(y)&(y==-.5)
        audit=read_json(folder/'label_audit.json')[i]['path']['r10_reasons']
        if int(gone.sum())!=int(audit.get('delisted',0)):
            raise ValueError(('delisted marker count',i,int(gone.sum()),audit.get('delisted')))
        if not gone.any():
            continue
        g=keys.loc[gone].copy()
        cause=pd.read_parquet(rep.cfg.LABELS_CAUSAL_DIR/f'labels_causal_{int(keys.date.iat[0][:4])}.parquet',columns=EV+['exit_date'])
        g=g.merge(cause,on=['date','code'],how='left',validate='1:1')
        if g[EV+['exit_date']].isna().all(axis=1).any():
            raise ValueError('causal event label join missing')
        event=g.event_observed.eq(1)
        uncensored=g.is_censored.eq(0)
        hold=g.hold_days.gt(0)&np.isfinite(g.hold_days)
        residual=np.isfinite(g.event_return_resid)
        efficiency=np.isfinite(g.path_eff)
        mature=g.exit_date.notna()&g.exit_date.le(cutoff)
        checks=[event,uncensored,hold,residual,efficiency,mature]
        passed=np.ones(len(g),dtype=bool)
        names=['event_observed','uncensored','positive_hold_days','finite_event_return_resid','finite_path_eff','mature_exit']
        rec=dict(train_year=int(keys.date.iat[0][:4]),fold=year,cutoff=cutoff,n_delist=len(g))
        for name,check in zip(names,checks,strict=True):
            passed &= check.to_numpy(bool)
            rec[name+'_cumulative']=int(passed.sum())
        energy=fold.targets[i][0].detach().cpu().numpy()
        actual=int(np.isfinite(energy[np.flatnonzero(gone)]).sum())
        rec['energy_finite_actual']=actual
        rec['all_energy_gates']=int(passed.sum())
        rec['gate_pass_energy_missing']=int((passed & ~np.isfinite(energy[np.flatnonzero(gone)])).sum())
        rec['first_fail']=pd.Series(np.select([~event,~uncensored,~hold,~residual,~efficiency,~mature],names,default='passes_gates')).value_counts().to_dict()
        rows.append(rec)
    result=pd.DataFrame(rows)
    result.to_csv(folder/'energy_coverage.csv',index=False)
    return result


def prepare_data(fold,year,folder):
    full,_,lab=settled.prepare(fold,folder,False)
    control=settled.OUT/'A_C_D_K20_K20H5'/str(year)
    for name in ('norms.json','validation_universe.parquet','label_audit.json'):
        if file_sha(folder/name)!=file_sha(control/name):
            raise ValueError(('fold inputs differ',name))
    base_labels=pd.read_parquet(control/'labels.parquet')
    pd.testing.assert_frame_equal(lab,base_labels,check_exact=True,check_index_type=False)
    combo_data=combo.prepare(fold,full)
    data=[]
    for panel,(y,ids,focus,targets) in zip(fold.panels[:-1],combo_data,strict=True):
        bottom=f.attention(-y,ids,20)
        data.append((y,ids,focus,targets,bottom))
    audit=energy_audit(fold,full,folder,year)
    return data,lab,audit


def run_year(year):
    control=settled.OUT/'A_C_D_K20_K20H5'/str(year)
    rep.coverage.verify(control)
    folder=OUT/str(year)
    sources=[Path(__file__),PLAN,Path(settled.__file__),Path(combo.__file__),Path(head.__file__),
             control/'complete.json']
    meta=rep.binding(year,sources,ARMS)
    meta.update(experiment='R10 tail supervision controlled comparison',
                pair={'base':.75,'top_boundary':.125,'bottom_boundary':.125,'total':1.,'h5_share':combo.SHARE},
                r10_huber={'coefficient':R10_COEF,'scale':.05,'delta':HUBER_DELTA,'multiplier':HUBER_MULTIPLIER})
    if not rep.open_fold(folder,meta):
        return
    print('Building fold',year,flush=True)
    fold=f.base.Fold(year,folder)
    data,lab,audit=prepare_data(fold,year,folder)
    print('Energy coverage',year,audit.to_dict('records'),flush=True)
    daily=[]
    for arm in ARMS:
        for seed in rep.SEEDS:
            step=lambda run,fd,ds,rng,_arm=arm:train_epoch(run,fd,ds,rng,_arm)
            model=rep.fit(folder,fold,seed,arm,data,step=step)
            verify_draws(folder,control,year,arm,seed)
            result=rep.evaluate(model,fold,lab,arm,seed)
            result.to_parquet(folder/f'{arm}_s{seed}_live.parquet',index=False)
            daily.append(result)
            print('Validated',year,arm,seed,flush=True)
            del model
            torch.cuda.empty_cache()
    rep.seal(folder,meta,daily,lab)


def main(years):
    OUT.mkdir(exist_ok=True)
    for year in years:
        run_year(year)
        gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    parser=__import__('argparse').ArgumentParser()
    parser.add_argument('--years',type=int,nargs='+',choices=(2020,2022),default=(2020,2022))
    args=parser.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('high')
    with exclusive_run(f.ref.LOCK):
        main(args.years)

