"""市场辅助梯度隔离；配对重训，不改变旧成熟度档案。"""
from __future__ import annotations
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from config import pipeline as cfg
from core.data.calendar import trading_calendar
from core.data.annual_panel import load_annual_panel, fit_annual_norms
from core.data.research import feature_columns
from core.models.annual_fit import TrainingPanel, HistoryBank
from core.models.joint_loss import load_mature_energy
from core.models.market_gradient import make_market_gradient_model
from core.eval.temporal_joint_fit import load_path_targets, _term
from core.eval.fold_archive import exclusive_run, file_sha, write_json
from scripts.eval.evaluate_temporal_joint import correlation

OUT = cfg.ACTIVE_DATA_DIR/'experiments/dual_alpha/market_gradient_v1'
YEARS = (2014, 2018, 2023)
EPOCHS = 16


def split_boundary(cal, year):
    first = cal.searchsorted(f'{year}-01-01')
    return str(cal[first-8]), str(cal[first-1])


@torch.no_grad()
def measure(model, panel, bank, targets, device, selected):
    model.eval(); e, path, market = targets
    sums = np.zeros(6); ics = []
    for d in selected:
        ds=slice(int(d),int(d)+1); rs=panel.rows(ds)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            out=model.block_outputs(torch.as_tensor(panel.rank[rs],device=device),*bank.inputs(ds,rs))
        truths=(e[rs],path[rs]-market[d:d+1],market[d:d+1])
        for j,(key,t) in enumerate(zip(('score','residual','market'),truths)):
            valid=torch.isfinite(t)
            err=(out[key].float()-t.masked_fill(~valid,0)).masked_fill(~valid,0)
            sums[2*j]+=float(err.square().sum()); sums[2*j+1]+=int(valid.sum())
        s=out['score'].float().cpu().numpy()
        ics.append([correlation(s,e[rs].cpu().numpy(),True),correlation(s,path[rs,-1].cpu().numpy(),True)])
    return dict(energy_mse=sums[0]/max(sums[1],1),stock_mse=sums[2]/max(sums[3],1),
                market_mse=sums[4]/max(sums[5],1),energy_ic=float(np.nanmean(np.array(ics)[:,0])),
                r10_ic=float(np.nanmean(np.array(ics)[:,1])),days=len(selected))


def run(year,cal,device,sources):
    folder=OUT/str(year); folder.mkdir(parents=True,exist_ok=True)
    if list(folder.glob('*.pt')):
        raise ValueError('existing checkpoints: do not overwrite or silently restart')
    signal_cut,label_cut=split_boundary(cal,year)
    cols=feature_columns()
    raw=[load_annual_panel(cal,y,cols) for y in range(2010,year)]
    limits=[p.days_through(signal_cut) for p in raw]
    norms=fit_annual_norms(raw,limits)
    norm_raw={k:v.to_dict() for k,v in norms.items()}
    write_json(folder/'norms.json',norm_raw)
    fit=[TrainingPanel(p,norms['rank'].transform(p.raw.rank[:p.rows_through(n)]),n) for p,n in zip(raw,limits)]
    validation=load_annual_panel(cal,year,cols)
    val=TrainingPanel(validation,norms['rank'].transform(validation.raw.rank),len(validation.raw.parts))
    panels=fit+[val]
    banks=[HistoryBank(p,norms,device) for p in panels]
    targets=[]; audit=[]
    for i,p in enumerate(panels):
        cut=label_cut if i<len(fit) else validation.quote_end
        e,a=load_mature_energy(p,cut)
        path,market,b=load_path_targets(p,cal,cut)
        targets.append((torch.as_tensor(e/.05,dtype=torch.float32,device=device),
                        torch.as_tensor(path,dtype=torch.float32,device=device),
                        torch.as_tensor(market,dtype=torch.float32,device=device)))
        audit.append({'energy':a,'path':b})
    write_json(folder/'label_audit.json',audit)
    val.panel.raw.keys.to_parquet(folder/'validation_universe.parquet',index=False)
    work=[(i,ds) for i,p in enumerate(fit) for ds in p.blocks()]
    records=[]
    for arm in ('temporal_multi','market_detached'):
        for seed in (7,27):
            model=make_market_gradient_model(arm,seed).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=device.type=='cuda')
            rng=np.random.default_rng(seed)
            for epoch in range(EPOCHS+1):
                if epoch:
                    model.train()
                    for j in rng.permutation(len(work)):
                        i,ds=work[j]; p=fit[i]; bank=banks[i]; e,path,market=targets[i]; rs=p.rows(ds)
                        den=(torch.isfinite(e[rs]).sum(),torch.isfinite(path[rs]-market[bank.day[rs]]).sum(),torch.isfinite(market[ds]).sum())
                        opt.zero_grad(set_to_none=True)
                        for d in range(ds.start,ds.stop):
                            one=slice(d,d+1); rr=p.rows(one)
                            with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                                out=model.block_outputs(torch.as_tensor(p.rank[rr],device=device),*bank.inputs(one,rr))
                            loss=_term(out['score'],e[rr],den[0])+.2*_term(out['residual'],path[rr]-market[d:d+1],den[1])+.2*_term(out['market'],market[d:d+1],den[2])
                            if not torch.isfinite(loss): raise ValueError('nonfinite objective')
                            loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),5,foreach=True); opt.step()
                checkpoint=folder/f'{arm}_s{seed}_e{epoch:02}.pt'
                pending=checkpoint.with_suffix('.partial')
                torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                            'epoch':epoch,'seed':seed,'arm':arm,'norms':norm_raw,'sources':sources,
                            'optimizer':opt.state_dict(),'rng':rng.bit_generator.state},pending)
                os.replace(pending,checkpoint)
                # 固定最近训练年32日；验证全年，不按验证结果改预算或选择权重。
                for split,index,selected in [('train_recent',len(fit)-1,np.unique(np.linspace(0,fit[-1].days-12,32,dtype=int))),
                                              ('validation',len(fit),range(val.days))]:
                    row=dict(year=year,arm=arm,seed=seed,epoch=epoch,split=split,
                             **measure(model,panels[index],banks[index],targets[index],device,selected))
                    records.append(row)
                    print(row,flush=True)
                pd.DataFrame(records).to_csv(folder/'curves.csv',index=False)
                write_json(checkpoint.with_suffix('.json'),{'sha':file_sha(checkpoint),'sources':sources,'epoch':epoch})
            del model,opt
    del banks,targets,panels,fit,raw,val,validation
    import gc
    gc.collect(); torch.cuda.empty_cache()


def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision('high')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal=pd.Index(trading_calendar());cal=cal[cal<='2023-12-31']
    files=['scripts/experiments/train_market_gradient.py','core/models/market_gradient.py','core/models/temporal_joint.py',
           'core/eval/temporal_joint_fit.py','core/models/annual_fit.py','core/data/annual_panel.py',
           'core/models/joint_loss.py','core/data/research.py','core/models/norm.py','core/labels/return_path.py']
    sources={p:file_sha(cfg.ROOT/p) for p in files}
    paths=[cfg.MARKET_FEATURE_PANEL,cfg.META_DIR/'feature_whitelist.csv']
    paths += [cfg.CLEAN_DIR/f'daily_{y}.parquet' for y in range(2009,2024)]
    paths += [cfg.FEATURES_DIR/f'features_{y}.parquet' for y in range(2010,2024)]
    paths += [cfg.LABELS_CAUSAL_DIR/f'labels_causal_{y}.parquet' for y in range(2010,2024)]
    OUT.mkdir(parents=True,exist_ok=True)
    with exclusive_run(cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/market_gradient_v1.lock'):
        if (OUT/'binding.json').exists(): raise ValueError('experiment already exists; inspect before resume')
        inputs={str(p.relative_to(cfg.ROOT)):file_sha(p) for p in paths}
        write_json(OUT/'binding.json',{'sources':sources,'inputs':inputs,'validation_years':list(YEARS),
                   'epochs':EPOCHS,'seeds':[7,27],'purpose':'market auxiliary gradient isolation; fixed epochs; no promotion', 'arms':['temporal_multi','market_detached'], 'intervention':'detach only market_path input; forward values unchanged'})
        for year in YEARS: run(year,cal,device,sources)
        if any(file_sha(cfg.ROOT/p)!=s for p,s in {**sources,**inputs}.items()):raise ValueError('snapshot changed')
        write_json(OUT/'complete.json',{'complete':True,'sources_inputs_unchanged':True})
        print('ALL MARKET GRADIENT FOLDS COMPLETE',flush=True)

if __name__=='__main__':main()
