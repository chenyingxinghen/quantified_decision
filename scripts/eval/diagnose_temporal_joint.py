"""只读已封存信息流权重；固定日期抽样，诊断而非选型/重训。"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from config import pipeline as cfg
from core.data.calendar import trading_calendar
from core.data.annual_panel import load_annual_panel
from core.data.research import feature_columns
from core.models.annual_fit import TrainingPanel, HistoryBank
from core.models.norm import NormStats
from core.models.joint_loss import load_mature_energy
from core.models.temporal_joint import make_temporal_model, finite_mse
from core.eval.temporal_joint_fit import load_path_targets
from core.eval.fold_archive import file_sha, read_json
from scripts.experiments.train_joint_loss import checked
from scripts.experiments.train_temporal_joint import OUT, YEARS, ARMS
from scripts.eval.evaluate_temporal_joint import correlation


def main():
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal = pd.Index(trading_calendar()); cal = cal[cal <= '2024-12-31']
    rows, gradients, features, ablations = [], [], [], []
    for year in YEARS:
        folder = OUT/str(year); binding = read_json(folder/'binding.json')
        for source, sha in binding['sources'].items():
            if file_sha(cfg.ROOT/source) != sha: raise ValueError('sealed source changed')
        norms = {k: NormStats.from_dict(v) for k,v in read_json(folder/'norms.json').items()}
        for split, y in [('train_recent', year-1), ('test', year)]:
            raw = load_annual_panel(cal, y, feature_columns())
            days = raw.days_through(binding['signal_cut']) if split == 'train_recent' else len(raw.raw.parts)
            p = TrainingPanel(raw, norms['rank'].transform(raw.raw.rank[:raw.rows_through(days)]), days)
            bank = HistoryBank(p, norms, device)
            cut = binding['label_cut'] if split == 'train_recent' else str(cal[cal <= f'{min(year+1, 2024)}-12-31'][-1])
            energy, _ = load_mature_energy(p, cut)
            path, market, _ = load_path_targets(p, cal, cut)
            selected = np.unique(np.linspace(0, days-12, 8, dtype=int))
            for arm in ARMS:
                for seed in (7,27):
                    checked(folder, folder/f'{arm}_s{seed}.json', binding)
                    ck = torch.load(folder/f'{arm}_s{seed}.pt', map_location='cpu', weights_only=False)
                    model = make_temporal_model(arm, seed).to(device).eval()
                    model.load_state_dict(ck['state_dict'])
                    for index, d in enumerate(selected):
                        ds = slice(d,d+1); rs = p.rows(ds)
                        x = (torch.as_tensor(p.rank[rs], device=device), *bank.inputs(ds,rs))
                        e = torch.as_tensor(energy[rs]/.05, dtype=torch.float32,device=device)
                        pt = torch.as_tensor(path[rs],dtype=torch.float32,device=device)
                        mt = torch.as_tensor(market[d:d+1],dtype=torch.float32,device=device)
                        meta = dict(year=year, split=split, arm=arm, seed=seed, date=str(raw.raw.dates[d]))
                        captured = {}
                        names = ['rank','stage_read','industry_read','context_read','market_read','fusion'] if arm.startswith('temporal') else ['rank','fusion']
                        handles = []
                        for name in names:
                            module = getattr(model,name)
                            def capture(mod,args,out,key=name): captured[key] = out.detach().float()
                            handles.append(module.register_forward_hook(capture))
                        out = model.block_outputs(*x)
                        for h in handles: h.remove()
                        losses = [finite_mse(out['score'],e), finite_mse(out['residual'],pt-mt),finite_mse(out['market'],mt)]
                        s = out['score'].detach().cpu().numpy()
                        row = dict(meta, energy_mse=float(losses[0].detach()), energy_zero=float(torch.nanmean(e.square())),
                                   energy_ic=correlation(s,energy[rs],True), r10_ic=correlation(s,path[rs,-1],True),
                                   residual_mse=float(losses[1].detach()), market_mse=float(losses[2].detach()),
                                   market_zero=float(torch.nanmean(mt.square())), score_std=float(np.std(s)))
                        rows.append(row)
                        for name,v in captured.items():
                            a=v.reshape(-1,v.shape[-1]); centered=a-a.mean(0)
                            sv=torch.linalg.svdvals(centered)
                            prob=sv.square()/sv.square().sum().clamp_min(1e-30)
                            rank=float(torch.exp(-(prob*prob.clamp_min(1e-30).log()).sum()))
                            features.append(dict(meta,module=name,rms=float(a.square().mean().sqrt()),
                                cross_std=float(a.std(0,unbiased=False).mean()),effective_rank=rank,
                                near_zero_share=float((a.abs()<1e-5).float().mean())))
                        if index < 2 and arm.endswith('_multi'):
                            groups = ['rank','stage','industry','market','fusion']
                            params = [(n, [v for v in getattr(model,n).parameters() if v.requires_grad]) for n in groups]
                            flat = [v for _,ps in params for v in ps]
                            gs = [torch.autograd.grad(l,flat,retain_graph=True,allow_unused=True) for l in losses]
                            offset=0
                            for name,ps in params:
                                vec=[]
                                for g in gs:
                                    vec.append(torch.cat([(torch.zeros_like(v) if z is None else z).flatten().float() for z,v in zip(g[offset:offset+len(ps)],ps)]))
                                offset+=len(ps)
                                def cos(a,b): return float((a@b)/(a.norm()*b.norm()).clamp_min(1e-30))
                                gradients.append(dict(meta,module=name,score_norm=float(vec[0].norm()),
                                    stock_weighted_norm=float(.2*vec[1].norm()),market_weighted_norm=float(.2*vec[2].norm()),
                                    score_stock_cos=cos(vec[0],vec[1]),score_market_cos=cos(vec[0],vec[2])))
                        del out, losses
                        if arm.startswith('temporal'):
                            for name in ('stage_read','industry_read','context_read'):
                                handle=getattr(model,name).register_forward_hook(lambda mod,args,out: torch.zeros_like(out))
                                with torch.no_grad(): changed=model.block_outputs(*x)['score'].cpu().numpy()
                                handle.remove()
                                ablations.append(dict(meta,module=name,energy_ic=correlation(changed,energy[rs],True),
                                    r10_ic=correlation(changed,path[rs,-1],True),score_corr=correlation(changed,s,True),
                                    r10_ic_delta=correlation(changed,path[rs,-1],True)-row['r10_ic']))
                    del model
            del bank,p,raw
            torch.cuda.empty_cache()
            print(year,split,'done',flush=True)
    target=OUT/'diagnosis_v1'; target.mkdir(exist_ok=True)
    for name,data in [('sample_metrics',rows),('gradients',gradients),('features',features),('ablations',ablations)]:
        pd.DataFrame(data).to_csv(target/f'{name}.csv',index=False)
    print('READ ONLY DIAGNOSIS COMPLETE',flush=True)

if __name__=='__main__': main()
