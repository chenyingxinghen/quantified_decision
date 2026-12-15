"""路径头诊断 A+B：预测准确率 + 路径入场增益。执行计划 §23。

读 mse-path02 的 best 权重（须先以 --save-weights 落盘），在开发窗做只读推理。
不改模型、不跑账户、不读 OOS。
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd, torch

from scripts.experiments.return_path_joint import configure_cuda
from scripts.experiments.return_path_joint_data import feature_columns, load_window, aligned_paths
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import DEV, SEEDS, PATH_UNIT
from core.data.calendar import trading_calendar

DEST = Path('data/experiments/nn_diagnostics/path_probe')
DEST.mkdir(parents=True, exist_ok=True)

def ic(a,b):
    m=np.isfinite(a)&np.isfinite(b)
    if m.sum()<50: return np.nan
    x=pd.Series(a[m]).rank().to_numpy(); y=pd.Series(b[m]).rank().to_numpy()
    return float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else np.nan

def boot(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]; n=len(x)
    if n<10: return {'mean':float('nan'),'ci95':[float('nan')]*2,'days':n}
    rng=np.random.default_rng(42); k=int(np.ceil(n/10))
    st=rng.integers(0,n-9,size=(2000,k))
    idx=(st[:,:,None]+np.arange(10)).reshape(2000,-1)[:,:n]
    bm=x[idx].mean(1)
    return {'mean':round(float(x.mean()),6),'ci95':[round(float(v),6) for v in np.percentile(bm,[2.5,97.5])],'days':n}

def predict_paths(model, dat, n_rows, device):
    score=np.empty(n_rows,np.float32); path=np.empty((n_rows,7),np.float32)
    model.eval()
    with torch.inference_mode():
        for i in range(len(dat.raw.parts)):
            s,p=model(*dat.inputs(i,'joint'))
            sl=dat.raw.parts[i]
            score[sl]=s.cpu().numpy(); path[sl]=p.cpu().numpy()
    return score, path

def main():
    device,hw=configure_cuda(); cols=feature_columns(); cal=trading_calendar()
    report={'protocol':'path_probe','model':'mse-path02','windows':{},'hardware':hw}
    for seed in SEEDS:
        wf=DEST.parent/f'uniform_mse_path02_s{seed}_weights.pt'
        if not wf.exists(): raise SystemExit(f'缺少权重：{wf}（先跑 --save-weights）')
        state=torch.load(wf,map_location='cpu',weights_only=False)
        model=new_model('joint',seed); model.load_state_dict(state); model.to(device)
        print(f'seed {seed} 权重载入，参数 {sum(p.numel() for p in model.parameters())}',flush=True)
        for w in DEV:
            raw,_,bars=load_window(w,cols)
            # 复用 uniform 脚本的归一化：从训练窗 fit（短窗固定），这里重建需同 fit 段
            from scripts.experiments.return_path_joint_data import Targets, fit_norms
            from scripts.experiments.return_path_joint_protocol import TRAIN
            tr,_,tb=load_window(TRAIN,cols); tt=aligned_paths(tr,tb,TRAIN)
            tbz=make_t=(np.isfinite(tt[:,-1])).astype(float)
            # 与 §19 完全一致的归一化：只在 fit(<2022-11-01) 上拟合
            dts=tr.keys['date'].to_numpy()
            q=np.where(tbz,np.exp(10*(pd.Series(np.where(tbz,tt[:,-1],np.nan)).groupby(dts).rank(pct=True).to_numpy()-1)),0).astype(np.float32)
            mm=np.isfinite(tt); yy=np.where(mm,tt/PATH_UNIT,0).astype(np.float32)
            fm=mm.copy()
            for i,dt in enumerate(tr.dates):
                if dt>='2022-11-01': fm[tr.parts[i]]=False
            steps=[i for i in range(len(tr.dates)) if mm[tr.parts[i]].any() and tr.dates[i]<'2022-11-01']
            norms=fit_norms(tr,Targets(q,yy,fm,steps))
            del tr,tb,tt
            from scripts.experiments.return_path_joint_data import DeviceWindow
            dat=DeviceWindow(raw,norms,device)
            y=aligned_paths(raw,bars,w)   # [n,7] 真实 R1..R7
            score,pp=predict_paths(model,dat,len(raw.keys),device)
            pp=pp*PATH_UNIT  # 还原到收益量纲
            dates=raw.keys['date'].to_numpy(); codes=raw.keys['code'].to_numpy()
            # A 路径预测量化
            acc={}
            for h in range(7):
                yt=y[:,h]; yp=pp[:,h]
                m=np.isfinite(yt)&np.isfinite(yp)
                ics=[]; maes=[]; rmses=[]
                for dt in np.unique(dates):
                    g=dates==dt; gm=g&m
                    if gm.sum()<50: continue
                    ics.append(ic(yp[gm],yt[gm]))
                    maes.append(np.abs(yp[gm]-yt[gm]).mean())
                    rmses.append(np.sqrt(((yp[gm]-yt[gm])**2).mean()))
                acc[f'R{h+1}']={'ic':boot(ics),'mae_pct':round(float(np.mean(maes))*100,4),
                                'rmse_pct':round(float(np.mean(rmses))*100,4)}
            # 形状：预测路径的最深负点位置 vs 真实
            shape_pred=[]; shape_true=[]
            for dt in np.unique(dates):
                g=dates==dt
                if g.sum()<50: continue
                a=np.nanmin(pp[g],axis=0); b=np.nanmin(y[g],axis=0)
                if np.isfinite(a).all() and np.isfinite(b).all():
                    shape_pred.append(int(np.nanargmin(pp[g],axis=0)[0] if False else np.nanargmin(np.nanmin(pp[g],axis=0))))
                    shape_true.append(int(np.nanargmin(np.nanmin(y[g],axis=0))))
            # B 路径入场：Top-N 中筛「先跌后回升」
            entry={}
            for N in (20,50):
                arms={'all':[],'dip':[]}
                for dt in np.unique(dates):
                    g=dates==dt; sc=score[g]; yy=y[g,-1]; pr=pp[g]
                    ok=np.isfinite(sc)&np.isfinite(yy)&np.isfinite(pr).all(1)
                    if ok.sum()<N: continue
                    sc,yy,pr=sc[ok],yy[ok],pr[ok]
                    top=np.argsort(-sc)[:N]
                    arms['all'].append(yy[top].mean())
                    dip=np.array([i for i in top if pr[i,:].min()<0 and pr[i,-1]>0])
                    if len(dip): arms['dip'].append(yy[dip].mean())
                entry[f'top{N}']={'all':boot(arms['all']),'dip':boot(arms['dip']),
                                  'dip_days':len(arms['dip']),'all_days':len(arms['all'])}
            report['windows'][f's{seed}/{w.name}']={'accuracy':acc,
                'shape_argmin_match':round(float(np.mean(np.array(shape_pred)==np.array(shape_true))),4) if shape_pred else None,
                'entry':entry,'rows':len(raw.keys)}
            del raw,dat
            torch.cuda.empty_cache()
            print(f'  s{seed} {w.name} done',flush=True)
    path=DEST/'diagnostics.json'
    if path.exists(): raise SystemExit(f'拒绝覆盖：{path}')
    text=json.dumps(report,ensure_ascii=False,indent=2); path.write_text(text+'\n',encoding='utf-8')
    print(f'saved {path}',flush=True)

if __name__=='__main__': main()
