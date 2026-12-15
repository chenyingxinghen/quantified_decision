"""E2 门控交互：把逐日全局门控换成市场×个股低秩双线性门控。

gate_i = 1 + 0.1*tanh((U·m) · (V·x_i))  —— 市场状态按个股特征调制。
与基准 mse-path02 单因素对照；非等容量臂，明确报告参数量。
判定见执行计划 §22。不写现役模型、不读 OOS。
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd, torch
import torch.nn.functional as F

from scripts.experiments.return_path_joint import configure_cuda, optimizer
from scripts.experiments.return_path_joint_data import (aligned_paths, feature_columns, load_window,
    DeviceWindow, fit_norms, Targets)
from scripts.experiments.return_path_joint_protocol import DEV, OUT, SEEDS, PATH_UNIT
from scripts.experiments.return_path_joint_model import CausalConv, masked_mean, historical_readout, ScoreHeads, listnet_loss
from scripts.experiments.return_path_joint_residual import MIN_GAIN, PATIENCE, SPLIT, WIDTH, boot, exposure, ic_daily, load_exposure, score_dev
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from core.eval import tilt as tl

DEST = Path(OUT).parent / "nn_diagnostics"
RANK = 12
MAX_EPOCHS, DEADLINE_S = 45, 1200
T0 = time.perf_counter()

def log(m): print(f"[{time.perf_counter()-T0:6.1f}s] {m}", flush=True)

class JointGateInteract(torch.nn.Module):
    def __init__(self, rank=RANK):
        super().__init__()
        self.rank = torch.nn.Sequential(torch.nn.Linear(49,32), torch.nn.GELU())
        self.stage = torch.nn.ModuleDict({
            "conv": torch.nn.Sequential(CausalConv(8), CausalConv(16,dilation=2), CausalConv(16,dilation=4)),
            "out": torch.nn.Sequential(torch.nn.Linear(48,16), torch.nn.GELU())})
        self.industry = torch.nn.ModuleDict({
            "conv": CausalConv(8), "out": torch.nn.Sequential(torch.nn.Linear(64,16), torch.nn.GELU())})
        self.market = torch.nn.ModuleDict({"conv": CausalConv(17)})
        self.gate_u = torch.nn.Linear(16, rank, bias=True)
        self.gate_v = torch.nn.Linear(64, rank, bias=True)
        self.fusion = torch.nn.Sequential(torch.nn.Linear(64,32), torch.nn.GELU(),
                                          torch.nn.Linear(32,16), torch.nn.GELU())
        self.heads = ScoreHeads()

    def forward(self, rank_x, stage, industry, member, market):
        r = self.rank(rank_x)
        h = self.stage["conv"](stage.transpose(1,2))
        mask = stage[...,-1].unsqueeze(1)
        s = self.stage["out"](torch.cat([masked_mean(h,mask,n) for n in (10,20,40)],dim=1))
        s = s * mask.any(dim=-1)
        stock = torch.cat((r,s),dim=1)
        g = industry.shape[0]
        if g:
            indicator = F.one_hot(member,num_classes=g+1).to(dtype=stock.dtype)[:,:g]
            peer = (indicator.T @ stock)/indicator.sum(dim=0).clamp_min(1).unsqueeze(1)
            ix = historical_readout(self.industry["conv"], industry)
            i = self.industry["out"](torch.cat((ix,peer),dim=1))
            i = F.pad(i,(0,0,0,1))[member]
        else:
            i = stock.new_zeros((len(stock),16))
        m = self.market["conv"](market.T.unsqueeze(0))
        m = 0.5*(m[...,-20:].mean(dim=-1)+m.mean(dim=-1))   # [1,16]
        z = torch.cat((stock,i),dim=1)                       # [n,64]
        u = self.gate_u(m)                                   # [1,r]
        v = self.gate_v(z)                                   # [n,r]
        gate = 1 + 0.1*torch.tanh((u*v).sum(dim=-1,keepdim=True))  # [n,1] 逐股
        return self.heads(self.fusion(z*gate))

def pack(raw, truth):
    term = np.isfinite(truth[:,-1])
    pct = pd.Series(np.where(term, truth[:,-1], np.nan)).groupby(raw.keys["date"]).rank(pct=True).to_numpy()
    mask = np.isfinite(truth)
    steps=[]
    for i,sl in enumerate(raw.parts):
        if mask[sl].any(): steps.append(i)
    return {"target":(10*(pct-0.5)).astype(np.float32), "term":term,
            "y":np.where(mask,truth/PATH_UNIT,0).astype(np.float32), "mask":mask, "steps":steps}

def step(model,opt,dat,tg,i,path_w):
    sl=dat.raw.parts[i]; opt.zero_grad(set_to_none=True)
    score,path=model(*dat.inputs(i,"joint"))
    term=torch.as_tensor(tg["term"][sl],device=score.device)
    rank = F.mse_loss(score[term],torch.as_tensor(tg["target"][sl],device=score.device)[term]) if term.any() else score.sum()*0
    total=rank
    if path_w:
        m=torch.as_tensor(tg["mask"][sl],device=score.device); y=torch.as_tensor(tg["y"][sl],device=score.device)
        cnt=m.sum(0); per=(F.smooth_l1_loss(path,y,reduction="none",beta=1.0)*m).sum(0)
        curve=(per/cnt.clamp_min(1)).sum()/(cnt>0).sum().clamp_min(1)
        total=total+path_w*curve
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,foreach=True)
    opt.step()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds",nargs="*",type=int,default=list(SEEDS))
    ap.add_argument("--path-w",type=float,default=0.2)
    ap.add_argument("--out",default="gate_interaction.json")
    a=ap.parse_args(); deadline=T0+DEADLINE_S
    device,hw=configure_cuda(); cols=feature_columns()
    raw,_,bars=load_window(__import__('scripts.experiments.return_path_joint_protocol',fromlist=['TRAIN']).TRAIN,cols)
    truth=aligned_paths(raw,bars,__import__('scripts.experiments.return_path_joint_protocol',fromlist=['TRAIN']).TRAIN)
    base=__import__('scripts.experiments.return_path_joint_data',fromlist=['make_targets']).make_targets(raw,truth)
    dates=raw.dates
    fit_idx=[i for i in base.steps if dates[i]<SPLIT]
    val_idx=[i for i in range(len(dates)) if dates[i]>=SPLIT and base.mask[raw.parts[i],-1].any()]
    mask=base.mask.copy()
    for i in range(len(dates)):
        if dates[i]>=SPLIT: mask[raw.parts[i]]=False
    norms=fit_norms(raw,Targets(base.q,base.y,mask,fit_idx))
    dat=DeviceWindow(raw,norms,device); tg=pack(raw,truth)
    report={"protocol":"gate_interaction","rank":RANK,"path_weight":a.path_w,"seeds":a.seeds,
            "runs":{},"dev":{},"hardware":hw}
    for seed in a.seeds:
        torch.manual_seed(seed)
        model=JointGateInteract(RANK).to(device); opt=optimizer(model)
        report.setdefault("params",sum(p.numel() for p in model.parameters()))
        rng=np.random.default_rng(seed)
        best,best_ic,best_ep,stale,curve=None,-9.0,-1,0,[]
        for ep in range(MAX_EPOCHS):
            if time.perf_counter()>deadline: log("硬停"); break
            model.train()
            for j in rng.permutation(fit_idx): step(model,opt,dat,tg,j,a.path_w)
            model.eval(); sc,ys,ds=[],[],[]
            with torch.inference_mode():
                for i in val_idx:
                    sl=raw.parts[i]; keep=base.mask[sl,-1]
                    if not keep.any(): continue
                    s=model(*dat.inputs(i,"joint"))[0]
                    k=int(keep.sum()); sc.append(s.cpu().numpy()[keep]); ys.append(truth[sl,-1][keep]); ds.append(np.full(k,dates[i]))
            vic=float(np.nanmean(ic_daily(np.concatenate(ds),np.concatenate(sc),np.concatenate(ys)))) if sc else -9.0
            curve.append(round(vic,5))
            if vic>best_ic+MIN_GAIN:
                best={k:v.detach().clone() for k,v in model.state_dict().items()}; best_ic,best_ep,stale=vic,ep+1,0
            else: stale+=1
            log(f"  s{seed} ep{ep+1:02d} val={vic:+.4f} best={best_ic:+.4f}@{best_ep}")
            if stale>=PATIENCE: break
        report["runs"][str(seed)]={"best_epoch":best_ep,"best_val_ic":round(best_ic,5),"curve":curve}
        if best is None: continue
        model.load_state_dict(best); dev={}
        for w in DEV:
            r2,_,b2=load_window(w,cols); d2=DeviceWindow(r2,norms,device); y2=aligned_paths(r2,b2,w)
            s2=np.empty(len(r2.keys),dtype=np.float32); model.eval()
            with torch.inference_mode():
                for i in range(len(r2.parts)):
                    s2[r2.parts[i]]=model(*d2.inputs(i,"joint"))[0].cpu().numpy()
            sc=pd.DataFrame({"date":r2.keys["date"].to_numpy(),"code":r2.keys["code"].to_numpy(),"score":s2})
            rt=pd.DataFrame({"date":r2.keys["date"].to_numpy(),"code":r2.keys["code"].to_numpy(),"r1":y2[:,0]})
            rt=rt[np.isfinite(rt["r1"])]; j=sc.merge(rt,on=["date","code"],how="inner")
            n_ref=int(np.median(sc.groupby("date").size()))
            wid=daily_weighted_ic(j["date"],j["score"],j["r1"],alpha_for_width(WIDTH,n_ref))
            se=tl.tilt_series(sc,rt,kind="breadth",top_n=20,ladder=tl.LADDER)
            dev[w.name]={"ic_r7":round(float(np.nanmean(ic_daily(r2.keys["date"],s2,y2[:,-1]))),5),
                "ic_r1":round(float(np.nanmean(ic_daily(r2.keys["date"],s2,y2[:,0]))),5),
                "wic_top5":boot(wid["ic"]),"active_top20":boot(se["active"]),
                "exposure":exposure(r2.keys["date"].to_numpy(),s2,r2.keys["code"].to_numpy(),load_exposure(w))}
            del r2,d2,y2; torch.cuda.empty_cache()
        report["dev"][str(seed)]=dev
        log(f"  s{seed} dev r7={[v['ic_r7'] for v in dev.values()]}")
        torch.cuda.empty_cache()
    path=DEST/a.out
    if path.exists(): raise SystemExit(f"拒绝覆盖：{path}")
    text=json.dumps(report,ensure_ascii=False,indent=2); path.write_text(text+"\n",encoding="utf-8")
    print(text); return 0

if __name__=="__main__":
    raise SystemExit(main())
