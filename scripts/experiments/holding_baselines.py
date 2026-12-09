"""持有收益的基线对照：模型 Top5 到底是 alpha 还是 beta/彩票。

对同一 Val 逐日 Top5（持 5 日、round-trip 0.0021）比较：
  model       LGBM seed7 预测
  random      随机 5 只（10 次平均）
  momentum    ret_20_cs 最高
  smallcap    log_mktcap_cs 最低（小市值）
  limitup     limitup_cnt60_cs 最高（涨停基因）
指标：净收益均值 / 中位数 / 5%-winsor 均值、相对合格池等权超额、命中率。
"""
from __future__ import annotations
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
from config import pipeline as cfg
from core.data.panels import RANK_EXTRA_COLS, load_rank_panel, rank_pool_columns
from core.models import NormStats
from scripts.models.common import date_masks, feature_selection, write_report
from scripts.experiments.holding_return_eval import fit_lgbm, COST_RT, TOP_K, daily_trade

t0=time.time()
base=rank_pool_columns()
panel=load_rank_panel(range(2009,2025), feature_cols=base, only_events=True, extra_cols=RANK_EXTRA_COLS)
feat=[c for c in (feature_selection("rank").get("features") or base+RANK_EXTRA_COLS) if c in panel.columns]
panel=panel[np.isfinite(panel["energy_label"])].reset_index(drop=True)
m=date_masks(panel["date"]); df=panel[m["train"]|m["val"]].reset_index(drop=True)
masks=date_masks(df["date"]); tr,va=masks["train"],masks["val"]
dva=df.loc[va,"date"].astype(str).to_numpy(); fwd=df.loc[va,"fwd5"].to_numpy(float)
norm=NormStats.fit(df.loc[tr,feat].to_numpy(float))
Xtr=norm.transform(df.loc[tr,feat].to_numpy(float)); Xva=norm.transform(df.loc[va,feat].to_numpy(float))
ytr=df.loc[tr,"energy_label"].to_numpy(float)
p_model=fit_lgbm(Xtr,ytr,Xva,7)
P1,P99=np.nanpercentile(fwd,[1,99])

def stats(pred,label):
    d=daily_trade(dva,pred,fwd)
    # 中位数/winsor：重算逐笔
    tmp=pd.DataFrame({"d":dva,"p":pred,"f":fwd}).dropna()
    rows=[]
    for _,g in tmp.groupby("d",sort=True):
        if len(g)<TOP_K: continue
        sel=g.iloc[np.argsort(-g["p"].to_numpy(),kind="stable")[:TOP_K]]
        rows.append((sel["f"].mean()-COST_RT, g["f"].mean(), float(sel["f"].gt(0).mean())))
    r=pd.DataFrame(rows,columns=["net","univ","hit"])
    tmp["fc"]=tmp["f"].clip(P1,P99)
    rows2=[]
    for _,g in tmp.groupby("d",sort=True):
        if len(g)<TOP_K: continue
        sel=g.iloc[np.argsort(-g["p"].to_numpy(),kind="stable")[:TOP_K]]
        rows2.append(sel["fc"].mean()-COST_RT)
    return {"net_mean":float(r["net"].mean()),"net_median":float(r["net"].median()),
            "net_winsor":float(np.mean(rows2)),"excess":float((r["net"]-r["univ"]).mean()),
            "hit":float(r["hit"].mean()),"days":len(r)}

out={"cost_rt":COST_RT,"winsor_bounds":[float(P1),float(P99)],"variant":"LGBM seed7 / Val 2023-24"}
out["model"]=stats(p_model,"model")
rng=np.random.default_rng(7)
rs=[stats(rng.normal(size=len(fwd)),f"rand{i}") for i in range(10)]
out["random"]={k:float(np.mean([r[k] for r in rs])) for k in ("net_mean","net_median","net_winsor","excess","hit")}
for name,col in (("momentum","skip1_mom20_cs"),("smallcap","log_mktcap_cs"),("limitup","limitup_cnt60_cs")):
    s=df.loc[va,col].to_numpy(float)
    if name=="smallcap": s=-s
    out[name]=stats(s,name)
def yearly(pred,label):
    d=pd.DataFrame({"d":dva,"p":pred,"f":fwd}).dropna()
    rows=[]
    for _,g in d.groupby("d",sort=True):
        if len(g)<TOP_K: continue
        sel=g.iloc[np.argsort(-g["p"].to_numpy(),kind="stable")[:TOP_K]]
        rows.append((g["d"].iloc[0], sel["f"].mean()-COST_RT, g["f"].mean()))
    r=pd.DataFrame(rows,columns=["d","net","univ"]); r["y"]=r["d"].str[:4]
    return {y:{"net":float(g["net"].mean()),"excess":float((g["net"]-g["univ"]).mean()),"days":len(g)}
            for y,g in r.groupby("y")}
out["yearly"]={"model":yearly(p_model,"m"),
               "momentum":yearly(df.loc[va,"skip1_mom20_cs"].to_numpy(float),"m")}
write_report("holding_baselines",out)
for k,v in out.items():
    if isinstance(v,dict): print(k, {kk:round(vv,5) for kk,vv in v.items()})
print('seconds',round(time.time()-t0,1))
