"""动量残差与组合检验：模型在动量之外还有没有增量。

对官方 Val（2023-01-01~2024-10-08）：
  model       LGBM seed7 预测（64 列）
  mom         skip1_mom20_cs
  residual    逐日把 pred 对 mom 做截面 OLS，取残差排序
  combo(w)     逐日 z(pred)、z(mom) 按 w 加权
指标：NDCG@5（对 energy）、持有净收益/超额（对 fwd5，成本 0.0021）、Top5 与动量重合度。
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
from scripts.experiments.feature_screening import eval_val
from scripts.experiments.holding_return_eval import fit_lgbm, daily_trade

t0=time.time()
base=rank_pool_columns()
panel=load_rank_panel(range(2009,2025), feature_cols=base, only_events=True, extra_cols=RANK_EXTRA_COLS)
feat=[c for c in (feature_selection("rank").get("features") or base+RANK_EXTRA_COLS) if c in panel.columns]
panel=panel[np.isfinite(panel["energy_label"])].reset_index(drop=True)
m=date_masks(panel["date"]); df=panel[m["train"]|m["val"]].reset_index(drop=True)
masks=date_masks(df["date"]); tr,va=masks["train"],masks["val"]
norm=NormStats.fit(df.loc[tr,feat].to_numpy(float))
Xtr=norm.transform(df.loc[tr,feat].to_numpy(float)); Xva=norm.transform(df.loc[va,feat].to_numpy(float))
import os
TGT=os.environ.get("TGT","energy")
ytr=df.loc[tr,"energy_label"].to_numpy(float) if TGT=="energy" else df.loc[tr,"fwd5"].fillna(0.0).to_numpy(float)
pred=fit_lgbm(Xtr, ytr, Xva, 7)
dva=df.loc[va,"date"].astype(str).to_numpy(); y=df.loc[va,"energy_label"].to_numpy(float)
fwd=df.loc[va,"fwd5"].to_numpy(float); mom=df.loc[va,"skip1_mom20_cs"].to_numpy(float)

tmp=pd.DataFrame({"d":dva,"p":pred,"m":mom,"f":fwd,"y":y}).dropna(subset=["d","p","m","f"])
def z(s):  # 逐日 z
    return (s - s.mean())/ (s.std(ddof=0) or 1.0)
tmp["pz"]=tmp.groupby("d")["p"].transform(z)
tmp["mz"]=tmp.groupby("d")["m"].transform(z)
# 逐日残差：p ~ a + b·m
def resid(g):
    b=np.polyfit(g["mz"].to_numpy(), g["pz"].to_numpy(), 1)
    return g["pz"].to_numpy() - (b[0]*g["mz"].to_numpy()+b[1])
tmp["res"]=tmp.groupby("d",group_keys=False).apply(lambda g: pd.Series(resid(g), index=g.index))
def ev(col):
    out=eval_val(tmp["d"].to_numpy(), tmp[col].to_numpy(), tmp["y"].to_numpy())
    out.update({f"hold_{k}":v for k,v in daily_trade(tmp["d"].to_numpy(), tmp[col].to_numpy(), tmp["f"].to_numpy()).items()})
    return out
res={"model":ev("pz"),"mom":ev("mz"),"residual":ev("res")}
for w in (0.2,0.4,0.5,0.6,0.8):
    tmp[f"c{w}"]=w*tmp["pz"]+(1-w)*tmp["mz"]
    res[f"combo_{w}"]=ev(f"c{w}")
# Top5 与动量重合
def top5(col):
    s={}
    for d,g in tmp.groupby("d",sort=False):
        s[d]=set(g.index[np.argsort(-g[col].to_numpy(),kind="stable")[:5]])
    return s
a,b=top5("pz"),top5("mz")
jac=np.mean([len(a[d]&b[d])/len(a[d]|b[d]) for d in a])
out={"jaccard_model_mom":float(jac),"seconds":round(time.time()-t0,1),"variants":res}
write_report(f"momentum_residual_{TGT}",out)
for k,v in res.items():
    print(f"{k:12s} NDCG={v['ndcg5']:.4f} net={v['hold_net_per_trade']:+.5f} "
          f"excess={v['hold_excess_vs_universe']:+.5f} hit={v['hold_hit_rate']:.3f}")
print("Top5 Jaccard(model, mom) = %.3f"%jac)
