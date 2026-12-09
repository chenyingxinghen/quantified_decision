"""三个 rank 目标对照：energy_label / fwd5 / alpha_trend_xs（变窗口趋势捕获）。

alpha_trend_xs = 当日事件池内的 percentile( event_return_resid × sqrt(hold_days) / daily_resid_sum_abs )
  - 变窗口（持有到趋势结束，上限 60 日），不是固定 5 日；
  - 乘 √L 而不是除 L：保留"长趋势更值钱"的长度红利，同时按路径长度做风险调整；
  - 日内分位：有界、无 clip 饱和，跨窗口可比。

评价用**事件收益**（与退出规则一致）：每笔 = event_return − 0.0021，另报相对当日事件池等权超额、
命中率、平均持有天数、按持有期分层（≤5 日 / >20 日）的净收益。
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
from scripts.experiments.holding_return_eval import fit_lgbm, COST_RT
from scripts.experiments.feature_screening import eval_val

t0=time.time()
CFG={"num_leaves":15,"min_data_in_leaf":200,"feature_fraction":0.6,
     "bagging_fraction":0.8,"bagging_freq":1,"lambda_l2":1.0}

base=rank_pool_columns()
panel=load_rank_panel(range(2009,2025), feature_cols=base, only_events=True, extra_cols=RANK_EXTRA_COLS)
feat=[c for c in (feature_selection("rank").get("features") or base+RANK_EXTRA_COLS) if c in panel.columns]
panel=panel[np.isfinite(panel["energy_label"])].reset_index(drop=True)

# 并入事件收益与持有期
frames=[]
for y in range(2009,2025):
    L=pd.read_parquet(cfg.LABELS_DIR/f"labels_{y}.parquet",
        columns=["date","code","event_return","event_return_resid","hold_days","daily_resid_sum_abs","is_censored"])
    L["date"]=L["date"].astype(str)
    frames.append(L)
L=pd.concat(frames, ignore_index=True)
panel=panel.merge(L, on=["date","code"], how="left", suffixes=("","_lab"))
ok=(panel["hold_days"].fillna(0)>0)&(panel["daily_resid_sum_abs"].fillna(0)>0)&np.isfinite(panel["event_return_resid"])
sr=np.where(ok, panel["event_return_resid"]*np.sqrt(panel["hold_days"])/panel["daily_resid_sum_abs"], np.nan)
panel["trend_sr"]=sr
panel["alpha_trend_xs"]=panel.groupby("date")["trend_sr"].rank(pct=True)
print(f"rows={len(panel)} sr_notna={np.isfinite(sr).mean():.3f}", flush=True)

m=date_masks(panel["date"]); df=panel[m["train"]|m["val"]].reset_index(drop=True)
mk=date_masks(df["date"]); tr,va=mk["train"],mk["val"]
norm=NormStats.fit(df.loc[tr,feat].to_numpy(float))
Xtr=norm.transform(df.loc[tr,feat].to_numpy(float)); Xva=norm.transform(df.loc[va,feat].to_numpy(float))
dva=df.loc[va,"date"].astype(str).to_numpy()

def event_metrics(pred, label_name):
    t=df.loc[va,["date","event_return","hold_days","alpha_trend_xs","energy_label","fwd5"]].copy()
    t["p"]=pred; t=t[np.isfinite(t["p"])&np.isfinite(t["event_return"])]
    per=[]
    for dt,g in t.groupby("date",sort=True):
        if len(g)<5: continue
        sel=g.iloc[np.argsort(-g["p"].to_numpy(),kind="stable")[:5]]
        per.append((sel["event_return"].mean()-COST_RT, g["event_return"].mean(),
                    float(sel["event_return"].gt(0).mean()), float(sel["hold_days"].mean())))
    r=pd.DataFrame(per,columns=["net","univ","hit","hold"])
    nd=eval_val(dva, pred, t["alpha_trend_xs"].to_numpy()) if label_name else {}
    return {"hold_net":float(r["net"].mean()),"hold_excess":float((r["net"]-r["univ"]).mean()),
            "hold_hit":float(r["hit"].mean()),"avg_hold_days":float(r["hold"].mean()),
            "days":len(r),"ndcg_on_alpha_trend":nd.get("ndcg5"),
            "short_net":float(r.loc[t.groupby("date").head(1).index.isin([]) if False else r.index, "net"].mean())}

res={}
# 动量基线（事件收益尺）
mom=df.loc[va,"skip1_mom20_cs"].to_numpy(float)
t=pd.DataFrame({"d":dva,"p":mom,"er":df.loc[va,"event_return"].to_numpy(float),
                "hold":df.loc[va,"hold_days"].to_numpy(float)}).dropna()
rows=[]
for dt,g in t.groupby("d",sort=True):
    if len(g)<5: continue
    sel=g.iloc[np.argsort(-g["p"].to_numpy(),kind="stable")[:5]]
    rows.append((sel.er.mean()-COST_RT, g.er.mean(), (sel.er>0).mean(), sel.hold.mean()))
r=pd.DataFrame(rows,columns=["net","univ","hit","hold"])
res["momentum"]={"hold_net":float(r.net.mean()),"hold_excess":float((r.net-r.univ).mean()),
                 "hold_hit":float(r.hit.mean()),"avg_hold_days":float(r.hold.mean()),"days":len(r)}
print(f"{'momentum':16s} net={r.net.mean():+.5f} excess={(r.net-r.univ).mean():+.5f} hit={r.hit.mean():.3f} hold={r.hold.mean():.1f}d", flush=True)

for tgt in ("energy_label","fwd5","alpha_trend_xs"):
    y=df.loc[tr,tgt].fillna(0.0).to_numpy(float)
    t1=time.time()
    pred=fit_lgbm(Xtr,y,Xva,7)
    met=event_metrics(pred,tgt)
    # 分层：按持有期
    tmp=pd.DataFrame({"d":dva,"p":pred,"er":df.loc[va,"event_return"].to_numpy(float),
                      "hold":df.loc[va,"hold_days"].to_numpy(float)}).dropna()
    sel_rows=[]
    for dt,g in tmp.groupby("d",sort=True):
        sel=g.iloc[np.argsort(-g["p"].to_numpy(),kind="stable")[:5]]
        sel_rows.append(sel)
    S=pd.concat(sel_rows)
    met["net_short_le5"]=float((S.loc[S["hold"]<=5,"er"].mean())-COST_RT)
    met["n_short"]=int((S["hold"]<=5).sum())
    met["net_long_gt20"]=float((S.loc[S["hold"]>20,"er"].mean())-COST_RT) if (S["hold"]>20).any() else None
    met["n_long"]=int((S["hold"]>20).sum())
    met["seconds"]=round(time.time()-t1,1)
    res[tgt]=met
    print(f"{tgt:16s} net={met['hold_net']:+.5f} excess={met['hold_excess']:+.5f} hit={met['hold_hit']:.3f} "
          f"hold={met['avg_hold_days']:.1f}d NDCG={met['ndcg_on_alpha_trend']:.4f} "
          f"≤5d={met['net_short_le5']:+.4f}(n={met['n_short']}) >20d={met['net_long_gt20']}", flush=True)

write_report("target_ab", {"features":len(feat),"cost_rt":COST_RT,"train":int(tr.sum()),"val":int(va.sum()),
                           "results":res,"seconds":round(time.time()-t0,1)})
