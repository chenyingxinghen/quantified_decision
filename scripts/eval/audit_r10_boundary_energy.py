"""Explain missing event Energy on already archived mature delisting rows."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from core.eval.fold_archive import file_sha,read_json,write_json
from scripts.experiments import train_r10_settled as train
ROOT=train.OUT.parent
OUT=ROOT/'r10_boundary_energy_audit_v1'

def main():
    records=[]; inputs={str(Path(__file__)):file_sha(Path(__file__))}
    for year in (2020,2022):
        source=ROOT/'r10_score_grad_v1'/f'fixed_{year}_7.parquet'
        manifest=ROOT/'r10_score_grad_v1/complete.json'
        assert file_sha(source)==read_json(manifest)['outputs'][source.name]
        inputs[str(source)]=file_sha(source)
        gone=pd.read_parquet(source,filters=[('gone','==',True)])
        for sy,part in gone.groupby(gone.date.str[:4]):
            path=train.rep.cfg.LABELS_CAUSAL_DIR/f'labels_causal_{sy}.parquet'
            bound=read_json(train.OUT/'A_C_D_K20_K20H5'/str(year)/'binding.json')['hashes']
            assert file_sha(path)==bound[str(path)]
            inputs[str(path)]=file_sha(path)
            cols=['date','code','can_enter','up_conf','trend_strength','event_observed','is_censored','is_stuck','exit_reason','exit_date']
            z=part.merge(pd.read_parquet(path,columns=cols),on=['date','code'],how='left',validate='1:1',indicator=True)
            assert z['_merge'].eq('both').all()
            for scope,subset in [('all',z),('extreme',z[z.extreme])]:
                for reason,g in subset.groupby('exit_reason',dropna=False):
                    records.append(dict(fold=year,train_year=int(sy),scope=scope,exit_reason=reason,n=len(g),
                        energy_finite=int(g.energy.notna().sum()),can_enter=int(g.can_enter.eq(1).sum()),
                        event_observed=int(g.event_observed.eq(1).sum()),censored=int(g.is_censored.eq(1).sum()),
                        stuck=int(g.is_stuck.eq(1).sum()),up_conf_missing=int(g.up_conf.ne(1).sum()),
                        strength_nonpositive=int((g.trend_strength.le(0)|~np.isfinite(g.trend_strength)).sum())))
    OUT.mkdir(exist_ok=True)
    d=pd.DataFrame(records); d.to_csv(OUT/'reasons.csv',index=False)
    s=d.groupby(['fold','scope','exit_reason']).sum(numeric_only=True).drop(columns='train_year').reset_index()
    s.to_csv(OUT/'summary.csv',index=False)
    write_json(OUT/'complete.json',dict(complete=True,inputs=inputs,outputs={p.name:file_sha(p) for p in OUT.glob('*.csv')}))
    print(s.to_string(index=False))
if __name__=='__main__':main()
