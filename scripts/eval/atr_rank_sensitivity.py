"""Sensitivity to evaluation dates and to limiting Energy pairs to common mature targets."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
from core.eval.fold_archive import file_sha, read_json, write_json
from scripts.eval import audit_atr_rank as audit, audit_atr_exit as screen

OUT = audit.OUT.parent/'atr_rank_sensitivity_v1'


def prior(year, seed, source, labels, pool):
    path = screen.archived(source, year, f'live_s{seed}.parquet')
    frame = audit.score(pd.read_parquet(path), labels, pool)
    return frame.set_index('date').net_excess


def main():
    inputs = {str(p):file_sha(p) for p in [Path(__file__), Path(audit.__file__), Path(screen.__file__),
              *(root/'complete.json' for root in [audit.OUT, screen.OUT, *screen.SOURCES.values()])]}
    for root in (audit.OUT, screen.OUT):
        manifest = read_json(root/'complete.json')
        for name, digest in manifest['outputs'].items():
            if not manifest['complete'] or file_sha(root/name) != digest:
                raise ValueError(name)
    daily = pd.read_parquet(audit.OUT/'daily.parquet')
    wide = daily.pivot(index=['year','seed','date'],columns='arm',values='net_excess')
    live = wide.filter(like='_live')
    sensitivity = []
    for scope, table in [('live',live),('both',wide)]:
        t = table.dropna()
        pairs = [('r10_live','energy_live'),('atr_net_live','energy_live')]
        if scope == 'both':
            pairs.extend((s,s.replace('_live','_off')) for s in live.columns)
        for left,right in pairs:
            diff = t[left]-t[right]
            months = diff.index.get_level_values('date').str[:7]
            for month in months.unique():
                delta = diff[months!=month].groupby(level=[0,1]).mean().mean()
                sensitivity.append(dict(scope=scope,left=left,right=right,omitted=month,delta=delta))
    comparisons = []
    for year, fold in live.groupby(level='year'):
        labels = pd.read_parquet(screen.OUT/f'labels_{year}.parquet').set_index(audit.KEY)
        pool = labels.groupby(level='date')[['net','gross','r_10']].mean()
        for seed, group in fold.groupby(level='seed'):
            t = group.droplevel(['year','seed']).copy()
            for name in screen.SOURCES:
                t[name] = prior(year,seed,name,labels,pool)
            t = t.dropna()
            comparisons.append(dict(year=year,seed=seed,days=len(t),**t.mean().to_dict()))
    months = pd.DataFrame(sensitivity)
    controls = pd.DataFrame(comparisons)
    print(months.groupby(['scope','left','right']).delta.agg(['min','max'])*100)
    print(controls.to_string(index=False))
    print(controls.mean())
    OUT.mkdir()
    months.to_csv(OUT/'omit_month.csv',index=False)
    controls.to_csv(OUT/'prior.csv',index=False)
    write_json(OUT/'complete.json', dict(complete=True, inputs=inputs,
               outputs={p.name:file_sha(p) for p in OUT.iterdir()}))


if __name__ == '__main__':
    main()
