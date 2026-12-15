"""按训练折独立生成跨年 ATR 标签和三种同日排序监督的共同掩码。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from config import pipeline as cfg
from core.data.annual_panel import annual_dates
from core.data.calendar import trading_calendar
from core.eval.fold_archive import file_sha, read_json, write_json
from core.labels.atr_exit import atr_labels, FIELDS, KEY
from core.labels.return_path import build_return_paths, BAR_COLUMNS
from core.models.joint_loss import mature_energy, EV
from scripts.eval.audit_atr_exit import ROOT, archived

OUT = ROOT / 'atr_train_targets_v3'


def pair_counts(frame):
    eligible = frame.loc[frame.common, ['date', 'energy', 'r_10', 'net']]
    def pairs(cols):
        n = eligible.groupby(['date', *cols], sort=False).size().to_numpy(dtype='int64')
        return int((n*(n-1)//2).sum())
    a, b, c = ['energy'], ['r_10'], ['net']
    total = pairs([])
    strict = total-pairs(a)-pairs(b)-pairs(c)+pairs(a+b)+pairs(a+c)+pairs(b+c)-pairs(a+b+c)
    return total, strict


def fold_labels(year, inputs):
    if year not in (2014, 2018):
        raise ValueError(year)
    folder = OUT / str(year)
    folder.mkdir()
    def source(p):
        if str(p) not in inputs:
            inputs[str(p)] = file_sha(p)
        return p
    audits = read_json(source(archived('mixed', year, 'label_audit.json')))[:-1]
    cutoff = audits[-1]['path']['quote_cap']
    cal = pd.Index(trading_calendar())
    first = cal.searchsorted(f'{year}-01-01')
    signal_cut, label_cut = str(cal[first-8]), str(cal[first-1])
    if cutoff != label_cut:
        raise ValueError((cutoff, label_cut))
    days = cal[cal <= cutoff]
    if days[-1] != cutoff or not days.is_unique:
        raise ValueError('calendar mismatch')
    inputs[f'calendar_{year}'] = list(days)
    cols = sorted(set(FIELDS).union(BAR_COLUMNS, ['limit_is_rebuilt']))
    bars = pd.concat([pd.read_parquet(source(cfg.CLEAN_DIR/f'daily_{y}.parquet'), columns=cols,
                                    filters=[('date','<=',cutoff)]) for y in range(2009, year)], ignore_index=True)
    if bars.limit_is_rebuilt.ne(0).any() or bars.loc[bars.date.ge('2010-01-01'),'limit_pct'].isna().any():
        raise ValueError('invalid price limit history')
    keys = []
    for y in range(2010, year):
        w = annual_dates(days, y)
        last = min(w.last_signal, signal_cut)
        snap = pd.read_parquet(source(cfg.FEATURES_DIR/f'features_{y}.parquet'), columns=KEY,
                               filters=[('date','>=',w.first), ('date','<=',last)])
        selected = bars.loc[bars.is_tradable.eq(1) & bars.date.between(w.first,last),KEY]
        keys.append(selected.merge(snap,on=KEY,validate='1:1').sort_values(KEY,ignore_index=True))
    candidates = pd.concat(keys,ignore_index=True)
    labels = atr_labels(candidates,bars,days,cutoff=cutoff)
    if not labels[KEY].equals(candidates) or labels.exit_date.dropna().gt(cutoff).any():
        raise ValueError('candidate alignment / maturity')
    if not np.array_equal(labels.net.notna(), labels.exit_date.notna()):
        raise ValueError('exit without quote')
    summaries = []
    offset = 0
    for y, k, audit in zip(range(2010,year),keys,audits,strict=True):
        d = labels.iloc[offset:offset+len(k)].reset_index(drop=True)
        offset += len(k)
        lab = pd.read_parquet(source(cfg.LABELS_CAUSAL_DIR/f'labels_causal_{y}.parquet'), columns=[*EV,'exit_date'])
        d['energy'], check = mature_energy(k,lab,cutoff)
        path = build_return_paths(bars,days,start=k.date.min(),end=k.date.max(),
                                  label_end=audit['path']['quote_cap'],horizon=10,terminal_only=True)
        d = d.merge(path[KEY+['r_10']], on=KEY, how='left', validate='1:1')
        if check != audit['energy'] or d.r_10.count() != audit['path']['finite_by_horizon'][-1]:
            raise ValueError((year,y,check,audit))
        d['common'] = d[['energy','r_10','net']].notna().all(axis=1)
        total, strict = pair_counts(d)
        row = dict(fold=year, year=y, last=k.date.max(), cutoff=cutoff, candidates=len(d),
                   energy=d.energy.count(), r10=d.r_10.count(), atr=d.net.count(),
                   common=d.common.sum(), pairs=total, strict=strict,
                   cross_year=d.exit_date.gt(f'{y}-12-31').sum(),
                   censored=d.reason.eq('censored').sum(), invalid=d.reason.isin(['invalid_atr','missing_open']).sum(),
                   rejected=d.reason.isin(['suspended','limit_up']).sum())
        print(row,flush=True)
        summaries.append(row)
        d.to_parquet(folder/f'train_{y}.parquet',index=False)
    return summaries


def main():
    OUT.mkdir(exist_ok=False)
    inputs = {str(p):file_sha(p) for p in [Path(__file__),cfg.ROOT/'core/labels/atr_exit.py',
              cfg.ROOT/'core/models/joint_loss.py',cfg.ROOT/'core/labels/return_path.py',
              cfg.ROOT/'core/data/annual_panel.py']}
    rows = [r for fold in (2014,2018) for r in fold_labels(fold,inputs)]
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'coverage.csv',index=False)
    print(frame.groupby('fold').sum(numeric_only=True).to_string())
    write_json(OUT/'complete.json',dict(complete=True,inputs=inputs,outputs={
        str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.is_file()}))


if __name__ == '__main__':
    main()
