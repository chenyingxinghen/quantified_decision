"""Late replication folds. Price-limit gaps censor the affected ATR paths only."""
import sys
import gc
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, write_json
from core.labels.atr_exit import atr_labels, KEY, FIELDS
from scripts.experiments import train_r10_replication as base


def censor_paths(keys, bars, calendar, *, cutoff):
    trading = bars.volume.gt(0) & bars.tradestatus.eq(1)
    bad = trading & (~np.isfinite(bars.limit_pct) | ~np.isfinite(bars.preclose) | (bars.preclose <= 0))
    if not bad.any():
        return atr_labels(keys,bars,calendar,cutoff=cutoff)
    # The first unavailable trading rule ends our observation, even if an exit
    # would have been possible later. Never use a guessed price limit.
    quotes = bars.copy()
    quotes.loc[bad,'tradestatus'] = 0
    lab = atr_labels(keys,quotes,calendar,cutoff=cutoff)
    days = pd.Index(calendar)
    missing = bars.loc[bad & bars.date.le(cutoff)].groupby('code').date
    by_code = lab.groupby('code').indices
    censored = np.zeros(len(lab),bool)
    for code, dates in missing:
        if code not in by_code:
            continue
        ids = by_code[code]
        gaps = np.sort(days.get_indexer(dates))
        t = days.get_indexer(lab.date.iloc[ids])
        end = days.get_indexer(lab.exit_date.iloc[ids])
        pending = lab.reason.iloc[ids].eq('censored').to_numpy()
        end = np.where(end>=0,end,np.where(pending,len(days),t+1))
        censored[ids] = gaps.searchsorted(end,'right') > gaps.searchsorted(t,'right')
    lab.loc[censored,'reason'] = 'unknown_limit'
    lab.loc[censored,['net','gross','hold','atr_over_entry','blocked_days']] = np.nan
    lab.loc[censored,['entry_date','exit_date']] = None
    lab.loc[censored,'filled'] = False
    lab.loc[censored,'extended'] = False
    return lab


def run_year(year):
    if year not in (2020,2022):
        raise ValueError(year)
    folder = base.OUT/str(year)
    meta = base.binding(year,[Path(__file__)],base.ARMS)
    meta['atr_gap_policy'] = 'censor at first missing trading limit after signal through exit'
    if not base.open_fold(folder,meta):
        return
    print('loading',year,flush=True)
    fold = base.f.base.Fold(year,folder)
    cal = pd.Index(base.trading_calendar())
    stats = []

    def batched(keys,bars,days,*,cutoff):
        chunks = []
        codes = keys.code.unique()
        for i in range(0,len(codes),500):
            batch = codes[i:i+500]
            k = keys.loc[keys.code.isin(batch)]
            b = bars.loc[bars.code.isin(batch),FIELDS]
            part = censor_paths(k,b,days,cutoff=cutoff)
            part.index = k.index
            chunks.append(part)
        lab = pd.concat(chunks).sort_index()
        stats.append(dict(cutoff=cutoff,total=len(lab),unknown_limit=int(lab.reason.eq('unknown_limit').sum())))
        print('ATR',stats[-1],flush=True)
        return lab

    with patch.object(base,'atr_labels',batched):
        data = base.training_labels(fold,folder,cal)
        lab = base.validation(fold,cal)
    write_json(folder/'atr_gaps.json',stats)
    daily = []
    for seed in base.SEEDS:
        for arm in base.ARMS:
            model = base.fit(folder,fold,seed,arm,data[arm])
            daily.append(base.evaluate(model,fold,lab,arm,seed))
    base.seal(folder,meta,daily,lab)


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(base.f.ref.LOCK):
        for year in (2020,2022):
            run_year(year)
            gc.collect()
            torch.cuda.empty_cache()
