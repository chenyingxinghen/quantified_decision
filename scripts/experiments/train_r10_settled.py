"""Train R10 experiments with suspension/delisting settlement in a separate archive."""
import argparse
import gc
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from config.research import PATH_UNIT
from core.eval.fold_archive import exclusive_run, read_json, write_json
from core.labels import r10
from core.labels.atr_exit import atr_labels
from scripts.experiments import train_r10_k20h as combo
from scripts.experiments import train_r10_late as late

rep, f, head = combo.rep, combo.f, combo.head
OUT = rep.OUT.parent/'r10_settled_v1'
ARMS = (*rep.ARMS, *head.ARMS, combo.ARM)
YEARS = sorted((*rep.YEARS, *f.base.YEARS))


PLAN = rep.cfg.ROOT/'docs/当前工作计划/R10新标签重训对照.md'


def atr_for_fold(keys, bars, cal, cap, year):
    if year not in (2020, 2022):
        return atr_labels(keys, bars, cal, cutoff=cap)
    chunks = []
    codes = keys.code.unique()
    for start in range(0,len(codes),500):
        batch = codes[start:start+500]
        k = keys.loc[keys.code.isin(batch)]
        b = bars.loc[bars.code.isin(batch),late.FIELDS]
        part = late.censor_paths(k,b,cal,cutoff=cap)
        part.index = k.index
        chunks.append(part)
    result = pd.concat(chunks).reindex(keys.index)
    if not result[r10.KEY].equals(keys[r10.KEY]):
        raise ValueError('ATR batch alignment')
    print('ATR',cap,len(result),'unknown_limit',result.reason.eq('unknown_limit').sum(),flush=True)
    return result


def replace_endpoint(targets, lab):
    """Update only R10 and its market mean. Keep full precision for ranking."""
    _, path, market = targets
    y = lab.r_10.to_numpy(float)
    benchmark = r10.market_r10(lab).to_numpy(float)
    if path.shape != (len(y),10) or market.shape != (len(benchmark),10):
        raise ValueError('path alignment')
    scheduled = lab.r10_reason.eq('scheduled').to_numpy()
    old = path[:,9].cpu().numpy()
    np.testing.assert_array_equal(old[scheduled], (y[scheduled]/PATH_UNIT).astype(np.float32))
    if (np.isfinite(old) & ~scheduled & lab.r10_reason.ne('delisted').to_numpy()).any():
        raise ValueError('lost maturity')
    path[:,9] = torch.as_tensor(y/PATH_UNIT, device=path.device, dtype=path.dtype)
    market[:,9] = torch.as_tensor(benchmark/PATH_UNIT, device=market.device, dtype=market.dtype)
    return y, benchmark


def prepare(fold, folder, use_common):
    cal = pd.Index(rep.trading_calendar())
    first = cal.searchsorted(f'{fold.year}-01-01')
    signal, cut = cal[first-8], cal[first-1]
    audit = read_json(folder/'label_audit.json')
    if audit[-2]['path']['quote_cap'] != cut:
        raise ValueError('training boundary')
    keys = [p.panel.raw.keys.iloc[:len(p.rank)][r10.KEY].reset_index(drop=True) for p in fold.panels]
    if keys[-2].date.max() > signal:
        raise ValueError('unpurged signals')
    if use_common:
        bars = rep.quotes(2009,fold.year-1,cut)
        exits = atr_for_fold(pd.concat(keys[:-1],ignore_index=True),bars,cal,cut,fold.year)
        closed = np.isfinite(exits.net.to_numpy())
        del bars, exits
    full, common, offset = [], [], 0
    for i,(panel,k,meta) in enumerate(zip(fold.panels,keys,audit,strict=True)):
        validation = i == len(keys)-1
        cap = panel.panel.quote_end if validation else cut
        lab = r10.load_r10(k,cal,cap)
        y, benchmark = replace_endpoint(fold.targets[i],lab)
        path = meta['path']
        path['finite_by_horizon'][9] = int(np.isfinite(y).sum())
        path['market_finite_by_horizon'][9] = int(np.isfinite(benchmark).sum())
        path['r10_quote_cap'] = cap
        path['r10_reasons'] = lab.r10_reason.value_counts().to_dict()
        print(k.date.iat[0][:4], path['r10_reasons'], flush=True)
        if validation:
            bars = rep.quotes(fold.year-1,fold.year,cap)
            val = atr_for_fold(k,bars,cal,cap,fold.year)
            if not val[r10.KEY].equals(k) or val.exit_date.dropna().gt(cap).any():
                raise ValueError('ATR validation alignment')
            val = val.join(lab[['r_10','r10_date','r10_reason']])
            continue
        parts = panel.panel.raw.parts[:panel.days]
        valid = np.isfinite(y)
        full.append((y,[np.flatnonzero(valid[s])+s.start for s in parts]))
        if use_common:
            valid &= closed[offset:offset+len(k)] & np.isfinite(fold.targets[i][0].cpu().numpy())
            common.append((y,[np.flatnonzero(valid[s])+s.start for s in parts]))
            offset += len(k)
    write_json(folder/'label_audit.json',audit)
    return full, common, val


def arm_data(arm, fold, full, common):
    if arm in ('A','C'):
        panels = common if arm == 'A' else full
        return [(y, ids, np.zeros_like(y)) for y, ids in panels], f.train_epoch
    if arm == combo.ARM:
        return combo.prepare(fold,full), combo.train_epoch
    return head.prepare_arm(arm,fold,full)


def run_year(year, arms, folder, check):
    sources = [Path(m.__file__) for m in (r10,head,combo,late)]+[Path(__file__), PLAN]
    meta = rep.binding(year,sources,arms)
    meta.update(settlement='T+11 or first resumed open, confirmed delisting = -0.5')
    if not rep.open_fold(folder,meta):
        return
    print('Preparing fold',year,arms,flush=True)
    fold = f.base.Fold(year,folder)
    full, common, lab = prepare(fold,folder,'A' in arms)
    daily = []
    if not check:
        lab.to_parquet(folder/'labels.parquet',index=False)
    for arm in arms:
        data, step = arm_data(arm,fold,full,common)
        context = head.Interaction if arm == 'M' else f.ref.trial.Context
        if check:
            fold.work = fold.work[:1]
            run = f.base.Run('fixed',rep.SEEDS[0],False)
            model = context('live').cuda()
            model.load_state_dict(run.model.state_dict())
            run.model = model
            run.opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
            counts = step(run,fold,data,np.random.default_rng(rep.SEEDS[0]+100003))
            if not counts[3]:
                raise ValueError('empty pairs')
            print('GPU check',year,arm,counts,flush=True)
            continue
        for seed in rep.SEEDS:
            model = rep.fit(folder,fold,seed,arm,data,step=step,context=context)
            if arm == combo.ARM and 'K20' in arms:
                combo.check_draws(folder,folder,seed)
            result = rep.evaluate(model,fold,lab,arm,seed)
            result.to_parquet(folder/f'{arm}_s{seed}_live.parquet',index=False)
            daily.append(result)
            print('Validated',year,arm,seed,flush=True)
    if check:
        result = rep.evaluate(model,fold,lab,arm,rep.SEEDS[0])
        print('Validation check', result[['r10_ic','excess']].count().to_dict(),flush=True)
    else:
        rep.seal(folder,meta,daily,lab)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--years',type=int,nargs='+',choices=YEARS,required=True)
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=rep.ARMS)
    parser.add_argument('--check-only',action='store_true',help='one GPU update per arm, no saved models')
    args = parser.parse_args()
    arms = [a for a in ARMS if a in args.arms or (a == 'C' and 'D' in args.arms)]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(f.ref.LOCK):
        for year in args.years:
            if args.check_only:
                with TemporaryDirectory() as temp:
                    run_year(year,arms,Path(temp),True)
            else:
                run_year(year,arms,OUT/'_'.join(arms)/str(year),False)
            gc.collect()
            torch.cuda.empty_cache()
