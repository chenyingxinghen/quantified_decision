"""Walk-forward replication of A/C/D with the original windows and ranking recipe."""
import argparse
import gc
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from config import pipeline as cfg
from config.research import PATH_UNIT
from core.data.calendar import trading_calendar
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.labels.atr_exit import FIELDS, KEY, atr_labels
from core.labels.return_path import BAR_COLUMNS, build_return_paths
from scripts.experiments import train_r10_coverage as coverage

f = coverage.f
OUT = coverage.OUT.parent / 'r10_replication_v2'
PLAN = cfg.ROOT / 'docs/当前工作计划/R10扩年复核与头部优化.md'
YEARS = (2012, 2016, 2020, 2022)
SEEDS = (7, 27)
ARMS = ('A', 'C', 'D')
EPOCHS = 8


def binding(year, scripts, arms):
    if year not in (*YEARS, *f.base.YEARS):
        raise ValueError(year)
    old = read_json(f.ref.OUT/'binding.json')
    files = {cfg.ROOT / name: sha for name, sha in old['sources'].items()}
    for name, sha in old['inputs'].items():
        if not any(str(y) in name for y in range(year+1, 2024)):
            files[cfg.ROOT/name] = sha
    for path, expected in files.items():
        if file_sha(path) != expected:
            raise ValueError(f'changed baseline input: {path}')
    for path in (PLAN, Path(__file__), Path(f.__file__), Path(coverage.__file__),
                 Path(coverage.prior.__file__), Path(coverage.prior.exits.__file__),
                 cfg.ROOT/'config/research.py', cfg.ROOT/'config/pipeline.py',
                 cfg.ROOT/'core/data/calendar.py', cfg.ROOT/'core/eval/fold_archive.py',
                 cfg.CLEAN_DIR/'market_daily.parquet', *scripts):
        files[path] = file_sha(path)
    return dict(year=year, seeds=list(SEEDS), epochs=EPOCHS, arms=list(arms),
                hashes={str(p): v for p,v in files.items()})


def quotes(first, last, cutoff):
    cols = sorted(set(FIELDS).union(BAR_COLUMNS, ['limit_is_rebuilt']))
    bars = pd.concat([pd.read_parquet(cfg.CLEAN_DIR/f'daily_{y}.parquet', columns=cols,
                      filters=[('date','<=',cutoff)]) for y in range(first,last+1)],ignore_index=True)
    if bars.limit_is_rebuilt.ne(0).any() or bars.date.max() > cutoff:
        raise ValueError('price limit history or cutoff')
    return bars


def r10(keys, bars, days, cap, expected):
    path = build_return_paths(bars,days[days <= cap],start=keys.date.min(),end=keys.date.max(),
                              label_end=cap,horizon=10,terminal_only=True)
    y = keys.merge(path[KEY+['r_10']],how='left',on=KEY,validate='1:1').r_10.to_numpy(float)
    np.testing.assert_array_equal((y/PATH_UNIT).astype(np.float32), expected.cpu().numpy())
    return y


def training_labels(fold, folder, cal):
    year = fold.year
    first = cal.searchsorted(f'{year}-01-01')
    signal, cut = cal[first-8], cal[first-1]
    audit = read_json(folder/'label_audit.json')[:-1]
    if audit[-1]['path']['quote_cap'] != cut:
        raise ValueError('maturity boundary')
    days = cal[cal <= cut]
    bars = quotes(2009, year-1, cut)
    keys = [p.panel.raw.keys.iloc[:len(p.rank)][KEY] for p in fold.panels[:-1]]
    whole = pd.concat(keys,ignore_index=True)
    if whole.date.max() > signal:
        raise ValueError('unpurged signals')
    exits = atr_labels(whole,bars,days,cutoff=cut)
    if not exits[KEY].equals(whole) or exits.exit_date.dropna().gt(cut).any():
        raise ValueError('ATR keys or maturity')
    closed = np.isfinite(exits.net.to_numpy())
    np.testing.assert_array_equal(closed, exits.exit_date.notna().to_numpy())
    del whole, exits
    offset, rows = 0, []
    data = {a: [] for a in ARMS}
    for i,(panel,k,meta) in enumerate(zip(fold.panels[:-1],keys,audit,strict=True)):
        cap = meta['path']['quote_cap']
        if cap > cut:
            raise ValueError('path after training cutoff')
        energy, path, _ = fold.targets[i]
        y = r10(k,bars,days,cap,path[:,-1])
        common = closed[offset:offset+len(k)] & np.isfinite(energy.cpu().numpy()) & np.isfinite(y)
        offset += len(k)
        parts = panel.panel.raw.parts[:panel.days]
        ids = [np.flatnonzero(common[s])+s.start for s in parts]
        full = coverage.full_ids(y,parts,ids)
        data['A'].append((y,ids,np.zeros_like(y)))
        data['C'].append((y,full,np.zeros_like(y)))
        data['D'].append((y,full,f.attention(y,full,50)))
        rows.append(dict(year=2010+i,cutoff=cut,last=k.date.max(),common=common.sum(),
                         full=np.isfinite(y).sum(),n=len(y)))
    pd.DataFrame(rows).to_csv(folder/'coverage.csv',index=False)
    return data


def validation(fold, cal):
    panel = fold.panels[-1].panel
    cut = panel.quote_end
    if not cut.startswith(str(fold.year)):
        raise ValueError(cut)
    bars = quotes(fold.year-1,fold.year,cut)
    keys = panel.raw.keys[KEY].reset_index(drop=True)
    days = cal[cal <= cut]
    lab = atr_labels(keys,bars,days,cutoff=cut)
    if not lab[KEY].equals(keys) or lab.exit_date.dropna().gt(cut).any():
        raise ValueError('validation exit alignment')
    lab['r_10'] = r10(keys,bars,days,cut,fold.targets[-1][1][:,-1])
    return lab


def checkpoint(folder, arm, seed, epoch):
    return folder/f'{arm}_s{seed}_e{epoch:02}.pt'


def restore(p, digest):
    if file_sha(p) != read_json(p.with_suffix('.json'))['sha']:
        raise ValueError(p)
    saved = torch.load(p,map_location='cpu',weights_only=False)
    if saved['binding'] != digest or checkpoint(p.parent,saved['arm'],saved['seed'],saved['epoch']) != p:
        raise ValueError('checkpoint identity')
    return saved


def fit(folder, fold, seed, arm, data, *, step=f.train_epoch, context=f.ref.trial.Context):
    digest = file_sha(folder/'binding.json')
    run = f.base.Run('fixed',seed,False)
    model = context('live').cuda()
    model.load_state_dict(run.model.state_dict())
    run.model = model
    run.opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=True)
    rng = np.random.default_rng(seed+100003)
    for epoch in range(EPOCHS+1):
        start = time.monotonic()
        p = checkpoint(folder,arm,seed,epoch)
        side = p.with_suffix('.json')
        if side.exists():
            saved = restore(p,digest)
            model.load_state_dict(saved['state_dict'])
            run.opt.load_state_dict(saved['optimizer'])
            run.rng.bit_generator.state = saved['rng']
            rng.bit_generator.state = saved['pair_rng']
            continue
        counts = list(step(run,fold,data,rng)) if epoch else []
        if epoch and not counts[3]:
            raise ValueError('empty pair supervision')
        if arm == 'D':
            c = restore(checkpoint(folder,'C',seed,epoch),digest)
            if (c['rng'] != run.rng.bit_generator.state or c['pair_rng'] != rng.bit_generator.state
                    or c['counts'][::3] != counts[::3]):
                raise ValueError('different draws')
        if any(not torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError('nonfinite parameters')
        pending = p.with_suffix('.tmp')
        torch.save(dict(binding=digest,seed=seed,arm=arm,epoch=epoch,counts=counts,
                        state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                        optimizer=run.opt.state_dict(),rng=run.rng.bit_generator.state,
                        pair_rng=rng.bit_generator.state),pending)
        os.replace(pending,p)
        write_json(side,dict(sha=file_sha(p),counts=counts))
        print(f'{fold.year} {arm} seed={seed} epoch={epoch} {counts} {time.monotonic()-start:.1f}s',flush=True)
    return model


def evaluate(model, fold, lab, arm, seed, mode='live'):
    pool = lab.groupby('date')[['net','gross','r_10']].mean()
    daily = coverage.prior.measure(model,fold,lab.set_index(KEY),pool)
    return daily.assign(arm=arm,year=fold.year,seed=seed,mode=mode)


def open_fold(folder, meta):
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/'binding.json'
    if path.exists():
        if read_json(path) != meta:
            raise ValueError('experiment binding changed')
    else:
        write_json(path,meta)
    if (folder/'complete.json').is_file():
        coverage.verify(folder)
        return False
    return True


def seal(folder, meta, daily, lab):
    lab.to_parquet(folder/'labels.parquet',index=False)
    pd.concat(daily,ignore_index=True).to_parquet(folder/'daily.parquet',index=False)
    for arm in meta['arms']:
        for seed in SEEDS:
            for epoch in range(EPOCHS+1):
                p = checkpoint(folder,arm,seed,epoch)
                if file_sha(p) != read_json(p.with_suffix('.json'))['sha']:
                    raise ValueError(p)
    if any(file_sha(Path(k)) != v for k,v in meta['hashes'].items()):
        raise ValueError('changed inputs')
    write_json(folder/'complete.json',dict(complete=True,outputs={p.name:file_sha(p) for p in folder.iterdir()
               if p.is_file() and p.suffix in {'.pt','.json','.csv','.parquet'}}))
    print(folder,'complete',flush=True)


def run_year(year):
    print('preflight',year,flush=True)
    folder = OUT/str(year)
    meta = binding(year,[],ARMS)
    if not open_fold(folder,meta):
        return
    print('building panels',year,flush=True)
    fold = f.base.Fold(year,folder)
    cal = pd.Index(trading_calendar())
    print('building labels',year,flush=True)
    data = training_labels(fold,folder,cal)
    lab = validation(fold,cal)
    daily = []
    for seed in SEEDS:
        for arm in ARMS:
            model = fit(folder,fold,seed,arm,data[arm])
            daily.append(evaluate(model,fold,lab,arm,seed))
    seal(folder,meta,daily,lab)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--years',type=int,nargs='+',choices=YEARS,default=YEARS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(f.ref.LOCK):
        for year in args.years:
            run_year(year)
            gc.collect()
            torch.cuda.empty_cache()


if __name__=='__main__':
    main()
