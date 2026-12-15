"""Full mature R10 pool, uniform vs Top50, using the sealed ranking recipe."""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from config.research import PATH_UNIT
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.experiments import train_rank_focus as f
from scripts.eval import audit_rank_focus as prior

OUT = f.OUT.parent/'r10_coverage_v1'
ARMS = (0, 50)


def verify(root, field='outputs'):
    m = read_json(root/'complete.json')
    if not m['complete']:
        raise ValueError(root)
    for name, digest in m[field].items():
        if file_sha(root/name) != digest:
            raise ValueError(name)
    return m


def snapshot():
    if f.snapshot() != read_json(f.OUT/'binding.json'):
        raise ValueError('common pool binding')
    verify(f.OUT, 'files')
    for path, digest in verify(prior.OUT)['inputs'].items():
        if file_sha(Path(path)) != digest:
            raise ValueError(path)
    sources = [Path(__file__),f.ref.OUT/'complete.json',f.OUT/'complete.json',prior.OUT/'complete.json',
               f.ref.TARGET_ROOT/'complete.json',f.ref.SCREEN/'complete.json']
    return dict(sources={str(p):file_sha(p) for p in sources}, years=list(f.base.YEARS),
                seeds=list(f.base.SEEDS), levels=list(ARMS), epochs=8, pair_target='r_10',
                eligibility='all finite R10 within original fold cutoff', share=f.SHARE)


def full_ids(y, parts, common):
    result = []
    for s, previous in zip(parts, common, strict=True):
        ids = np.flatnonzero(np.isfinite(y[s])) + s.start
        if not np.isin(previous,ids).all():
            raise ValueError('invalid common subset')
        result.append(ids)
    return result


def prepare(fold, year, folder):
    panels, coverage = [], []
    for i, (y, common) in enumerate(f.prepare(fold, year)):
        panel = fold.panels[i]
        raw = panel.panel.raw
        path = fold.targets[i][1][:,-1].cpu().numpy()
        np.testing.assert_array_equal((y/PATH_UNIT).astype(np.float32), path)
        parts = raw.parts[:panel.days]
        days = full_ids(y,parts,common)
        for s, ids, prev in zip(parts,days,common,strict=True):
            row = dict(date=raw.keys.date.iat[s.start], common=len(prev), full=len(ids))
            for k in (5,50):
                if len(ids)>=k:
                    row[f'common_share_{k}'] = f.membership(y[ids],k)[np.isin(ids,prev)].sum()/k
            coverage.append(row)
        panels.append((y,days))
    frame = pd.DataFrame(coverage)
    if not frame.date.is_unique or not frame.date.is_monotonic_increasing:
        raise ValueError('training dates')
    frame.to_csv(folder/'coverage.csv',index=False)
    print(year, 'common/full',frame[['common','full']].sum().tolist(),flush=True)
    return panels


def load(p, meta, year, seed, k, epoch):
    info = read_json(p.with_suffix('.json'))
    if file_sha(p) != info['sha']:
        raise ValueError(p)
    state = torch.load(p, map_location='cpu', weights_only=False)
    if (state['year'],state['seed'],state['k'],state['epoch'],state['sources']) != (year,seed,k,epoch,meta['sources']):
        raise ValueError(p)
    return state, info['counts']


def fit(year, meta):
    folder = OUT/str(year)
    folder.mkdir(exist_ok=True)
    fold = f.base.Fold(year,folder)
    for name in ('norms.json','validation_universe.parquet','label_audit.json'):
        if file_sha(folder/name) != file_sha(f.OUT/str(year)/name):
            raise ValueError(name)
    panels = prepare(fold,year,folder)
    for seed in f.base.SEEDS:
        initial,_ = f.baseline(year,seed,0)
        for k in ARMS:
            labels = [(y,days,f.attention(y,days,k) if k else np.zeros_like(y)) for y,days in panels]
            run = f.base.Run('fixed',seed,False)
            run.model = f.ref.trial.Context('live').cuda()
            run.model.load_state_dict(initial['state_dict'])
            run.opt = torch.optim.AdamW(run.model.parameters(), lr=.001, weight_decay=.0001, fused=True)
            rng = np.random.default_rng(seed+100003)
            for epoch in range(1,9):
                start = time.monotonic()
                p = folder/f'k{k}_s{seed}_e{epoch:02}.pt'
                side = p.with_suffix('.json')
                if side.exists():
                    saved, counts = load(p,meta,year,seed,k,epoch)
                    run.model.load_state_dict(saved['state_dict'])
                    run.opt.load_state_dict(saved['optimizer'])
                    run.rng.bit_generator.state = saved['rng']
                    rng.bit_generator.state = saved['pair_rng']
                else:
                    counts = f.train_epoch(run,fold,labels,rng)
                reference,_ = f.baseline(year,seed,epoch)
                if reference['rng'] != run.rng.bit_generator.state or not counts[3]:
                    raise ValueError('block order or supervision')
                if k:
                    uniform, c = load(folder/f'k0_s{seed}_e{epoch:02}.pt',meta,year,seed,0,epoch)
                    if uniform['pair_rng']!=rng.bit_generator.state or c[::3]!=counts[::3] or not counts[1]:
                        raise ValueError('full R10 pair mismatch')
                if not side.exists():
                    torch.save(dict(state_dict={n:v.cpu() for n,v in run.model.state_dict().items()},
                               optimizer=run.opt.state_dict(),rng=run.rng.bit_generator.state,
                               pair_rng=rng.bit_generator.state,year=year,k=k,seed=seed,epoch=epoch,
                               sources=meta['sources']),p)
                    write_json(side,dict(sha=file_sha(p),counts=counts))
                print(year,seed,k,epoch,counts,f'{time.monotonic()-start:.1f}s',flush=True)
            del run
            torch.cuda.empty_cache()


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(f.ref.LOCK):
        meta = snapshot()
        OUT.mkdir(exist_ok=True)
        if (OUT/'complete.json').exists():
            raise ValueError('already complete')
        binding = OUT/'binding.json'
        if binding.exists() and read_json(binding)!=meta:
            raise ValueError('changed inputs')
        write_json(binding,meta)
        for year in f.base.YEARS:
            fit(year,meta)
            torch.cuda.empty_cache()
        if meta!=snapshot():
            raise ValueError('source drift')
        files = {str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.is_file()}
        write_json(OUT/'complete.json',dict(complete=True,files=files))


if __name__=='__main__':
    main()
