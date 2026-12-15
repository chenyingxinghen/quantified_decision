"""Fast R10 research screen: one seed, four epochs, larger micro-batches.

This is deliberately non-confirmatory. Full confirmation remains on the original
2-day micro-batch, 8-epoch, two-seed protocol.
"""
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
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.experiments import train_r10_replication as exp
from scripts.experiments import train_r10_coverage as coverage

OUT = exp.OUT.parent / 'r10_replication_fast_v2'
SEEDS = (7,)
ARMS = ('C', 'D')
DEFAULT_YEARS = (2016, 2020, 2022)
EPOCHS = 4


def train_epoch(run, fold, labels, rng, micro_days):
    run.model.train()
    totals = np.zeros(4, dtype=np.int64)
    for j in run.rng.permutation(len(fold.work)):
        i, ds = fold.work[j]
        panel, bank = fold.panels[i], fold.banks[i]
        energy, path, market = fold.targets[i]
        y, ids, focus = labels[i]
        pairs, counts = coverage.f.make_pairs(y, ids[ds], focus, rng)
        totals += counts
        rs = panel.rows(ds)
        den = [torch.isfinite(x).sum() for x in
               (energy[rs], path[rs] - market[bank.day[rs]], market[ds])]
        run.opt.zero_grad(set_to_none=True)
        losses = []
        for d in range(ds.start, ds.stop, micro_days):
            one = slice(d, min(d + micro_days, ds.stop))
            rr = panel.rows(one)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = run.model.block_outputs(
                    torch.as_tensor(panel.rank[rr], device='cuda'),
                    *bank.inputs(one, rr))
            loss = (coverage.f._term(out['score'], energy[rr], den[0])
                    + .2 * coverage.f._term(out['residual'],
                                             path[rr] - market[bank.day[rr]], den[1])
                    + .2 * coverage.f._term(out['market'], market[one], den[2])
                    + coverage.f.RECIPE['pair_weight']
                    * coverage.f.pair_term(out['score'], rr, pairs))
            losses.append(loss.detach())
            loss.backward()
        if not torch.isfinite(torch.cat((torch.stack(losses), run.model.clip()))).all():
            raise ValueError('nonfinite loss or gradient')
        run.opt.step()
    run.stream.synchronize()
    return totals.tolist()


def save_checkpoint(folder, arm, seed, epoch, run, binding, counts):
    path = folder / f'{arm}_s{seed}_e{epoch:02}.pt'
    pending = path.with_suffix('.tmp')
    torch.save(dict(binding=binding, seed=seed, arm=arm, epoch=epoch,
                   counts=counts,
                   state_dict={k: v.cpu() for k, v in run.model.state_dict().items()},
                   optimizer=run.opt.state_dict(),
                   rng=run.rng.bit_generator.state,
                   pair_rng=run.pair_rng.bit_generator.state), pending)
    os.replace(pending, path)
    write_json(path.with_suffix('.json'), dict(sha=file_sha(path), counts=counts))
    return path


def load_checkpoint(path, binding):
    side = read_json(path.with_suffix('.json'))
    if side['sha'] != file_sha(path):
        raise ValueError(path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved['binding'] != binding:
        raise ValueError('binding')
    return saved


def fit(folder, fold, seed, arm, data, binding, micro_days):
    base_run = coverage.f.base.Run('fixed', seed, False)
    model = coverage.f.ref.trial.Context('live').cuda()
    model.load_state_dict(base_run.model.state_dict())
    run = base_run
    run.model = model
    run.opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=True)
    run.pair_rng = np.random.default_rng(seed + 100003)
    for epoch in range(EPOCHS + 1):
        path = folder / f'{arm}_s{seed}_e{epoch:02}.pt'
        if path.exists():
            saved = load_checkpoint(path, binding)
            model.load_state_dict(saved['state_dict'])
            run.opt.load_state_dict(saved['optimizer'])
            run.rng.bit_generator.state = saved['rng']
            run.pair_rng.bit_generator.state = saved['pair_rng']
            continue
        start = time.monotonic()
        counts = [] if epoch == 0 else train_epoch(run, fold, data, run.pair_rng, micro_days)
        if epoch and not counts[3]:
            raise ValueError('empty supervision')
        if arm == 'D' and epoch:
            control = load_checkpoint(folder / f'C_s{seed}_e{epoch:02}.pt', binding)
            if (control['rng'] != run.rng.bit_generator.state
                    or control['pair_rng'] != run.pair_rng.bit_generator.state
                    or control['counts'][::3] != counts[::3]):
                raise ValueError('draw mismatch')
        save_checkpoint(folder, arm, seed, epoch, run, binding, counts)
        print(f'{fold.year} {arm} seed={seed} epoch={epoch} {counts} '
              f'{time.monotonic() - start:.1f}s', flush=True)
    return model


def trim_fold(fold, folder, eval_year, recent_years):
    if recent_years is None:
        return
    audits = read_json(folder / 'label_audit.json')
    keep = [i for i, panel in enumerate(fold.panels[:-1])
            if int(panel.panel.raw.keys.date.iat[0][:4]) >= eval_year - recent_years]
    if not keep:
        raise ValueError('no recent training panels')
    fold.panels = [fold.panels[i] for i in keep] + [fold.panels[-1]]
    fold.banks = [fold.banks[i] for i in keep] + [fold.banks[-1]]
    fold.targets = [fold.targets[i] for i in keep] + [fold.targets[-1]]
    fold.work = [(j, ds) for j, _ in enumerate(keep)
                 for ds in fold.panels[j].blocks()]
    write_json(folder / 'label_audit.json',
               [audits[i] for i in keep] + [audits[-1]])
    years = [int(fold.panels[j].panel.raw.keys.date.iat[0][:4])
             for j in range(len(keep))]
    print(f'{eval_year} fast screen uses training years {years}', flush=True)


def training_labels_r10(fold, folder, cal):
    year = fold.year
    first = cal.searchsorted(f'{year}-01-01')
    signal, cut = cal[first - 8], cal[first - 1]
    audit = read_json(folder / 'label_audit.json')[:-1]
    if audit[-1]['path']['quote_cap'] != cut:
        raise ValueError('maturity boundary')
    days = cal[cal <= cut]
    bars = exp.quotes(2009, year - 1, cut)
    keys = [p.panel.raw.keys.iloc[:len(p.rank)][exp.KEY]
            for p in fold.panels[:-1]]
    data = {arm: [] for arm in ARMS}
    rows = []
    for i, (panel, k, meta) in enumerate(zip(fold.panels[:-1], keys, audit, strict=True)):
        cap = meta['path']['quote_cap']
        energy = fold.targets[i][0].cpu().numpy()
        y = exp.r10(k, bars, days, cap, fold.targets[i][1][:, -1])
        full = np.isfinite(y)
        common = full & np.isfinite(energy)
        parts = panel.panel.raw.parts[:panel.days]
        ids = [np.flatnonzero(full[s]) + s.start for s in parts]
        focus = coverage.f.attention(y, ids, 50)
        data['C'].append((y, ids, np.zeros_like(y)))
        data['D'].append((y, ids, focus))
        rows.append(dict(year=2010 + i, cutoff=cut, last=k.date.max(),
                         common=int(common.sum()), full=int(full.sum()), n=len(y)))
    pd.DataFrame(rows).to_csv(folder / 'coverage.csv', index=False)
    return data


def evaluate_r10(model, fold, arm, seed):
    frame, _ = coverage.f.base.measure(model, fold)
    return frame.assign(arm=arm, year=fold.year, seed=seed, mode='live')

def run_year(year, micro_days, recent_years):
    folder = OUT / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    binding = exp.binding(year, [Path(__file__)], ARMS)
    binding.update(mode='fast_screen', seeds=list(SEEDS), epochs=EPOCHS,
                   micro_days=micro_days, recent_years=recent_years)
    binding_path = folder / 'binding.json'
    if binding_path.exists() and read_json(binding_path) != binding:
        raise ValueError('binding changed')
    if not binding_path.exists():
        write_json(binding_path, binding)
    if (folder / 'complete.json').exists():
        return
    print('building panels', year, flush=True)
    fold = exp.f.base.Fold(year, folder)
    trim_fold(fold, folder, year, recent_years)
    cal = pd.Index(exp.trading_calendar())
    print('building labels', year, flush=True)
    data = training_labels_r10(fold, folder, cal)
    labels = None
    daily = []
    for seed in SEEDS:
        for arm in ARMS:
            model = fit(folder, fold, seed, arm, data[arm],
                        file_sha(binding_path), micro_days)
            daily.append(evaluate_r10(model, fold, arm, seed))
    pd.DataFrame({'date': fold.panels[-1].panel.raw.keys.date.unique()}).to_parquet(folder / 'validation_r10.parquet', index=False)
    pd.concat(daily, ignore_index=True).to_parquet(folder / 'daily.parquet', index=False)
    outputs = {p.name: file_sha(p) for p in folder.iterdir()
               if p.is_file() and p.name != 'complete.json'}
    write_json(folder / 'complete.json', dict(complete=True, outputs=outputs))
    print(folder, 'complete', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--years', type=int, nargs='+', default=DEFAULT_YEARS)
    parser.add_argument('--micro-days', type=int, default=4)
    parser.add_argument('--recent-years', type=int, default=None)
    args = parser.parse_args()
    if not 2 <= args.micro_days <= 8:
        raise ValueError('micro-days must be 2..8')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(coverage.f.ref.LOCK):
        for year in args.years:
            run_year(year, args.micro_days, args.recent_years)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
