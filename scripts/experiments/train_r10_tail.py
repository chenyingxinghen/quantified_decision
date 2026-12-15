"""Isolated K20H5T experiment with settled labels and original K20H5 draws."""
import argparse
import gc
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from core.eval.fold_archive import exclusive_run, file_sha, read_json
from scripts.experiments import train_r10_settled as train
from scripts.eval import audit_r10_tail_refs as refs

rep, f, head, combo = train.rep, train.f, train.head, train.combo
PLAN = rep.cfg.ROOT / 'docs/当前工作计划/R10极端波动档头部误选单一对照.md'
ARM = 'K20H5T'
OUT = refs.ROOT / 'r10_tail_train_v1'


def enrich(target, valid, y, extreme):
    if target is None:
        return None
    order, reference, low = target
    gains = valid[extreme[valid] & (y[valid] >= .10) & (y[valid] >= np.median(y[valid]))]
    return order, reference, low, extreme[order], gains


def prepare(fold, full, path):
    keys = pd.concat([p.panel.raw.keys.iloc[:len(p.rank)][head.KEY] for p in fold.panels[:-1]], ignore_index=True)
    bars = rep.quotes(2009, fold.year-1, keys.date.max()).sort_values(['code','date'], ignore_index=True)
    _, close, atr = head.adjusted_prices(bars)
    ratio = np.divide(atr, close, out=np.full_like(atr, np.nan), where=close > 0)
    panel = keys.merge(bars[head.KEY].assign(vol=ratio), on=head.KEY, how='left', validate='1:1')
    extreme = panel.groupby('date').vol.rank(pct=True).gt(.99).to_numpy()
    del bars, panel, ratio, close, atr
    result, offset, counts = [], 0, []
    for y, ids, focus, targets in combo.prepare(fold, full):
        tail = extreme[offset:offset+len(y)]
        offset += len(y)
        new = [enrich(t, v, y, tail) for t, v in zip(targets, ids, strict=True)]
        counts.extend(len(t[-1]) for t in new if t is not None)
        result.append((y, ids, focus, new))
    audit = pd.read_csv(path)
    np.testing.assert_array_equal(counts, audit.loc[audit.active.ge(50),'tail_gain_n'].to_numpy())
    print('Verified mature references', len(counts), sum(counts), flush=True)
    return result


def tail_loss(score, rows, targets, block_days, stats):
    values = score.float()
    total = values.sum() * 0
    for target in targets:
        if target is None:
            continue
        order, reference, low, tail, gains = target
        ordered = values[torch.as_tensor(order - rows.start, device=values.device)]
        top = ordered.detach().argsort(descending=True, stable=True)[:5]
        mistakes = torch.as_tensor(low, device=values.device)[top]
        ref = values[torch.as_tensor(reference - rows.start, device=values.device)]
        margin = (ordered[top, None] - ref[None, :]) / f.RECIPE['pair_temperature']
        penalty = F.softplus(margin) * mistakes[:, None]
        stats[0] += mistakes.sum()
        if len(gains):
            change = mistakes & torch.as_tensor(tail, device=values.device)[top]
            stats[1] += change.sum()
            pos = values[torch.as_tensor(gains - rows.start, device=values.device)]
            local = F.softplus((ordered[top, None] - pos[None, :]) / f.RECIPE['pair_temperature'])
            penalty = torch.where(change[:, None], local.mean(1, keepdim=True), penalty)
        total = total + penalty.sum()
    return total / (block_days * 5 * 50)


# Match the sealed K20H5 optimization loop, adding only the reference switch and counters.
def train_epoch(run, fold, data, rng):
    run.model.train()
    stats = torch.zeros(2, dtype=torch.long, device='cuda')
    totals = np.zeros(4, dtype=np.int64)
    for j in run.rng.permutation(len(fold.work)):
        i, ds = fold.work[j]
        panel, bank = fold.panels[i], fold.banks[i]
        energy, path, market = fold.targets[i]
        y, ids, focus, targets = data[i]
        pairs, counts = f.make_pairs(y, ids[ds], focus, rng)
        totals += counts
        rows = panel.rows(ds)
        den = [torch.isfinite(x).sum() for x in (energy[rows], path[rows]-market[bank.day[rows]], market[ds])]
        run.opt.zero_grad(set_to_none=True)
        losses = []
        for d in range(ds.start, ds.stop, 2):
            one = slice(d, min(d+2, ds.stop))
            rr = panel.rows(one)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = run.model.block_outputs(torch.as_tensor(panel.rank[rr], device='cuda'), *bank.inputs(one, rr))
            rank = ((1-combo.SHARE) * f.pair_term(out['score'], rr, pairs)
                    + combo.SHARE * tail_loss(out['score'], rr, targets[one], ds.stop-ds.start, stats))
            loss = (f._term(out['score'], energy[rr], den[0])
                    + .2 * f._term(out['residual'], path[rr]-market[bank.day[rr]], den[1])
                    + .2 * f._term(out['market'], market[one], den[2]) + f.RECIPE['pair_weight'] * rank)
            losses.append(loss.detach())
            loss.backward()
        if not torch.isfinite(torch.cat((torch.stack(losses), run.model.clip()))).all():
            raise ValueError('nonfinite objective/gradient')
        run.opt.step()
    run.stream.synchronize()
    return totals.tolist() + stats.tolist()


def check_draws(folder, control, seed):
    digests = [file_sha(p/'binding.json') for p in (folder, control)]
    for epoch in range(rep.EPOCHS+1):
        new = rep.restore(rep.checkpoint(folder, ARM, seed, epoch), digests[0])
        old = rep.restore(rep.checkpoint(control, combo.ARM, seed, epoch), digests[1])
        if epoch == 0 and not all(torch.equal(v, old['state_dict'][k]) for k, v in new['state_dict'].items()):
            raise ValueError('initial state')
        if new['counts'][:4] != old['counts'] or any(new[k] != old[k] for k in ('rng', 'pair_rng')):
            raise ValueError(f'draw mismatch {seed} {epoch}')



def run_year(year):
    folder, control = OUT/str(year), refs.panel(year)
    rep.coverage.verify(control)
    ref_path = refs.OUT/f'{year}.csv'
    sources = [Path(m.__file__) for m in (train, train.r10, train.late, head, combo, refs)]
    sources.extend([Path(__file__), PLAN, control/'complete.json', ref_path, refs.ROOT/'r10_six_tail_v1/complete.json'])
    meta = rep.binding(year, sources, [ARM])
    if not rep.open_fold(folder, meta):
        return
    print('Preparing',year,flush=True)
    fold = f.base.Fold(year, folder)
    full, _, lab = train.prepare(fold, folder, False)
    for name in ('norms.json', 'validation_universe.parquet', 'label_audit.json'):
        if file_sha(folder/name) != file_sha(control/name):
            raise ValueError(name)
    pd.testing.assert_frame_equal(lab, pd.read_parquet(control/'labels.parquet'), check_exact=True, check_index_type=False)
    data = prepare(fold, full, ref_path)
    daily = []
    for seed in rep.SEEDS:
        model = rep.fit(folder, fold, seed, ARM, data, step=train_epoch)
        check_draws(folder, control, seed)
        result = rep.evaluate(model, fold, lab, ARM, seed)
        result.to_parquet(folder/f'{ARM}_s{seed}_live.parquet', index=False)
        daily.append(result)
        print('Validated', year, seed, flush=True)
        del model
    rep.seal(folder, meta, daily, lab)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--years', type=int, nargs='+', choices=refs.YEARS, default=[2020, 2022])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(f.ref.LOCK):
        for year in args.years:
            run_year(year)
            gc.collect()
            torch.cuda.empty_cache()
