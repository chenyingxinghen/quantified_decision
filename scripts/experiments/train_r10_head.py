"""Registered R10 H/V/K/M experiments. Reuse archived controls, dates and draws."""
import gc
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from core.labels.atr_exit import adjusted_prices, KEY
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.experiments import train_r10_replication as rep

cov, f = rep.coverage, rep.f
OUT = cov.OUT.parent / 'r10_head_v1'
ARMS = ('H', 'V', 'K5', 'K20', 'K100', 'M')
CONTROL = cov.OUT.parent / 'r10_coverage_audit_v1'


class Interaction(f.ref.trial.Context):
    """Add the interaction to the stock branch just before the context sum."""
    def __init__(self, mode):
        super().__init__(mode)
        self.context_market.register_forward_hook(self.capture_market)
        self.rank.register_forward_hook(self.capture_rank)
        self.context_stock.register_forward_hook(self.interact)

    def capture_market(self, module, args, output):
        self.adapted = output

    def capture_rank(self, module, args, output):
        self.query = self.context_query(output).unsqueeze(1)

    def interact(self, module, args, output):
        return output + .1 * self.query.tanh() * self.adapted.tanh()[self.day_index]

    def block_outputs(self, *args):
        self.day_index = args[-1]
        try:
            return super().block_outputs(*args)
        finally:
            self.query = self.adapted = self.day_index = None


def head_targets(y, ids, codes, parts):
    # Candidate order includes missing labels so the top five are never backfilled.
    result = []
    for valid, rows in zip(ids, parts, strict=True):
        if len(valid) < 50:
            result.append(None)
            continue
        order = np.argsort(codes[rows], kind='stable') + rows.start
        reference = valid[np.lexsort((codes[valid], -y[valid]))[:50]]
        low = y[rows] < np.median(y[valid])
        result.append((order, reference, low[order - rows.start]))
    return result


def head_loss(score, rows, targets, block_days):
    values = score.float()
    total = values.sum() * 0
    for target in targets:
        if target is None:
            continue
        order, reference, low = target
        ordered = values[torch.as_tensor(order - rows.start, device=values.device)]
        top = ordered.detach().argsort(descending=True, stable=True)[:5]
        mistakes = torch.as_tensor(low, device=values.device)[top]
        ref = values[torch.as_tensor(reference - rows.start, device=values.device)]
        margin = (ordered[top, None] - ref[None, :]) / f.RECIPE['pair_temperature']
        total = total + (F.softplus(margin) * mistakes[:, None]).sum()
    return total / (block_days * 5 * 50)


def volatility_bins(ratio, ids):
    result = np.full(len(ratio), -1, dtype=np.int8)
    for valid in ids:
        good = valid[np.isfinite(ratio[valid])]
        if len(good):
            cuts = np.quantile(ratio[good], np.arange(1, 10) / 10)
            result[good] = np.searchsorted(cuts, ratio[good])
    return result


def volatility_labels(fold, panels):
    keys = pd.concat([p.panel.raw.keys.iloc[:len(p.rank)][KEY] for p in fold.panels[:-1]], ignore_index=True)
    bars = rep.quotes(2009, fold.year - 1, keys.date.max()).sort_values(['code', 'date'], ignore_index=True)
    _, close, atr = adjusted_prices(bars)
    ratio = np.divide(atr, close, out=np.full_like(atr, np.nan), where=close > 0)
    values = keys.merge(bars[KEY].assign(ratio=ratio), on=KEY, how='left', validate='1:1').ratio.to_numpy()
    parts = np.split(values, np.cumsum([len(y) for y, _ in panels])[:-1])
    return [volatility_bins(r, days) for r, (_, days) in zip(parts, panels, strict=True)]


def same_bin_pairs(pairs, bins, parts):
    a, b, signs, weights = pairs
    same = (bins[a] >= 0) & (bins[a] == bins[b])
    # Keep D's weight mass on each date. A date without matches retains D exactly.
    day = np.searchsorted([s.stop for s in parts], a, side='right')
    count = np.bincount(day, minlength=len(parts))
    matches = np.bincount(day[same], minlength=len(parts))
    mixed = .9 * weights + .1 * same * count[day] / np.maximum(matches[day], 1)
    return a, b, signs, np.where(matches[day] > 0, mixed, weights)


def train_extra(run, fold, labels, rng, *, arm, extra):
    run.model.train()
    totals = np.zeros(4, dtype=np.int64)
    for j in run.rng.permutation(len(fold.work)):
        i, ds = fold.work[j]
        panel, bank = fold.panels[i], fold.banks[i]
        energy, path, market = fold.targets[i]
        y, ids, focus = labels[i]
        pairs, counts = f.make_pairs(y, ids[ds], focus, rng)
        totals += counts
        if arm == 'V':
            pairs = same_bin_pairs(pairs, extra[i], panel.panel.raw.parts[ds])
        rs = panel.rows(ds)
        den = [torch.isfinite(x).sum() for x in (energy[rs], path[rs]-market[bank.day[rs]], market[ds])]
        run.opt.zero_grad(set_to_none=True)
        losses = []
        for d in range(ds.start, ds.stop, 2):
            one = slice(d, min(d+2, ds.stop))
            rr = panel.rows(one)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = run.model.block_outputs(torch.as_tensor(panel.rank[rr], device='cuda'), *bank.inputs(one, rr))
            rank = f.pair_term(out['score'], rr, pairs)
            if arm == 'H':
                rank = .9 * rank + .1 * head_loss(out['score'], rr, extra[i][one], ds.stop - ds.start)
            loss = (f._term(out['score'], energy[rr], den[0])
                    + .2 * f._term(out['residual'], path[rr]-market[bank.day[rr]], den[1])
                    + .2 * f._term(out['market'], market[one], den[2]) + f.RECIPE['pair_weight'] * rank)
            losses.append(loss.detach())
            loss.backward()
        if not torch.isfinite(torch.cat((torch.stack(losses), run.model.clip()))).all():
            raise ValueError('nonfinite objective/gradient')
        run.opt.step()
    run.stream.synchronize()
    return totals.tolist()


def prepare_arm(arm, fold, panels):
    level = int(arm[1:]) if arm.startswith('K') else 50
    labels = [(y, ids, f.attention(y, ids, level)) for y, ids in panels]
    step = f.train_epoch
    if arm == 'H':
        extra = []
        for panel, (y, ids) in zip(fold.panels[:-1], panels, strict=True):
            raw = panel.panel.raw
            extra.append(head_targets(y, ids, raw.keys.code.to_numpy(str), raw.parts[:panel.days]))
        step = partial(train_extra, arm=arm, extra=extra)
    elif arm == 'V':
        step = partial(train_extra, arm=arm, extra=volatility_labels(fold, panels))
    return labels, step


def verify_draws(folder, year, arm, seed, control_meta):
    digest = file_sha(folder/'binding.json')
    initial = rep.restore(rep.checkpoint(folder, arm, seed, 0), digest)
    old = f.baseline(year, seed, 0)[0]['state_dict']
    if not all(torch.equal(v, old[k]) for k, v in initial['state_dict'].items()):
        raise ValueError('initial state mismatch')
    for epoch in range(1, 9):
        current = rep.restore(rep.checkpoint(folder, arm, seed, epoch), digest)
        p = cov.OUT/str(year)/f'k50_s{seed}_e{epoch:02}.pt'
        saved, counts = cov.load(p, control_meta, year, seed, 50, epoch)
        if (current['counts'][::3] != counts[::3] or current['rng'] != saved['rng']
                or current['pair_rng'] != saved['pair_rng']):
            raise ValueError(f'different draws: {arm}, {seed}, {epoch}')


def run_year(year, control_meta):
    folder = OUT/str(year)
    sources = [Path(__file__), cov.OUT/'complete.json', CONTROL/'complete.json',
               rep.cfg.ROOT/'core/labels/atr_exit.py', f.ref.SCREEN/'complete.json',
               *(rep.cfg.CLEAN_DIR/f'daily_{y}.parquet' for y in range(2009, year))]
    meta = rep.binding(year, sources, ARMS)
    if not rep.open_fold(folder, meta):
        return
    print('Building panels', year, flush=True)
    fold = f.base.Fold(year, folder)
    panels = cov.prepare(fold, year, folder)
    for name in ('norms.json', 'validation_universe.parquet', 'label_audit.json', 'coverage.csv'):
        if file_sha(folder/name) != file_sha(cov.OUT/str(year)/name):
            raise ValueError(name)
    p = f.ref.SCREEN/f'labels_{year}.parquet'
    if file_sha(p) != read_json(p.parent/'complete.json')['outputs'][p.name]:
        raise ValueError(p)
    lab = pd.read_parquet(p)
    if not lab[KEY].reset_index(drop=True).equals(fold.panels[-1].panel.raw.keys[KEY].reset_index(drop=True)):
        raise ValueError('validation alignment')
    daily = []
    for arm in ARMS:
        print('Preparing', year, arm, flush=True)
        data, step = prepare_arm(arm, fold, panels)
        context = Interaction if arm == 'M' else f.ref.trial.Context
        for seed in rep.SEEDS:
            model = rep.fit(folder, fold, seed, arm, data, step=step, context=context)
            verify_draws(folder, year, arm, seed, control_meta)
            result = rep.evaluate(model, fold, lab, arm, seed)
            daily.append(result)
            if arm == 'M':
                off = Interaction('off').cuda()
                off.load_state_dict(model.state_dict())
                daily.append(rep.evaluate(off, fold, lab, arm, seed, 'off'))
                del off
            result.to_parquet(folder/f'{arm}_s{seed}_live.parquet', index=False)
            print('Validated', year, arm, seed, flush=True)
            del model
        del data, step
    rep.seal(folder, meta, daily, lab)


def preflight():
    control_meta = cov.snapshot()
    if control_meta != read_json(cov.OUT/'binding.json'):
        raise ValueError('control binding changed')
    cov.verify(cov.OUT, 'files')
    cov.verify(CONTROL)
    return control_meta


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(f.ref.LOCK):
        control_meta = preflight()
        for year in f.base.YEARS:
            run_year(year, control_meta)
            gc.collect()
            torch.cuda.empty_cache()
