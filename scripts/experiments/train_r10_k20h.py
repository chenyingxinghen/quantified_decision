"""Fixed K20 + 5% head mistake supervision, paired with the sealed K20 run."""
import gc
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from scripts.experiments import train_r10_head as head
from core.eval.fold_archive import exclusive_run, file_sha

rep, f = head.rep, head.f
PLAN = rep.cfg.ROOT / 'docs/当前工作计划/R10_K20与轻量误选约束.md'
OUT = head.OUT.parent / 'r10_k20h_v1'
ARM = 'K20H5'
SHARE = .05


def mix_loss(score, rows, pairs, targets, days):
    return ((1 - SHARE) * f.pair_term(score, rows, pairs)
            + SHARE * head.head_loss(score, rows, targets, days))


def prepare(fold, panels):
    labels, _ = head.prepare_arm('K20', fold, panels)
    result = []
    for panel, (y, ids, focus) in zip(fold.panels[:-1], labels, strict=True):
        raw = panel.panel.raw
        targets = head.head_targets(y, ids, raw.keys.code.to_numpy(str), raw.parts[:panel.days])
        result.append((y, ids, focus, targets))
    return result


def train_epoch(run, fold, data, rng):
    run.model.train()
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
            rank = mix_loss(out['score'], rr, pairs, targets[one], ds.stop - ds.start)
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


def check_draws(folder, control, seed):
    digests = [file_sha(p/'binding.json') for p in (folder, control)]
    for epoch in range(rep.EPOCHS+1):
        new = rep.restore(rep.checkpoint(folder, ARM, seed, epoch), digests[0])
        old = rep.restore(rep.checkpoint(control, 'K20', seed, epoch), digests[1])
        if epoch == 0 and not all(torch.equal(v, old['state_dict'][k]) for k, v in new['state_dict'].items()):
            raise ValueError('initial state')
        if any(new[k] != old[k] for k in ('rng', 'pair_rng', 'counts')):
            raise ValueError(f'draw mismatch {seed} {epoch}')


def run_year(year):
    folder, control = OUT/str(year), head.OUT/str(year)
    head.cov.verify(control)
    sources = [Path(__file__), PLAN, Path(head.__file__), head.CONTROL/'complete.json',
               control/'complete.json', head.cov.OUT/'complete.json', f.ref.TARGET_ROOT/'complete.json']
    meta = rep.binding(year, sources, [ARM])
    meta.update(head_share=SHARE, reference_count=50, boundary=20)
    if not rep.open_fold(folder, meta):
        return
    print('Preparing', year, flush=True)
    fold = f.base.Fold(year, folder)
    panels = head.cov.prepare(fold, year, folder)
    for name in ('norms.json', 'validation_universe.parquet', 'label_audit.json', 'coverage.csv'):
        if file_sha(folder/name) != file_sha(control/name):
            raise ValueError(name)
    lab = pd.read_parquet(control/'labels.parquet')
    if not lab[head.KEY].reset_index(drop=True).equals(fold.panels[-1].panel.raw.keys[head.KEY].reset_index(drop=True)):
        raise ValueError('validation alignment')
    data = prepare(fold, panels)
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
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(f.ref.LOCK):
        print('Checking sealed experiments', flush=True)
        head.preflight()
        for year in f.base.YEARS:
            run_year(year)
            gc.collect()
            torch.cuda.empty_cache()
