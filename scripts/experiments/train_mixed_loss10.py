"""10/10/10 fixed route. Change only the same-day Energy ranking term."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.eval.temporal_joint_fit import _term
from core.models.joint_loss import RECIPE, sample_pairs
from scripts.experiments import train_context10 as trial

base = trial.base
OUT = base.OUT.parent / 'mixed_loss10'
ARM = 'mixed10'
LOCK = base.ev.archive.ref.cfg.ACTIVE_DATA_DIR / 'experiments/model_diagnostics/input_value_v1.lock'


def snapshot():
    meta = trial.snapshot()
    manifest = read_json(trial.OUT / 'complete.json')
    if meta != read_json(trial.OUT / 'binding.json') or not manifest['complete']:
        raise ValueError('context replay binding')
    for year in base.YEARS:
        for seed in base.SEEDS:
            for mode in ('live', 'infer_off'):
                name = Path(str(year)) / f'{mode}_s{seed}.parquet'
                if file_sha(trial.OUT / name) != manifest['outputs'][str(name)]:
                    raise ValueError(name)
    meta['sources'][__file__] = file_sha(Path(__file__))
    meta.update(arms=[ARM], inference_modes=['live', 'infer_off'],
                control=file_sha(trial.OUT / 'complete.json'),
                pair={k: RECIPE[k] for k in ('pair_weight', 'pairs_per_day', 'pair_temperature')},
                pair_seed_offset=100003, pair_target='energy')
    return meta


def indices(panel, labels):
    return [np.flatnonzero(np.isfinite(labels[s])) + s.start
            for s in panel.panel.raw.parts[:panel.days]]


def block_pairs(ids, labels, rng):
    # All eligible days have equal draw counts. Normalize once after removing ties,
    # before splitting the gradient over the two-day forward passes.
    a, b, _ = sample_pairs(ids, 0, rng)
    sign = np.sign(labels[a] - labels[b])
    keep = sign != 0
    return a[keep], b[keep], sign[keep]


def pair_term(score, rows, pairs):
    a, b, sign = pairs
    keep = (a >= rows.start) & (a < rows.stop)
    if not keep.any():
        return score.float().sum() * 0
    ab = torch.as_tensor(np.stack((a[keep], b[keep])) - rows.start, device=score.device)
    direction = torch.as_tensor(sign[keep], device=score.device, dtype=torch.float32)
    left, right = score.float()[ab].unbind()
    margin = direction * (left - right) / RECIPE['pair_temperature']
    return F.softplus(-margin).sum() / len(a)


def train_epoch(run, fold, targets, pair_rng):
    run.model.train()
    valid_pairs = 0
    for j in run.rng.permutation(len(fold.work)):
        i, ds = fold.work[j]
        panel, bank = fold.panels[i], fold.banks[i]
        energy, path, market = fold.targets[i]
        labels, ids = targets[i]
        pairs = block_pairs(ids[ds], labels, pair_rng)
        valid_pairs += len(pairs[0])
        rs = panel.rows(ds)
        den = [torch.isfinite(x).sum() for x in
               (energy[rs], path[rs] - market[bank.day[rs]], market[ds])]
        run.opt.zero_grad(set_to_none=True)
        losses = []
        for d in range(ds.start, ds.stop, 2):
            one = slice(d, min(d+2, ds.stop))
            rr = panel.rows(one)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = run.model.block_outputs(torch.as_tensor(panel.rank[rr], device='cuda'),
                                              *bank.inputs(one, rr))
            loss = (_term(out['score'], energy[rr], den[0])
                    + .2 * _term(out['residual'], path[rr] - market[bank.day[rr]], den[1])
                    + .2 * _term(out['market'], market[one], den[2])
                    + RECIPE['pair_weight'] * pair_term(out['score'], rr, pairs))
            losses.append(loss.detach())
            loss.backward()
        if not torch.isfinite(torch.cat((torch.stack(losses), run.model.clip()))).all():
            raise ValueError('nonfinite loss or gradient')
        run.opt.step()
    run.stream.synchronize()
    if not valid_pairs:
        raise ValueError('missing pair supervision')
    return valid_pairs


def fit(folder, fold, seed, sources, targets):
    state = base.ev.archive.load_state('routes', 'fixed', fold.year, seed, 0,
                                       read_json(base.ev.OUT / 'complete.json')['sources'])
    run = base.Run('fixed', seed, False)
    run.arm = ARM
    run.model = trial.Context('live').cuda()
    run.model.load_state_dict(state)
    run.opt = torch.optim.AdamW(run.model.parameters(), lr=.001, weight_decay=.0001, fused=True)
    pair_rng = np.random.default_rng(seed + 100003)
    for epoch in range(9):
        start = time.monotonic()
        count = train_epoch(run, fold, targets, pair_rng) if epoch else 0
        run.save(folder, fold, epoch, sources)
        sidecar = folder / f'{ARM}_s{seed}_e{epoch:02}.json'
        write_json(sidecar, dict(**read_json(sidecar), pair_rng=pair_rng.bit_generator.state,
                                 non_tied_pairs=count))
        print(f'{fold.year} seed={seed} epoch={epoch} pairs={count} seconds={time.monotonic()-start:.1f}', flush=True)
    for mode in ('live', 'infer_off'):
        model = trial.Context('live' if mode == 'live' else 'off').cuda()
        model.load_state_dict(run.model.state_dict())
        frame, _ = base.measure(model, fold)
        frame.to_parquet(folder / f'{mode}_s{seed}.parquet', index=False)
        baseline = pd.read_parquet(trial.OUT / str(fold.year) / f'{mode}_s{seed}.parquet')
        print(fold.year, seed, mode, base.paired(frame, baseline), flush=True)


def screen(year, sources):
    folder = OUT / str(year)
    folder.mkdir()
    fold = base.Fold(year, folder)
    for name in ('norms.json', 'label_audit.json', 'validation_universe.parquet'):
        if file_sha(folder / name) != file_sha(base.ev.archive.ROOT / 'routes' / str(year) / name):
            raise ValueError(name)
    targets = []
    for i, panel in enumerate(fold.panels[:-1]):
        labels = fold.targets[i][0].cpu().numpy()
        targets.append((labels, indices(panel, labels)))
    for seed in base.SEEDS:
        fit(folder, fold, seed, sources, targets)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(LOCK):
        meta = snapshot()
        OUT.mkdir()
        write_json(OUT / 'binding.json', meta)
        for year in base.YEARS:
            print('loading', year, flush=True)
            screen(year, meta['sources'])
        files = list(OUT.glob('*/*.pt'))
        if snapshot() != meta or len(files) != 36 or len(list(OUT.glob('*/*_s*.parquet'))) != 8:
            raise ValueError('archive incomplete or inputs changed')
        for p in files:
            if file_sha(p) != read_json(p.with_suffix('.json'))['sha']:
                raise ValueError(p)
        write_json(OUT / 'complete.json', dict(complete=True, checkpoints=len(files), outputs={
            str(p.relative_to(OUT)): file_sha(p) for p in OUT.rglob('*') if p.is_file()}))
        print('complete', flush=True)


if __name__ == '__main__':
    main()
