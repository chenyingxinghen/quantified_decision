"""R10 boundary weighting on the archived common-maturity pairs."""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from torch.nn import functional as F
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.eval.temporal_joint_fit import _term
from core.models.joint_loss import RECIPE, sample_pairs
from scripts.experiments import train_atr_rank_objective as ref

base = ref.base
OUT = ref.OUT.parent / 'rank_focus_v2'
LEVELS = (5, 20, 50, 100)
SHARE = .25


def snapshot():
    original = ref.snapshot()
    if original != read_json(ref.OUT/'binding.json'):
        raise ValueError('baseline binding')
    for root, field in [(ref.OUT, 'files'), (ref.TARGET_ROOT, 'outputs')]:
        manifest = read_json(root/'complete.json')
        if not manifest['complete']:
            raise ValueError(root)
        for name, sha in manifest[field].items():
            if file_sha(root/name) != sha:
                raise ValueError(name)
    return dict(sources={str(p):file_sha(p) for p in [Path(__file__),ref.OUT/'complete.json',
                       ref.TARGET_ROOT/'complete.json',ref.SCREEN/'complete.json']},
                levels=list(LEVELS), share=SHARE, pair_target='r_10',
                weights='uniform + daily normalized boundary mass; block denominator',
                epochs=8, seeds=list(base.SEEDS), years=list(base.YEARS))


def membership(values, k):
    if len(values) <= k:
        return np.ones(len(values))
    cut = np.partition(values, -k)[-k]
    above = values > cut
    edge = values == cut
    return above.astype(float) + edge * ((k - above.sum()) / edge.sum())


def attention(y, days, k):
    result = np.zeros(len(y))
    for ids in days:
        result[ids] = membership(y[ids], k)
    return result


def make_pairs(y, days, focus, rng, share=SHARE):
    a, b, _ = sample_pairs(days, 0, rng)
    sign = np.sign(y[a] - y[b])
    valid = sign != 0
    width = RECIPE['pairs_per_day']
    cross = (np.abs(focus[a] - focus[b]) * valid).reshape(-1, width)
    mass = cross.sum(axis=1, keepdims=True)
    count = valid.reshape(-1, width).sum(axis=1, keepdims=True)
    weight = np.where(mass > 0, 1-share+share*cross*count/np.where(mass>0,mass,1), 1.)
    return (a[valid], b[valid], sign[valid], weight.ravel()[valid]), np.array([
        len(mass), (mass > 0).sum(), (cross > 0).sum(), valid.sum()], dtype=np.int64)


def pair_term(score, rows, pairs):
    a, b, sign, weights = pairs
    keep = (a >= rows.start) & (a < rows.stop)
    if not keep.any():
        return score.float().sum()*0
    ab = torch.as_tensor(np.stack((a[keep], b[keep]))-rows.start, device=score.device)
    direction = torch.as_tensor(sign[keep], device=score.device, dtype=torch.float32)
    w = torch.as_tensor(weights[keep], device=score.device, dtype=torch.float32)
    left, right = score.float()[ab].unbind()
    margin = direction*(left-right)/RECIPE['pair_temperature']
    return (F.softplus(-margin)*w).sum()/len(a)


def train_epoch(run, fold, labels, rng):
    run.model.train()
    totals = np.zeros(4, dtype=np.int64)
    for j in run.rng.permutation(len(fold.work)):
        i, ds = fold.work[j]
        panel, bank = fold.panels[i], fold.banks[i]
        energy, path, market = fold.targets[i]
        y, ids, focus = labels[i]
        pairs, counts = make_pairs(y, ids[ds], focus, rng)
        totals += counts
        rs = panel.rows(ds)
        if len(pairs[0]) and (min(pairs[0].min(), pairs[1].min()) < rs.start or
                              max(pairs[0].max(), pairs[1].max()) >= rs.stop):
            raise ValueError('pairs outside training block')
        den = [torch.isfinite(x).sum() for x in (energy[rs], path[rs]-market[bank.day[rs]], market[ds])]
        run.opt.zero_grad(set_to_none=True)
        losses = []
        for d in range(ds.start, ds.stop, 2):
            one = slice(d, min(d+2, ds.stop))
            rr = panel.rows(one)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = run.model.block_outputs(torch.as_tensor(panel.rank[rr],device='cuda'), *bank.inputs(one, rr))
            loss = (_term(out['score'],energy[rr],den[0])
                    +.2*_term(out['residual'],path[rr]-market[bank.day[rr]],den[1])
                    +.2*_term(out['market'],market[one],den[2])
                    +RECIPE['pair_weight']*pair_term(out['score'],rr,pairs))
            losses.append(loss.detach())
            loss.backward()
        if not torch.isfinite(torch.cat((torch.stack(losses),run.model.clip()))).all():
            raise ValueError('nonfinite objective/gradient')
        run.opt.step()
    run.stream.synchronize()
    return totals.tolist()


def baseline(year, seed, epoch):
    p = ref.OUT/str(year)/f'r10_s{seed}_e{epoch:02}.pt'
    saved = torch.load(p, map_location='cpu', weights_only=False)
    if (saved['objective'], saved['seed'], saved['epoch']) != ('r10', seed, epoch):
        raise ValueError(p)
    return saved, read_json(p.with_suffix('.json'))['non_tied_pairs']


def prepare(fold, year):
    panels = []
    for panel in fold.panels[:-1]:
        train_year = int(panel.panel.raw.keys.date.iat[0][:4])
        values, days = ref.read_targets(panel, train_year, year)
        panels.append((values[1], days))
    return panels


def fit(year, folder, meta):
    folder.mkdir(exist_ok=True)
    fold = base.Fold(year,folder)
    for name in ('norms.json','label_audit.json','validation_universe.parquet'):
        if file_sha(folder/name) != file_sha(ref.OUT/str(year)/name):
            raise ValueError(name)
    panels = prepare(fold, year)
    for k in LEVELS:
        labels = [(y, days, attention(y, days, k)) for y, days in panels]
        for seed in base.SEEDS:
            run = base.Run('fixed', seed, False)
            run.model = ref.trial.Context('live').cuda()
            initial, _ = baseline(year, seed, 0)
            run.model.load_state_dict(initial['state_dict'])
            run.opt = torch.optim.AdamW(run.model.parameters(), lr=.001, weight_decay=.0001, fused=True)
            rng = np.random.default_rng(seed+100003)
            for epoch in range(1, 9):
                p = folder/f'k{k}_s{seed}_e{epoch:02}.pt'
                side = p.with_suffix('.json')
                control, n = baseline(year, seed, epoch)
                start = time.monotonic()
                if side.exists():
                    info = read_json(side)
                    if file_sha(p) != info['sha']:
                        raise ValueError(p)
                    saved = torch.load(p, map_location='cpu', weights_only=False)
                    if (saved['k'],saved['seed'],saved['epoch'],saved['year']) != (k,seed,epoch,year):
                        raise ValueError(p)
                    run.model.load_state_dict(saved['state_dict'])
                    run.opt.load_state_dict(saved['optimizer'])
                    run.rng.bit_generator.state = saved['rng']
                    rng.bit_generator.state = saved['pair_rng']
                    counts = info['counts']
                else:
                    counts = train_epoch(run, fold, labels, rng)
                if (counts[3] != n or rng.bit_generator.state != control['pair_rng'] or
                        run.rng.bit_generator.state != control['rng']):
                    raise ValueError(f'unpaired epoch {p}')
                if not side.exists():
                    torch.save(dict(state_dict={name:v.cpu() for name,v in run.model.state_dict().items()},
                               optimizer=run.opt.state_dict(), rng=run.rng.bit_generator.state,
                               pair_rng=rng.bit_generator.state, year=year, k=k, epoch=epoch,
                               seed=seed, sources=meta['sources']),p)
                    write_json(side,dict(sha=file_sha(p), counts=counts))
                print(year, k, seed, epoch, counts, f'{time.monotonic()-start:.1f}s', flush=True)
            del run
            torch.cuda.empty_cache()


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(ref.LOCK):
        meta = snapshot()
        if (OUT/'complete.json').exists():
            raise ValueError('already sealed')
        OUT.mkdir(exist_ok=True)
        if (OUT/'binding.json').exists() and read_json(OUT/'binding.json') != meta:
            raise ValueError('changed inputs')
        write_json(OUT/'binding.json', meta)
        for year in base.YEARS:
            fit(year, OUT/str(year), meta)
            torch.cuda.empty_cache()
        if snapshot() != meta:
            raise ValueError('input drift')
        files = {str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.is_file()}
        write_json(OUT/'complete.json',dict(complete=True, files=files))


if __name__ == '__main__':
    main()
