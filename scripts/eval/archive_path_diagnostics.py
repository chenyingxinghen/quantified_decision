"""Reuse sealed weights: same-window top5 pre-cost excess, zero baselines, full-path vs residual."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from core.eval.fold_archive import file_sha, read_json, write_json
from core.models.market_routes import MarketRoute
from scripts.experiments import train_market_interaction as ref
from scripts.experiments.train_market_routes import Fold

BASE = ref.OUT.parent
ROOT = BASE/'market_routes_v1'
OUT = BASE/'market_path_diagnostics_v1'
ARMS = {'routes': ('joint','stock_only','market_only','fixed'), 'capacity': ('small',)}
EPOCHS = (8, 16)
SEEDS = (7, 27)
YEARS = ref.YEARS
K = 5
METRICS = ['top5_excess','top20_excess','market_mse','market_zero_mse','market_mean_mse',
           'residual_mse','full_path_mse']


def verify_sources():
    routes = read_json(ROOT/'binding.json')
    flags = [read_json(ROOT/'complete.json'), read_json(ref.OUT/'complete.json')]
    if not all(f.get('complete') and f.get('sources_inputs_unchanged') for f in flags):
        raise ValueError('sealed experiment missing')
    if (read_json(ROOT/'routes'/'verified.json')['count'] != 408 or
            read_json(ROOT/'capacity'/'verified.json')['count'] != 102):
        raise ValueError('archive verification')
    inputs = dict(routes['inputs'])
    for name, digest in {**routes['sources'], **inputs}.items():
        if file_sha(ref.cfg.ROOT/name) != digest:
            raise ValueError(name)
    return routes['sources'], inputs


def load_state(part, arm, year, seed, epoch, sources):
    path = ROOT/part/str(year)/f'{arm}_s{seed}_e{epoch:02}.pt'
    manifest = read_json(path.with_suffix('.json'))
    if file_sha(path) != manifest['sha'] or manifest.get('epoch', epoch) != epoch:
        raise ValueError(path)
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if (saved['arm'], saved['seed'], saved['epoch'], saved['sources']) != (arm, seed, epoch, sources):
        raise ValueError(f'binding: {path}')
    return saved['state_dict']


@torch.no_grad()
def evaluate_fold(year):
    sources, inputs = verify_sources()
    with tempfile.TemporaryDirectory() as tmp:
        fold = Fold(year, Path(tmp))
        for name in ['norms.json', 'label_audit.json', 'validation_universe.parquet']:
            if file_sha(Path(tmp)/name) != file_sha(ROOT/'routes'/str(year)/name):
                raise ValueError(f'{year}/{name} differs from sealed fold')
    panel, bank = fold.panels[-1], fold.banks[-1]
    _, path, market = fold.targets[-1]
    truth_market = market[:panel.days].double()
    mean_market = truth_market.nanmean(0)
    device = torch.device('cuda')
    rows = []
    for part, arms in ARMS.items():
        for arm in arms:
            for seed in SEEDS:
                for epoch in EPOCHS:
                    model = MarketRoute(arm)
                    model.load_state_dict(load_state(part, arm, year, seed, epoch, sources))
                    model = model.to(device).eval()
                    excess = np.full(panel.days, np.nan); excess20 = np.full(panel.days, np.nan)
                    num = np.zeros(3); zero_num = 0.; mean_num = 0.; den = np.zeros(3)
                    universe = np.zeros(panel.days, dtype=int)
                    for d in range(panel.days):
                        ds = slice(d, d+1); rs = panel.rows(ds)
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            out = model.block_outputs(torch.as_tensor(panel.rank[rs], device=device),
                                                      *bank.inputs(ds, rs))
                        score = out['score'].float().cpu().numpy()
                        r10 = path[rs, -1].cpu().numpy()
                        finite = np.isfinite(r10); universe[d] = int(finite.sum())
                        if finite.sum() > K:
                            order = np.argsort(-np.where(finite, score, -np.inf))
                            excess[d] = r10[order[:K]].mean() - r10[finite].mean()
                            excess20[d] = r10[order[:20]].mean() - r10[finite].mean()
                        truth = truth_market[d]
                        valid = torch.isfinite(truth)
                        pred = out['market'].float().double()
                        num[0] += float((pred-truth).masked_fill(~valid, 0).square().sum())
                        residual_truth = path[rs]-truth
                        rvalid = torch.isfinite(residual_truth)
                        num[1] += float(out['residual'].float().double().sub(residual_truth)
                                        .masked_fill(~rvalid, 0).square().sum())
                        full_truth = path[rs]; fvalid = torch.isfinite(full_truth)
                        num[2] += float(out['path'].float().double().sub(full_truth)
                                        .masked_fill(~fvalid, 0).square().sum())
                        den += np.array([float(valid.sum()), float(rvalid.sum()), float(fvalid.sum())])
                        zero_num += float(truth[valid].square().sum())
                        mean_num += float((truth-mean_market)[valid].square().sum())
                    rows.append(dict(year=year, part=part, arm=arm, seed=seed, epoch=epoch,
                                     top5_excess=float(np.nanmean(excess)),
                                     top20_excess=float(np.nanmean(excess20)),
                                     market_mse=num[0]/den[0], market_zero_mse=zero_num/den[0],
                                     market_mean_mse=mean_num/den[0],
                                     residual_mse=num[1]/den[1], full_path_mse=num[2]/den[2],
                                     days=panel.days, universe=float(universe.mean())))
                    if not np.isfinite([rows[-1][m] for m in METRICS]).all():
                        raise ValueError('nonfinite diagnostic')
                    del model
                    torch.cuda.empty_cache()
    return pd.DataFrame(rows), sources, inputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, choices=YEARS)
    args = parser.parse_args()
    torch.set_float32_matmul_precision('high')
    if args.year:
        frame, sources, inputs = evaluate_fold(args.year)
        OUT.mkdir(exist_ok=True)
        pending = OUT/f'{args.year}.partial'; frame.to_csv(pending, index=False)
        pending.replace(OUT/f'{args.year}.csv')
        write_json(OUT/f'{args.year}.json', dict(source=file_sha(Path(__file__)), sources=sources,
                                                  inputs=inputs, rows=len(frame)))
        print(frame.to_string())
    else:
        bindings = [read_json(OUT/f'{y}.json') for y in YEARS]
        if any(b['source'] != file_sha(Path(__file__)) for b in bindings):
            raise ValueError('evaluation entry changed')
        frame = pd.concat([pd.read_csv(OUT/f'{y}.csv') for y in YEARS], ignore_index=True)
        index = ['part', 'arm', 'epoch']
        agg = frame.groupby(index)[METRICS].agg(['mean', 'std'])
        joint = frame[frame.arm.eq('joint')].groupby('epoch').top5_excess.mean()
        frame['top5_excess_vs_joint'] = frame.top5_excess - frame.epoch.map(joint)
        frame.loc[frame.arm.eq('joint'), 'top5_excess_vs_joint'] = np.nan
        frame.to_csv(OUT/'fold_seed_metrics.csv', index=False)
        agg.to_csv(OUT/'aggregate.csv')
        write_json(OUT/'summary.json', dict(source=file_sha(Path(__file__)), rows=len(frame),
                                            comparison='equal folds and seeds; top5 pre-cost excess vs equal-weight all; zero vs mean market baseline',
                                            promotion=False))
        print(agg[['top5_excess','market_mse','market_zero_mse','market_mean_mse','residual_mse','full_path_mse']].to_string())
        print(frame.groupby(index).top5_excess_vs_joint.agg(['mean','std']).to_string())


if __name__ == '__main__':
    main()
