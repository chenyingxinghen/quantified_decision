"""复用四个独立目标的预测，学习交互并按扣费后账户收益选强度。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa
import torch

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS, KEY, PATH_UNIT
from core.data.research import dev_file
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.four_target_returns import evaluate
from core.labels.return_path import BAR_COLUMNS, build_return_paths
from core.models.four_target_fusion import (RECIPE, STRENGTHS, FourTargetFusion, fit_fusion,
                                           fit_scale, fusion_inputs, score_parts)

ROOT = dev_file(cfg.ACTIVE_DATA_DIR/'experiments/four_target_interaction')
OUT = ROOT/'readout_v1'
COST_SPEC = cfg.ACTIVE_DATA_DIR/'experiments/trend_execution_alignment/stage_ab_v1/protocol.json'
FIT_END = '2023-06-30'
NAMES = {0.: 'additive', .5: 'half', 1.: 'full'}


def read_bars(year):
    if year not in (2023, 2024):
        raise ValueError('only the two development years are allowed')
    return pd.read_parquet(dev_file(cfg.CLEAN_DIR/f'daily_{year}.parquet'),
                           columns=list(dict.fromkeys((*BAR_COLUMNS, 'preclose', 'limit_pct'))))


def get_signals(year, seed, device):
    from core.data.four_target_scores import build_signals
    source = cfg.ROOT/'core/data/four_target_scores.py'
    cache = ROOT/'native_v1'/f'{year}_s{seed}'
    manifest = cache/'complete.json'
    path = cache/'signals.parquet'
    if manifest.is_file():
        stamp = read_json(manifest)
        if stamp['score_sha256'] != file_sha(path) or stamp['builder_sha256'] != file_sha(source):
            raise ValueError(f'native score binding changed: {cache}')
        return pd.read_parquet(path), file_sha(manifest)
    frame, meta = build_signals(year, seed, device=device)
    cache.mkdir(parents=True, exist_ok=False)
    frame.to_parquet(path, index=False)
    write_json(manifest, {'builder_sha256': file_sha(source), 'score_sha256': file_sha(path), 'native': meta})
    return frame, file_sha(manifest)


def training_target(keys, bars, cutoff):
    quotes = bars.loc[bars.date.le(cutoff)]
    days = sorted(quotes.date.unique())
    if keys.date.max() > cutoff:
        raise ValueError('fit signal beyond quote cutoff')
    labels = build_return_paths(quotes, days, start=keys.date.min(), end=keys.date.max(),
                                label_end=days[-1], horizon=10, terminal_only=True)
    joined = keys.merge(labels, on=KEY, how='left', validate='one_to_one')
    if not keys.reset_index(drop=True).equals(joined[KEY]):
        raise ValueError('fit key order changed')
    y = joined.r_10 - joined.groupby('date', sort=False).r_10.transform('mean')
    return (y / PATH_UNIT).to_numpy(np.float32)


def choose_strength(metrics):
    means = {k: np.mean([metrics[NAMES[k]][str(s)]['net_return'] for s in DIAGNOSTIC_SEEDS]) for k in STRENGTHS}
    if not np.isfinite(list(means.values())).all():
        raise ValueError('missing validation account')
    return max(STRENGTHS, key=lambda k: (means[k], -k))


def score_window(folder, model, scale, frame, bars, device, contract):
    frame = frame.reset_index(drop=True)
    keys = frame[KEY]
    days = sorted(bars.date.unique())
    if sorted(keys.date.unique()) != days or keys.duplicated().any():
        raise ValueError('daily candidates not aligned to the account calendar')
    main, cross = score_parts(model, fusion_inputs(frame, scale), device)
    native_rank = frame['rank'].to_numpy()
    folder.mkdir()
    keys.assign(rank_only=native_rank, additive=main, interaction_component=cross).to_parquet(
        folder/'full_scores.parquet', index=False)
    variants = {'rank_only': native_rank, **{NAMES[k]: main + k*cross for k in STRENGTHS}}
    results = {}
    for name, score in variants.items():
        metrics, daily, trades = evaluate(bars, days, keys, score, contract)
        metrics['half_returns'] = {str(k): float(np.prod(1 + part.net_return) - 1)
                                   for k, part in daily.groupby(daily.date.str[5:7].astype(int).gt(6).astype(int)+1)}
        daily.to_parquet(folder/f'{name}_daily.parquet', index=False)
        trades.to_parquet(folder/f'{name}_trades.parquet', index=False)
        results[name] = metrics
    return results


def main():
    if (OUT/'summary.json').exists():
        record = read_json(OUT/'summary.json')
        if any(file_sha(OUT/p) != digest for p, digest in record['files'].items()):
            raise ValueError('sealed result changed')
        print(f'Verified: {OUT / "summary.json"}')
        return
    torch.set_num_threads(3)
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    contract = read_json(COST_SPEC)['execution']
    OUT.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), cfg.ROOT/'core/models/four_target_fusion.py', cfg.ROOT/'core/data/four_target_scores.py',
               cfg.ROOT/'core/eval/four_target_returns.py', cfg.ROOT/'core/eval/trend_alignment.py',
               cfg.ROOT/'core/labels/return_path.py', COST_SPEC, *(cfg.CLEAN_DIR/f'daily_{y}.parquet' for y in (2023, 2024))]
    write_json(OUT/'protocol.json', {'seeds': list(DIAGNOSTIC_SEEDS), 'recipe': RECIPE, 'strengths': list(STRENGTHS),
               'fit_end': FIT_END, 'fit_label': 'R10 minus daily pool mean, divided by .05; fit quotes capped at June end',
               'select': '2023 H2, mean of separate seed account net returns; smaller strength on ties',
               'replay': 'all 2024, frozen setting, no refit', 'execution': contract,
               'scope': 'development replay; upstream feature and checkpoint selection reused development years',
               'source_sha256': {p.relative_to(cfg.ROOT).as_posix(): file_sha(p) for p in sources}})
    results, bindings = {}, {}
    for year, window in ((2023, 'tune_2023H2'), (2024, 'replay_2024')):
        if year == 2024 and not (OUT/'choice.json').is_file():
            raise ValueError('freeze tuning choice before replay')
        bars = read_bars(year)
        metrics = {name: {} for name in ['rank_only', *NAMES.values()]}
        for seed in DIAGNOSTIC_SEEDS:
            print(f'{window} seed {seed}: native signals', flush=True)
            frame, binding = get_signals(year, seed, device)
            bindings[f'{year}_s{seed}'] = binding
            folder = OUT/f's{seed}'
            if year == 2023:
                train = frame.loc[frame.date.le(FIT_END)].reset_index(drop=True)
                scale = fit_scale(train)
                y = training_target(train[KEY], bars, FIT_END)
                model, history = fit_fusion(fusion_inputs(train, scale), y, train.date, seed, device)
                folder.mkdir()
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, folder/'readout.pt')
                write_json(folder/'fit.json', {'scale': scale, 'loss': history, 'native_binding': binding,
                           'weight_sha256': file_sha(folder/'readout.pt'), 'fit_rows': int(np.isfinite(y).sum()),
                           'signal_days': int(train.date.nunique()), 'train_quote_end': FIT_END})
                frame = frame.loc[frame.date.gt(FIT_END)]
                subset = bars.loc[bars.date.gt(FIT_END)]
                del train, y
            else:
                fit = read_json(folder/'fit.json')
                if fit['weight_sha256'] != file_sha(folder/'readout.pt'):
                    raise ValueError('readout weights changed')
                model = FourTargetFusion().to(device).eval()
                model.load_state_dict(torch.load(folder/'readout.pt', map_location=device, weights_only=True))
                scale, subset = fit['scale'], bars
            arm_metrics = score_window(folder/window, model, scale, frame, subset, device, contract)
            for name, value in arm_metrics.items():
                metrics[name][str(seed)] = value
            print({k: round(100*v['net_return'], 2) for k, v in arm_metrics.items()}, flush=True)
        results[window] = metrics
        if year == 2023:
            strength = choose_strength(metrics)
            write_json(OUT/'choice.json', {'strength': strength, 'arm': NAMES[strength], 'tune': metrics})
            print(f'Frozen strength: {strength}', flush=True)
    files = {p.relative_to(OUT).as_posix(): file_sha(p) for p in OUT.rglob('*') if p.is_file()}
    write_json(OUT/'summary.json', {'selected': read_json(OUT/'choice.json')['arm'], 'results': results,
                                   'native_bindings': bindings, 'files': files})
    print(OUT/'summary.json', flush=True)


if __name__ == '__main__':
    main()
