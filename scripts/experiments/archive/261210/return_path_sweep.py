"""§39：训练期限 × 兑现期限；先过整日门禁并锁定全部模型，再对两个 Train 窗评分。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import psutil
import torch

from config import pipeline as cfg
from scripts.experiments import return_path_horizon as fit
from scripts.experiments.return_path_controls_data import _load_segment, fold_ranges
from scripts.experiments.return_path_controls_loss import BINS, PAIR_COUNT, step
from scripts.experiments.return_path_joint import configure_cuda, optimizer, predict
from scripts.experiments.return_path_joint_archive import load_best, save_best
from scripts.experiments.return_path_joint_data import DeviceWindow, feature_columns
from scripts.experiments.return_path_joint_full import train_axis
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import GRAD_NORM, LR, PATH_UNIT, PATH_WEIGHT, ROOT, WEIGHT_DECAY, sha256
from scripts.experiments.return_path_sweep_data import (
    COMMON_ROWS, DEST, HORIZONS, PROTOCOL, SEEDS, YEARS, common_targets, input_snapshot, normalization, series,
)
from scripts.experiments.return_path_sweep_stats import decision, summarize

N_MODELS = len(HORIZONS) * len(YEARS) * len(SEEDS)
UPDATES = N_MODELS * fit.EPOCHS * fit.STEPS


def sources():
    other = ('scripts/experiments/return_path_sweep.py', 'scripts/experiments/return_path_sweep_data.py',
             'scripts/experiments/return_path_sweep_stats.py', 'config/pipeline.py', 'config/models.py',
             'core/data/panels.py', 'core/models/norm.py', 'docs/research/39_共同样本期限对照.md')
    return {**fit.source_hashes(), **{name: sha256(ROOT / name) for name in other}}


def write_parquet(path, frame):
    with path.open('xb') as stream:
        frame.to_parquet(stream, index=False)


def scores_frame(raw, values, seed):
    return raw.keys.assign(seed=np.int16(seed), score=values[:, 0],
                           **{f'pred_r{h}': values[:, h] * PATH_UNIT for h in range(1, 8)})


def prepare(axis, span, year, cols, device, deadline):
    raw, truth = _load_segment(axis, 'fit', span, cols)
    common, targets, counts = common_targets(raw, truth, device)
    norms, steps = normalization(raw, truth, common)
    if (sum(counts), np.count_nonzero(counts), len(steps)) != (COMMON_ROWS[year], 132, fit.STEPS):
        raise ValueError(f'{year} 共同训练行、成熟日或更新日与审计不符')
    audit = {'rows': len(truth), 'rank_rows': sum(counts), 'rank_days': int(np.count_nonzero(counts)),
             'rank_rows_by_day': counts, 'path_rows_by_horizon': np.isfinite(truth).sum(axis=0).tolist()}
    dat = DeviceWindow(raw, norms, device)
    fit.check(deadline)
    return dat, targets, norms, steps, audit


def pilot(root, fits, axis, ranges, cols, device, deadline, load_seconds, snapshot_seconds):
    _, year, largest = max((dat.raw.parts[i].stop - dat.raw.parts[i].start, y, i)
                           for y, (dat, _, _, _, audit) in fits.items()
                           for i, count in enumerate(audit['rank_rows_by_day']) if count)
    dat, targets, norms, steps, _ = fits[year]
    t = time.perf_counter()
    raw, truth = _load_segment(axis, 'select', ranges[year]['select'], cols)
    select = DeviceWindow(raw, norms, device)
    load_seconds = max(load_seconds, time.perf_counter() - t)
    shuffled = np.random.default_rng(7).permutation(steps)[:20]
    timing = {}
    for h in HORIZONS:
        arm = f'r{h}'
        model = new_model('joint', 7).to(device)
        opt = optimizer(model)
        def update(i):
            return step(model, opt, dat, targets[h], int(i), arch='joint', loss='binned_gain', pair_seed=7, epoch=1)
        for _ in range(3):
            update(largest)
        timing[arm] = {}
        for kind, order in [('largest', [largest] * 20), ('shuffled', shuffled)]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            stats = torch.zeros(6, device=device)
            for i in order:
                stats += update(i)
                fit.check(deadline)
            torch.cuda.synchronize()
            timing[arm][kind] = (time.perf_counter() - start) / len(order)
            if not torch.isfinite(stats).all().item():
                raise ValueError('pilot 损失/梯度非有限')
        model.eval()
        start = time.perf_counter()
        path = root / f'pilot_{arm}.pt'
        digest = save_best(path, model.state_dict(), rank_columns=cols, norms=norms, arm=arm, seed=7,
                           epoch=0, val_ic=0., fit={'pilot_only': True}, architecture='joint')
        restored, _ = load_best(path, rank_columns=cols, expected_sha256=digest, device=device, architecture='joint')
        if fit.state_hash(model) != fit.state_hash(restored):
            raise ValueError('pilot 权重回读不一致')
        values = predict(restored, select, 'joint', deadline)
        daily = series(raw, truth, values[:, 0], values[:, 0])
        for frame in (scores_frame(raw, values, 7), daily.rename_axis('date').reset_index()):
            with tempfile.TemporaryFile(dir=root) as f:
                frame.to_parquet(f, index=False)
                f.seek(0)
                if not pd.read_parquet(f).equals(frame):
                    raise ValueError('pilot 分数/指标回读不一致')
        timing[arm]['score_eval_io'] = time.perf_counter() - start
        del model, opt, restored
        fit.check(deadline)
    slow = max(max(v['largest'], v['shuffled']) for v in timing.values())
    work = (UPDATES * slow + N_MODELS * (92 / 44) * max(v['score_eval_io'] for v in timing.values())
            + 4 * load_seconds + 2 * snapshot_seconds)
    report = {'year': year, 'date': str(dat.raw.dates[largest]),
              'size': int(dat.raw.parts[largest].stop - dat.raw.parts[largest].start), 'seconds': timing,
              'slowest_step': slow, 'projected_remaining': 1.3 * work + 90,
              'remaining': deadline - time.perf_counter(), 'reserve_for_summary_and_io': 90}
    fit.dump(root / 'pilot.json', report)
    print('[pilot]', json.dumps(report), flush=True)
    if report['projected_remaining'] > report['remaining']:
        raise TimeoutError('真实整日门禁超预算；未启动正式训练')
    return report


def verify_lock(root):
    def read(p):
        return json.loads(p.read_text(encoding='utf-8'))
    lock = read(root / 'locked.json')
    expected = {f'r{h}_s{s}' for h in HORIZONS for s in SEEDS}
    if lock != {str(y): sha256(root / f'wf{y}/fit.json') for y in YEARS}:
        raise ValueError('两折锁定清单不一致')
    manifests = {}
    for year in YEARS:
        folder = root / f'wf{year}'
        items = read(folder / 'fit.json')['models']
        if set(items) != expected:
            raise ValueError('没有锁定全部 16 个模型')
        for seed in SEEDS:
            pair = set()
            for h in HORIZONS:
                key = f'r{h}_s{seed}'
                item = items[key]
                spec = item['fit']
                if (item != read(folder / f'{key}.json') or item['file'] != f'{key}.pt'
                        or item['sha256'] != sha256(folder / f'{key}.pt')
                        or (spec['protocol'], spec['year'], spec['seed'], spec['arm'], spec['updates'])
                        != (PROTOCOL, year, seed, f'r{h}', 1104)):
                    raise ValueError(f'{year}/{key} 锁定文件或配方不符')
                pair.add(tuple(spec[k] for k in ('initial_state_sha256', 'schedule_sha256', 'normalization_sha256')))
            if len(pair) != 1:
                raise ValueError('同 seed 训练未配对')
        manifests[year] = items
    return manifests


def score(root, axis, ranges, cols, device, deadline):
    manifests = verify_lock(root)  # No evaluation segment is opened before both folds are sealed.
    panels = {split: {} for split in ('select', 'test')}
    files = {}
    for year in YEARS:
        folder = root / f'wf{year}'
        for split in panels:
            raw, truth = _load_segment(axis, split, ranges[year][split], cols)
            truth_file = folder / f'{split}_truth.parquet'
            write_parquet(truth_file, raw.keys.assign(**{f'r{h}': truth[:, h-1] for h in range(1, 8)}))
            files[truth_file.relative_to(root).as_posix()] = sha256(truth_file)
            dat = None
            panel = {}
            for seed in SEEDS:
                for h in (7, 1, 3, 5):  # Score the baseline once, for score correlation and membership overlap.
                    key = f'r{h}_s{seed}'
                    item = manifests[year][key]
                    model, norms = load_best(folder / item['file'], rank_columns=cols, expected_sha256=item['sha256'],
                                             device=device, architecture='joint')
                    norm_hash = fit.json_hash({k: v.to_dict() for k, v in norms.items()})
                    if dat is None:
                        fold_norm = norm_hash
                        dat = DeviceWindow(raw, norms, device)
                    if norm_hash != item['fit']['normalization_sha256'] or norm_hash != fold_norm:
                        raise ValueError('评分归一化不一致')
                    values = predict(model, dat, 'joint', deadline)
                    if h == 7:
                        reference = values[:, 0].copy()
                    frame = series(raw, truth, values[:, 0], reference)
                    prefix = folder / f'{key}_{split}'
                    for path, table in ((prefix.with_suffix('.parquet'), scores_frame(raw, values, seed)),
                                        (folder / f'{prefix.name}_daily.parquet', frame.rename_axis('date').reset_index())):
                        write_parquet(path, table)
                        files[path.relative_to(root).as_posix()] = sha256(path)
                    panel[seed, h] = frame
                    del model
                    fit.check(deadline)
            panels[split][year] = panel
            del dat, raw, truth
            gc.collect()
    fit.dump(root / 'scores.json', files)
    return {split: summarize(group) for split, group in panels.items()}


def run(root, start):
    deadline = start + fit.MAX_SECONDS
    device, hardware = configure_cuda()
    if (fit.EPOCHS, fit.STEPS, N_MODELS, UPDATES, LR, WEIGHT_DECAY, GRAD_NORM, BINS, PAIR_COUNT, PATH_WEIGHT) != (
            8, 138, 16, 17664, .001, .0001, 1., 20, 8192, .2):
        raise ValueError('训练常量与冻结协议不一致')
    axis = train_axis()
    ranges = {y: fold_ranges(axis, y) for y in YEARS}
    t = time.perf_counter()
    source, inputs = sources(), input_snapshot(ranges)
    snapshot_seconds = time.perf_counter() - t
    cols = feature_columns()
    frozen = {'protocol': PROTOCOL, 'hardware': hardware, 'inputs': inputs, 'source': source, 'columns': cols,
              'years': YEARS, 'seeds': SEEDS, 'horizons': HORIZONS, 'updates': UPDATES,
              'ranges': {str(y): {k: asdict(v) for k, v in d.items()} for y, d in ranges.items()}}
    fit.dump(root / 'protocol.json', frozen)
    fits, loads = {}, []
    for y in YEARS:
        t = time.perf_counter()
        fits[y] = prepare(axis, ranges[y]['fit'], y, cols, device, deadline)
        loads.append(time.perf_counter() - t)
    pilot(root, fits, axis, ranges, cols, device, deadline, max(loads), snapshot_seconds)
    for year in YEARS:
        folder = root / f'wf{year}'
        folder.mkdir()
        dat, targets, norms, steps, audit = fits.pop(year)
        info = {'protocol': PROTOCOL, 'input_sha256': fit.json_hash(inputs), 'protocol_sha256': sha256(root / 'protocol.json'),
                'normalization_sha256': fit.json_hash({k: n.to_dict() for k, n in norms.items()})}
        items = {f'r{h}_s{seed}': fit.train_one(folder, dat, targets[h], steps, norms, cols, year, seed,
                                                 f'r{h}', info, deadline) for seed in SEEDS for h in HORIZONS}
        fit.dump(folder / 'fit.json', {'year': year, 'audit': audit, 'models': items})
        del dat, targets, norms
        gc.collect()
        torch.cuda.empty_cache()
    fit.dump(root / 'locked.json', {str(y): sha256(root / f'wf{y}/fit.json') for y in YEARS})
    if input_snapshot(ranges) != inputs or sources() != source:
        raise ValueError('评分前输入/代码指纹已变化')
    result = score(root, axis, ranges, cols, device, deadline)
    result.update(protocol=PROTOCOL, decision=decision(result['test']))
    if input_snapshot(ranges) != inputs or sources() != source:
        raise ValueError('发布前输入/代码指纹已变化')
    result.update(seconds=time.perf_counter() - start, cuda_peak_gib=torch.cuda.max_memory_reserved() / fit.GIB)
    fit.check(deadline)
    fit.dump(root / 'summary.json', result)
    fit.dump(root / 'complete.json', {name: sha256(root / name) for name in
                                      ('protocol.json', 'pilot.json', 'locked.json', 'scores.json', 'summary.json')})
    print('[complete]', result['decision']['status'], round(result['seconds'], 1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', action='store_true', required=True)
    p.parse_args()
    if cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR or DEST != DEST.resolve():
        raise ValueError('只准现役开发数据和独立默认实验目录')
    if psutil.virtual_memory().available < 8 * fit.GIB or shutil.disk_usage(ROOT).free < 2 * fit.GIB:
        raise MemoryError('开跑需要 8 GiB 可用 RAM 和 2 GiB 空闲磁盘')
    start = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=False)
    try:
        run(DEST, start)
    except Exception as exc:
        fit.dump(DEST / 'stopped.json', {'error': type(exc).__name__, 'message': str(exc), 'seconds': time.perf_counter()-start})
        raise


if __name__ == '__main__':
    main()
