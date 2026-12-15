"""§33 冻结结构的全历史训练；校准、最终训练、评分依次锁定，不用回测选模。"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import psutil
import torch

from core.eval import tilt
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from scripts.experiments.return_path_controls_loss import step
from scripts.experiments.return_path_full_train_data import (
    DayTargets, FOLDS, GIB, check, load_fit, load_select,
)
from scripts.experiments.return_path_full_train_perf import StagedBank, staged_step
from scripts.experiments.return_path_joint import configure_cuda, optimizer
from scripts.experiments.return_path_joint_archive import load_best, save_best
from scripts.experiments.return_path_joint_data import DeviceWindow, feature_columns, load_window
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import DEV, OUT, PATH_UNIT, ROOT, SEEDS, sha256

DEST = OUT.parent / 'nn_diagnostics' / 'full33'
PASSES = (0.25, 0.5, 1.0, 2.0, 4.0)
RECIPES = ('constant', 'cosine')
# 真实全历史门禁后，用户追加批准：训练120分钟，总墙钟180分钟。
TRAIN_SECONDS = 7200
TOTAL_SECONDS = 10800


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'非原生JSON元数据类型: {type(value).__name__}')


def dump(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=json_scalar)
    with path.open('x', encoding='utf-8') as f:
        f.write(text+'\n')


def marks(days):
    if days < 1:
        raise ValueError('训练日必须为正')
    return {max(1, int(math.ceil(days * p))): p for p in PASSES}


def learning_rate(recipe, update, days):
    if recipe not in RECIPES or days < 1 or not 0 <= update < 4 * days:
        raise ValueError('无效训练配方或更新位置')
    if recipe == 'constant':
        return 0.001
    return 0.0001 + 0.0009 * (1 + math.cos(math.pi * update / max(1, 4 * days - 1))) / 2


def select(rows):
    means = []
    for recipe in RECIPES:
        for passes in PASSES:
            values = [r['weighted_ic'] for r in rows if r['recipe'] == recipe and r['passes'] == passes]
            if len(values) != 4 or not np.isfinite(values).all():
                raise ValueError('两折双seed内部读数不完整')
            means.append({'recipe': recipe, 'passes': passes, 'weighted_ic': float(np.mean(values))})
    best = max(r['weighted_ic'] for r in means)
    chosen = min((r for r in means if best-r['weighted_ic'] <= 0.0001),
                 key=lambda r: (r['passes'], RECIPES.index(r['recipe'])))
    return {**chosen, 'candidates': means, 'criterion': 'equal-fold-seed internal R1 Top5 weighted IC',
            'caveat': 'Observed Train calibration; not independent OOS or unbiased performance estimate.'}


def sources():
    files = [Path(__file__), Path(__file__).with_name('return_path_full_train_data.py'),
             Path(__file__).with_name('return_path_joint_full.py'),
             Path(__file__).with_name('return_path_joint_data.py'),
             Path(__file__).with_name('return_path_controls_loss.py'),
             Path(__file__).with_name('return_path_joint_model.py'),
             Path(__file__).with_name('return_path_joint_archive.py')]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}


def prediction(model, bank, arch, deadline):
    values = np.empty((bank.raw.parts[-1].stop, 8), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for i, sl in enumerate(bank.raw.parts):
            check(deadline)
            score, path = model(*bank.inputs(i, arch))
            values[sl, 0] = score.cpu().numpy()
            values[sl, 1:] = path.cpu().numpy() * PATH_UNIT
    if not np.isfinite(values).all():
        raise ValueError('非有限双头输出')
    return values


def save_scores(path, keys, values, seed):
    frame = keys.copy()
    frame['seed'] = np.int16(seed)
    frame['score'] = values[:, 0]
    for h in range(1, 8):
        frame[f'path_r{h}'] = values[:, h]
    with path.open('xb') as f:
        frame.to_parquet(f, index=False)
    return sha256(path)


def internal_metrics(keys, values, truth):
    score = keys.assign(score=values[:, 0])
    returns = keys.assign(r1=truth[:, 0])
    sizes = score.groupby('date').size()
    alpha = alpha_for_width(5, int(sizes.median()))
    ic = daily_weighted_ic(keys['date'], values[:, 0], truth[:, 0], alpha)
    series = tilt.tilt_series(score, returns, kind='breadth', top_n=5)
    from scripts.experiments.return_path_joint_residual import ic_daily
    return {'weighted_ic': float(np.nanmean(ic['ic'])),
            'r7_ic': float(np.nanmean(ic_daily(keys['date'], values[:, 0], truth[:, -1]))),
            'gross_active': float(np.nanmean(series['active'])),
            'cost': float(np.nanmean(series['cost'])),
            'net_active': float(np.nanmean(series['active']-series['cost']))}


def archive(path, model, bank, norms, cols, arch, seed, updates, recipe, info, deadline, val_ic=0.0):
    fit = {**info, 'updates': updates, 'recipe': recipe, 'source_sha256': sources(),
           'random_streams': {'init': seed, 'order': seed, 'pair': seed},
           'lr': 0.001, 'weight_decay': 0.0001, 'path_weight': 0.2,
           'pair_count': 8192, 'bins': 20}
    # NumPy日期/计数必须转为原生JSON类型，保持weights_only=True安全回读。
    fit = json.loads(json.dumps(fit, default=json_scalar))
    digest = save_best(path, model.state_dict(), rank_columns=cols, norms=norms, arm='bins-20',
                       seed=seed, epoch=math.ceil(updates/len(bank.steps)), val_ic=val_ic,
                       fit=fit, architecture=arch)
    restored, _ = load_best(path, rank_columns=cols, expected_sha256=digest, device=next(model.parameters()).device,
                            architecture=arch)
    model.eval()
    with torch.inference_mode():
        inputs = bank.inputs(bank.steps[0], arch)
        if not all(torch.equal(a, b) for a, b in zip(model(*inputs), restored(*inputs), strict=True)):
            raise ValueError('归档回读双头不一致')
    check(deadline)
    return {'file': path.relative_to(ROOT).as_posix(), 'sha256': digest, 'fit': fit}


def fit_one(bank, norms, cols, arch, seed, recipe, checkpoints, directory, deadline, selection=None,
            stager=None):
    model = new_model(arch, seed).to('cuda')
    opt = optimizer(model)
    targets = DayTargets(bank, 'cuda') if stager is None else stager.targets
    rng = np.random.default_rng(seed)
    records = []
    count, epoch = 0, 0
    visits = np.zeros(len(bank.raw.dates), dtype=np.int64)
    rank_days = set(bank.rank_steps)
    rank_updates = 0
    stock_day_updates = 0
    stats = torch.zeros(6, device='cuda')
    clipped = torch.zeros((), device='cuda')
    while count < max(checkpoints):
        epoch += 1
        order = rng.permutation(bank.steps)
        updates = ((int(i), bank, None) for i in order) if stager is None else stager.updates(
            order, pair_seed=seed, epoch=epoch, deadline=deadline)
        for i, inputs, pairs in updates:
            check(deadline)
            for group in opt.param_groups:
                group['lr'] = learning_rate(recipe, count, len(bank.steps))
            model.train()
            if pairs is None:
                loss = step(model, opt, inputs, targets, int(i), arch=arch, loss='binned_gain',
                            pair_seed=seed, epoch=epoch)
            else:
                loss = staged_step(model, opt, inputs, targets, int(i), arch=arch, pairs=pairs)
            stats += loss
            clipped += loss[3] > 1
            count += 1
            visits[i] += 1
            rank_updates += int(i in rank_days)
            stock_day_updates += bank.raw.parts[i].stop-bank.raw.parts[i].start
            if count in checkpoints:
                if not torch.isfinite(stats).all().item():
                    raise ValueError('训练损失或梯度非有限')
                passes = checkpoints[count]
                name = f'{arch}_{recipe}_s{seed}_u{count}'
                metrics = {}
                if selection is not None:
                    val_bank, keys, truth = selection
                    values = prediction(model, val_bank, arch, deadline)
                    metrics = internal_metrics(keys, values, truth)
                    score_path = directory / f'{name}.parquet'
                    metrics['scores'] = {'file': score_path.relative_to(ROOT).as_posix(),
                                         'sha256': save_scores(score_path, keys, values, seed)}
                schedule = {**bank.fit_info, 'data': directory.name, 'days': len(bank.steps),
                            'signal_start': bank.raw.dates[0], 'signal_end': bank.raw.dates[-1],
                            'rank_updates': rank_updates, 'path_only_updates': count-rank_updates,
                            'stock_day_updates': int(stock_day_updates),
                            'date_visits': {str(date): int(visits[i]) for i, date in enumerate(bank.raw.dates)}}
                item = archive(directory / f'{name}.pt', model, bank, norms, cols, arch, seed, count,
                               recipe, schedule, deadline, metrics.get('r7_ic', 0.0))
                records.append({'recipe': recipe, 'passes': passes, 'seed': seed, 'arch': arch,
                                'updates': count, 'checkpoint': item, 'loss_mean': (stats/count).cpu().tolist(),
                                'clip_fraction': float((clipped/count).cpu()), **metrics})
                print(f'{directory.name} {arch}/{recipe}/s{seed} updates={count} passes={passes} '
                      f'wic={metrics.get("weighted_ic")}', flush=True)
            if count >= max(checkpoints):
                break
    del model, opt, targets
    torch.cuda.empty_cache()
    return records


def pilot(device, cols, deadline):
    bank, norms, info = load_fit('2022-12-30', cols, device, deadline)
    val, keys, truth = load_select('2022-08-17', '2022-10-25', cols, norms, device, deadline)
    i = max(bank.rank_steps, key=lambda i: bank.raw.parts[i].stop-bank.raw.parts[i].start)
    targets = DayTargets(bank, device)
    measured = {}
    for arch in ('joint', 'rank'):
        model = new_model(arch, 7).to(device)
        opt = optimizer(model)
        for _ in range(3):
            step(model, opt, bank, targets, i, arch=arch, loss='binned_gain', pair_seed=7, epoch=1)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            step(model, opt, bank, targets, i, arch=arch, loss='binned_gain', pair_seed=7, epoch=1)
        torch.cuda.synchronize()
        step_s = (time.perf_counter()-start)/20
        start = time.perf_counter()
        values = prediction(model, val, arch, deadline)
        internal_metrics(keys, values, truth)
        score_s = time.perf_counter()-start
        start = time.perf_counter()
        archive(DEST / f'pilot_{arch}.pt', model, bank, norms, cols, arch, 7, 23, 'constant', info, deadline)
        measured[arch] = {'step_seconds': step_s, 'select_seconds': score_s,
                          'archive_seconds': time.perf_counter()-start}
        del model, opt
        torch.cuda.empty_cache()
    n = info['days']
    # 全部校准折按最长全Train上界估算，最终也按最大四遍，不按小池外推。
    training_estimate = 1.25 * (8 * 4*n*measured['joint']['step_seconds'] +
                              2*4*n*sum(v['step_seconds'] for v in measured.values()) +
                              8*5*(measured['joint']['select_seconds']+measured['joint']['archive_seconds']) +
                              4*measured['joint']['archive_seconds'] + 4*info['load_seconds']) + 90
    result = {'fit': info, 'arms': measured, 'training_estimate_seconds': training_estimate,
              'training_budget_seconds': TRAIN_SECONDS, 'source_sha256': sources(),
              'peak_reserved_gib': torch.cuda.max_memory_reserved()/GIB,
              'rss_gib': psutil.Process().memory_info().rss/GIB,
              'status': 'pass' if training_estimate <= TRAIN_SECONDS else 'blocked_budget'}
    dump(DEST/'pilot.json', result)
    del targets, bank, val, keys, truth
    gc.collect()
    torch.cuda.empty_cache()
    check(deadline)
    if result['status'] != 'pass':
        raise TimeoutError(f'真实整日门禁预计训练 {training_estimate:.1f}s > {TRAIN_SECONDS}s，不启动正式拟合')
    return result


def calibrate(device, cols, deadline, *, staged=False):
    rows = []
    for year, end, start, stop in FOLDS:
        folder = DEST / f'cal{year}'
        folder.mkdir(exist_ok=False)
        bank, norms, info = load_fit(end, cols, device, deadline)
        val, keys, truth = load_select(start, stop, cols, norms, device, deadline)
        dump(folder/'data.json', {**info, 'select_start': start, 'select_end': stop,
                                 'normalization': {k: v.to_dict() for k, v in norms.items()}})
        stager = StagedBank(bank, device, deadline) if staged else None
        for recipe in RECIPES:
            for seed in SEEDS:
                items = fit_one(bank, norms, cols, 'joint', seed, recipe, marks(len(bank.steps)), folder,
                                deadline, selection=(val, keys, truth), stager=stager)
                dump(folder/f'{recipe}_s{seed}.json', items)
                rows.extend({'fold': year, **item} for item in items)
        del bank, val, keys, truth
        gc.collect()
        torch.cuda.empty_cache()
    chosen = select(rows)
    dump(DEST/'calibration.json', rows)
    dump(DEST/'selection.json', {**chosen, 'source_sha256': sources(),
                                'calibration_sha256': sha256(DEST/'calibration.json')})
    return chosen


def train(device, cols, chosen, deadline, *, staged=False):
    folder = DEST/'final'
    folder.mkdir(exist_ok=False)
    bank, norms, info = load_fit('2022-12-30', cols, device, deadline)
    dump(folder/'data.json', {**info, 'normalization': {k: v.to_dict() for k, v in norms.items()}})
    stager = StagedBank(bank, device, deadline) if staged else None
    count = int(math.ceil(chosen['passes']*len(bank.steps)))
    items = []
    for arch in ('joint', 'rank'):
        for seed in SEEDS:
            records = fit_one(bank, norms, cols, arch, seed, chosen['recipe'], {count: chosen['passes']},
                              folder, deadline, stager=stager)
            items.extend(records)
            dump(folder/f'{arch}_s{seed}.json', records)
    dump(DEST/'models.json', {'selection_sha256': sha256(DEST/'selection.json'), 'models': items})
    del bank
    gc.collect()
    torch.cuda.empty_cache()
    return items


def score_models(items, cols, device, deadline):
    directory = DEST/'scores'
    directory.mkdir(exist_ok=False)
    sources_list = []
    for w in DEV:
        raw, _, bars = load_window(w, cols)
        for item in items:
            arch, seed = item['arch'], item['seed']
            entry = item['checkpoint']
            model, norms = load_best(ROOT/entry['file'], rank_columns=cols,
                                      expected_sha256=entry['sha256'], device=device, architecture=arch)
            dat = DeviceWindow(raw, norms, device)
            values = prediction(model, dat, arch, deadline)
            path = directory/f'{arch}_s{seed}_{w.name}.parquet'
            sources_list.append({'window': w.name, 'arch': arch, 'seed': seed,
                                 'file': path.relative_to(ROOT).as_posix(),
                                 'sha256': save_scores(path, raw.keys, values, seed)})
            del model, dat
            torch.cuda.empty_cache()
        del raw, bars
        gc.collect()
    dump(DEST/'scores.json', sources_list)


def main():
    global DEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', choices=('attempt02', 'attempt03', 'attempt04'), help='保留首次失败档案，修复后写独立新目录')
    parser.add_argument('--pilot', action='store_true', help='只运行真实全历史吞吐/资源门禁并归档')
    parser.add_argument('--run', action='store_true', help='首次执行完整校准、训练、评分和账户诊断')
    parser.add_argument('--staged', action='store_true',
                        help='显式启用通过 pilot01 CUDA 精确等价/吞吐门禁的逐日输入预搬运路径')
    args = parser.parse_args()
    if args.attempt:
        DEST = DEST / args.attempt
    if args.pilot == args.run:
        parser.error('必须且只能指定 --pilot 或 --run')
    if psutil.virtual_memory().available < 12*GIB or shutil.disk_usage(ROOT).free < 5*GIB:
        raise MemoryError('启动需可用RAM12 GiB、磁盘5 GiB')
    device, hardware = configure_cuda()
    DEST.mkdir(exist_ok=False)
    start = time.perf_counter()
    total_deadline = start+TOTAL_SECONDS
    dump(DEST/'protocol.json', {'hardware': hardware, 'source_sha256': sources(), 'passes': PASSES,
                              'recipes': RECIPES, 'seeds': SEEDS, 'folds': FOLDS,
                              'started_unix': time.time(), 'mode': 'pilot' if args.pilot else 'run',
                              'training_input': 'staged' if args.staged else 'legacy'})
    try:
        cols = feature_columns()
        pilot(device, cols, start+TRAIN_SECONDS)
        if args.pilot:
            return
        chosen = calibrate(device, cols, start+TRAIN_SECONDS, staged=args.staged)
        items = train(device, cols, chosen, start+TRAIN_SECONDS, staged=args.staged)
        score_models(items, cols, device, min(time.perf_counter()+600, total_deadline))
        from scripts.experiments.return_path_full_train_report import run
        report = run(account=True, deadline=total_deadline, dest=DEST)
        dump(DEST/'report.json', report)
        dump(DEST/'complete.json', {'seconds': time.perf_counter()-start,
                                  'report_sha256': sha256(DEST/'report.json')})
    except Exception as exc:
        dump(DEST/'stopped.json', {'type': type(exc).__name__, 'message': str(exc),
                                  'seconds': time.perf_counter()-start})
        raise


if __name__ == '__main__':
    main()
