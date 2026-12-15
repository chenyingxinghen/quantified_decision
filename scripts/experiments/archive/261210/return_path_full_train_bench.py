"""§33 Train-only staging A/B；不读取开发窗，不运行整套拟合。"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import psutil
import torch

from scripts.experiments.return_path_controls_loss import _sample_pairs, step
from scripts.experiments.return_path_full_train import dump, learning_rate, prediction, sources
from scripts.experiments.return_path_full_train_data import DayTargets, FOLDS, GIB, check, load_fit, load_select
from scripts.experiments.return_path_full_train_perf import BLOCK_DAYS, StagedBank, staged_step
from scripts.experiments.return_path_joint import configure_cuda, optimizer
from scripts.experiments.return_path_joint_data import feature_columns
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import OUT, ROOT, sha256

DEST = OUT.parent / 'nn_diagnostics' / 'full33_perf'
MAX_SECONDS = 600
SEED = 7
UPDATES = 96
ABBA = ('legacy', 'staged', 'staged', 'legacy')


def active_trainers():
    paths = {'return_path_full_train.py', 'scripts.experiments.return_path_full_train'}
    return [p.pid for p in psutil.process_iter(['cmdline'], ad_value=None)
            if any(arg.replace('\\', '/').rsplit('/', 1)[-1].lower() in paths
                   for arg in (p.info['cmdline'] or ()))]


def check_idle():
    if pids := active_trainers():
        raise RuntimeError(f'§33 正在运行（PID {pids}）；不并行占用 GPU，也不启动基准')


def run_steps(bank, arch, model, opt, stager, order, epoch, count, deadline, *, audit=None):
    device = next(model.parameters()).device
    targets = DayTargets(bank, device) if stager is None else stager.targets
    updates = ((int(i), bank, None) for i in order) if stager is None else stager.updates(
        order, pair_seed=SEED, epoch=epoch, deadline=deadline)
    stats = torch.zeros(6, device=device)
    clips = torch.zeros((), device=device)
    for i, inputs, pairs in updates:
        check(deadline)
        for group in opt.param_groups:
            group['lr'] = learning_rate('cosine', count, len(bank.steps))
        model.train()
        if pairs is None:
            loss = step(model, opt, inputs, targets, i, arch=arch, loss='binned_gain', pair_seed=SEED, epoch=epoch)
        else:
            loss = staged_step(model, opt, inputs, targets, i, arch=arch, pairs=pairs)
        stats += loss
        clips += loss[3] > 1
        if audit is not None:
            audit(i, pairs, targets[i], loss)
        count += 1
    return stats, clips


def snapshot(model, opt, loss):
    """保存参数、梯度、AdamW moments 和计数；合并少量张量，避免每个字段各一次 D2H。"""
    names, tensors = ['loss'], [loss]
    for name, p in model.named_parameters():
        names.append(name)
        tensors.append(p.detach())
        if p.grad is not None:
            names.append(f'{name}.grad')
            tensors.append(p.grad)
        for key, value in opt.state.get(p, {}).items():
            names.append(f'{name}.{key}')
            tensors.append(value)
    shapes = [(name, tuple(t.shape), str(t.dtype)) for name, t in zip(names, tensors, strict=True)]
    flat = torch.cat([t.reshape(-1).to(loss.device) for t in tensors]).detach().cpu()
    return shapes, flat


def parity(bank, val, device, arch, stager, orders, largest, deadline):
    path_only = sorted(set(bank.steps) - set(bank.rank_steps))
    if not path_only:
        raise ValueError('等价检查需要至少一个仅路径的交易日')
    # 两个 epoch 标记、跨 staging 块、大截面、仅路径，均用真实整日。
    calendar = (np.r_[orders[0][-BLOCK_DAYS - 1:], largest, path_only[0]], orders[1][:BLOCK_DAYS + 1])
    snapshots = []
    scores = None
    for mode in ABBA[:2]:
        model = new_model(arch, SEED).to(device)
        opt = optimizer(model)
        j = 0
        for epoch, order in enumerate(calendar, 1):
            def audit(i, pairs, target, loss):
                nonlocal j
                shapes, values = snapshot(model, opt, loss)
                if mode == 'legacy':
                    snapshots.append((i, shapes, values))
                else:
                    day = bank.day_targets[i]
                    if target.date_key != day.date_key:
                        raise ValueError(f'{arch} u{j + 1}: 标签交易日变化')
                    expected = _sample_pairs(len(day.rows), day.date_key, SEED, epoch)
                    if not np.array_equal(pairs.cpu().numpy(), expected):
                        raise ValueError(f'{arch} u{j + 1}: 抽对顺序或成熟行变化')
                    old_i, old_shapes, old_values = snapshots[j]
                    if i != old_i or shapes != old_shapes or not torch.equal(values, old_values):
                        raise ValueError(f'{arch} u{j + 1}: 日序、损失、梯度、参数或 AdamW 状态变化')
                j += 1

            run_steps(bank, arch, model, opt, None if mode == 'legacy' else stager, order, epoch,
                      (epoch - 1) * len(bank.steps), deadline, audit=audit)
        values = prediction(model, val, arch, deadline)
        if mode == 'legacy':
            scores = values
        elif not np.array_equal(values, scores):
            raise ValueError(f'{arch}: 交易分或七点预测变化')
    return {'same_step_updates': len(snapshots), 'score_rows': len(scores), 'exact': True}


def measure(bank, device, arch, stager, order, largest, deadline):
    rows = []
    for mode in ABBA:
        active = stager if mode == 'staged' else None
        model = new_model(arch, SEED).to(device)
        opt = optimizer(model)
        run_steps(bank, arch, model, opt, active, [largest] * 3, 1, 0, deadline)
        for name, days in (('shuffled', order), ('largest_day', [largest] * 20)):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            stats, _ = run_steps(bank, arch, model, opt, active, days, 1, 3, deadline)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            check(deadline)
            if not torch.isfinite(stats).all().item():
                raise ValueError(f'{arch}/{mode}/{name} 出现非有限损失或梯度')
            rows.append({'mode': mode, 'block': name, 'updates': len(days), 'seconds': elapsed,
                         'ms_per_update': elapsed * 1000 / len(days)})
        print(f'{arch} {mode}: {rows[-2]["ms_per_update"]:.2f} ms/乱序整日，'
              f'{rows[-1]["ms_per_update"]:.2f} ms/最大整日', flush=True)
    return rows


def project(timings, days, load_seconds, staging_seconds):
    # 与原 §33 门禁一致的四遍工作量上界；四次加载，含一次性 staging，不含选模/回测。
    counts = {'joint': (8 + 2) * 4 * days, 'rank': 2 * 4 * days}
    costs = {'legacy': 4 * load_seconds, 'staged': 4 * (load_seconds + staging_seconds)}
    reproducible = True
    for arch, rows in timings.items():
        shuffled = [row['ms_per_update'] for row in rows if row['block'] == 'shuffled']
        a1, b1, b2, a2 = shuffled
        reproducible &= a1 > b1 and a2 > b2
        for mode, rates in (('legacy', (a1, a2)), ('staged', (b1, b2))):
            costs[mode] += counts[arch] * statistics.median(rates) / 1000
    saved = 1 - costs['staged'] / costs['legacy']
    return {'seconds': costs, 'fraction_saved': saved, 'paired_faster_both_arms': reproducible,
            'worth_enabling': bool(reproducible and saved >= 0.10), 'updates': counts}


def run():
    check_idle()
    if psutil.virtual_memory().available < 12 * GIB:
        raise MemoryError('可用 RAM 不足 12 GiB')
    start = time.perf_counter()
    deadline = start + MAX_SECONDS
    device, hardware = configure_cuda()
    cols = feature_columns()
    bank, norms, info = load_fit('2022-12-30', cols, device, deadline)
    _, _, lo, hi = FOLDS[-1]
    val, _, _ = load_select(lo, hi, cols, norms, device, deadline)
    torch.cuda.synchronize(device)
    stage_start = time.perf_counter()
    stager = StagedBank(bank, device, deadline)
    torch.cuda.synchronize(device)
    stage_seconds = time.perf_counter() - stage_start
    largest = max(bank.rank_steps, key=lambda i: bank.raw.parts[i].stop - bank.raw.parts[i].start)
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(bank.steps) for _ in range(2)]
    timings, checks = {}, {}
    for arch in ('joint', 'rank'):
        checks[arch] = parity(bank, val, device, arch, stager, orders, largest, deadline)
        print(f'{arch}: {checks[arch]["same_step_updates"]} 步精确等价，完整窗双头输出一致', flush=True)
        timings[arch] = measure(bank, device, arch, stager, orders[0][:UPDATES], largest, deadline)
    check(deadline)
    return {'protocol': 'full33_staging_abba', 'hardware': hardware, 'fit': info, 'parity': checks,
            'block_days': BLOCK_DAYS, 'timing': timings, 'seed': SEED,
            'shuffled_dates': [bank.raw.dates[i] for i in orders[0][:UPDATES]],
            'largest_date': bank.raw.dates[largest], 'staging_seconds': stage_seconds,
            'projection': project(timings, info['days'], info['load_seconds'], stage_seconds),
            'source_sha256': {**sources(), **{p.relative_to(ROOT).as_posix(): sha256(p) for p in
                              (Path(__file__), Path(__file__).with_name('return_path_full_train_perf.py'))}},
            'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / GIB,
            'rss_gib': psutil.Process().memory_info().rss / GIB, 'wall_seconds': time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='pilot01.json', help='full33_perf 下不存在的 JSON 文件')
    args = parser.parse_args()
    path = DEST / args.out
    if not re.fullmatch(r'[a-zA-Z0-9_-]+\.json', args.out) or path.exists():
        raise ValueError('--out 必须是在 full33_perf 下不存在的 JSON 文件名')
    report = run()
    DEST.mkdir(parents=True, exist_ok=True)
    dump(path, report)
    print(f'{path}: {report["projection"]}', flush=True)


if __name__ == '__main__':
    main()
