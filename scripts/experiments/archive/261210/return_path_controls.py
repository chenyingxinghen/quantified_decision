"""§29：Train 内前推折上的分档/增益、三条随机流与支路对照。"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.experiments.return_path_controls_data import daily_r7, evaluate_scores, load_fold
from scripts.experiments.return_path_controls_loss import gradient_probe, make_day_targets, step
from scripts.experiments.return_path_joint import GIB, configure_cuda, optimizer, predict
from scripts.experiments.return_path_joint_archive import load_best, save_best
from scripts.experiments.return_path_joint_data import DeviceWindow, feature_columns, fit_norms, make_targets
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import (
    GRAD_NORM, LR, MAX_RESERVED_GIB, OUT, PARAMETERS, PATH_UNIT, PATH_WEIGHT, ROOT, WEIGHT_DECAY, sha256,
)

DEST = OUT.parent / 'nn_diagnostics' / 'controls29'
FIXED, MAX_EPOCHS, PATIENCE, MIN_GAIN = 8, 24, 8, 0.002
MAX_SECONDS = 1800


@dataclass(frozen=True)
class Cell:
    name: str
    arch: str
    loss: str
    init: int
    order: int
    pairs: int

    def kwargs(self, epoch):
        return dict(arch=self.arch, loss=self.loss, pair_seed=self.pairs, epoch=epoch)


def cells():
    main = 'binned_gain'
    return [Cell(f'base{s}', 'joint', main, s, s, s) for s in (7, 27)] + [
        Cell('init27', 'joint', main, 27, 7, 7), Cell('order27', 'joint', main, 7, 27, 7),
        Cell('pairs27', 'joint', main, 7, 7, 27),
    ] + [Cell(f'rank{s}', 'rank', main, s, s, s) for s in (7, 27)] + [
        Cell(f'{loss}{s}', 'joint', loss, s, s, s)
        for loss in ('continuous_equal', 'continuous_gain', 'binned_equal') for s in (7, 27)]


def check(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError(f'§29 单折超过 {MAX_SECONDS} 秒，停止，不发布完整报告')
    if torch.cuda.max_memory_reserved() > MAX_RESERVED_GIB * GIB:
        raise MemoryError('§29 超过 3 GiB CUDA 缓存峰值')


def dump(path, obj):
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open('x', encoding='utf-8') as f:
        f.write(text + '\n')


def finite_avg(series):
    value = float(series.mean())
    if not np.isfinite(value):
        raise ValueError('没有可用的日均 R7 IC')
    return value


def validation_ic(model, dat, truth, arch, deadline):
    model.eval()
    values = predict(model, dat, arch, deadline)
    return finite_avg(daily_r7(dat.raw, truth, values[:, 0]))


def pilot(banks, select_truth, tg, steps, rank_days, device, deadline):
    dat, sel = banks['fit'], banks['select']
    largest = max(rank_days, key=lambda i: dat.raw.parts[i].stop - dat.raw.parts[i].start)
    types = {}
    for cell in cells():
        types.setdefault((cell.arch, cell.loss), cell)
    train_s, val_s, forecast_s, eval_s = {}, {}, {}, {}
    for key, cell in types.items():
        model = new_model(cell.arch, 7).to(device)
        opt = optimizer(model)
        for epoch in range(1, 4):
            step(model, opt, dat, tg, largest, **cell.kwargs(epoch))
        torch.cuda.synchronize()
        start = time.perf_counter()
        for epoch in range(1, 21):
            stats = step(model, opt, dat, tg, largest, **cell.kwargs(epoch))
        torch.cuda.synchronize()
        train_s[key] = (time.perf_counter() - start) / 20
        if stats.shape != (6,) or not torch.isfinite(stats).all().item():
            raise ValueError('真实整日吞吐探针损失/梯度异常')
        if cell.arch not in val_s:
            model.eval()
            start = time.perf_counter()
            scores = predict(model, sel, cell.arch, deadline)[:, 0]
            forecast_s[cell.arch] = time.perf_counter() - start
            finite_avg(daily_r7(sel.raw, select_truth, scores))
            val_s[cell.arch] = time.perf_counter() - start
            start = time.perf_counter()
            evaluate_scores(sel.raw, select_truth, scores)
            eval_s[cell.arch] = time.perf_counter() - start
        check(deadline)
    seconds = 0.
    for c in cells():
        seconds += MAX_EPOCHS * (len(steps) * train_s[c.arch, c.loss] + val_s[c.arch])
        seconds += 2 * ((140 + 44) / 44 * val_s[c.arch] + 48 / 44 * (forecast_s[c.arch] + eval_s[c.arch]))
    projected = 1.25 * seconds + 90
    result = {'day': str(dat.raw.dates[largest]), 'n': int(dat.raw.parts[largest].stop - dat.raw.parts[largest].start),
              'train_sec_per_day': {f'{a}/{b}': v for (a, b), v in train_s.items()}, 'selection_sec': val_s,
              'eval_sec_44_days': eval_s, 'projected_remaining_sec': projected,
              'remaining_budget_sec': deadline - time.perf_counter(), 'peak_GiB': torch.cuda.max_memory_reserved() / GIB}
    print('[pilot]', json.dumps(result, ensure_ascii=False), flush=True)
    if projected > result['remaining_budget_sec']:
        raise TimeoutError('整日实测速率外推超过折预算，未启动正式拟合')
    return result


def checkpoint(out, tag, model, dat, norms, cols, cell, fit_info, epoch, val_ic, steps):
    path = out / f'{tag}.pt'
    model.eval()
    with torch.inference_mode():
        x = dat.inputs(0, cell.arch)
        expected = model(*x)
    digest = save_best(path, model.state_dict(), rank_columns=cols, norms=norms, arm=cell.loss, seed=cell.init,
                       epoch=epoch, val_ic=val_ic, fit={**fit_info, 'snapshot': tag, 'cell': asdict(cell)},
                       architecture=cell.arch)
    # Loading for verification may initialize a CPU model. Do not perturb subsequent training RNG.
    with torch.random.fork_rng(devices=[]):
        restored, saved_norms = load_best(path, rank_columns=cols, expected_sha256=digest, device=dat.rank.device,
                                          architecture=cell.arch)
    if {k: n.to_dict() for k, n in saved_norms.items()} != {k: n.to_dict() for k, n in norms.items()}:
        raise AssertionError('归档改变了 fit 归一化统计')
    with torch.inference_mode():
        if not all(torch.equal(a, b) for a, b in zip(expected, restored(*x), strict=True)):
            raise AssertionError('验证首日的双头输出未能从归档精确复现')
    return {'epoch': int(epoch), 'updates': int(epoch * len(steps)), 'select_ic': float(val_ic),
            'checkpoint': path.relative_to(out.parent).as_posix(), 'checkpoint_sha256': digest}


def train_cell(out, cell, banks, select_truth, tg, steps, rank_days, norms, cols, info, deadline):
    out.mkdir(exist_ok=False)
    dat, sel = banks['fit'], banks['select']
    model = new_model(cell.arch, cell.init).to(dat.rank.device)
    opt = optimizer(model)
    rng = np.random.default_rng(cell.order)
    probes = [rank_days[0], rank_days[len(rank_days)//2], rank_days[-1]]

    def audit():
        return {str(dat.raw.dates[i]): gradient_probe(model, dat, tg, i, **cell.kwargs(1)) for i in probes}

    gradients, points, curve = {'initial': audit()}, {}, []
    best_ic, best_ep, best, stale = -np.inf, 0, None, 0
    rank_days = set(rank_days)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = rng.permutation(steps)
        records = []
        for i in order:
            check(deadline)
            records.append(step(model, opt, dat, tg, int(i), **cell.kwargs(epoch)))
        a = torch.stack(records).cpu().numpy()
        if a.shape != (len(steps), 6) or not np.isfinite(a).all():
            raise ValueError(f'{cell.name} 训练统计非有限')
        has_rank = np.asarray([i in rank_days for i in order])
        vic = validation_ic(model, sel, select_truth, cell.arch, deadline)
        curve.append({'epoch': epoch, 'select_ic': vic, 'total': float(a[:, 0].mean()),
                      'rank_on_mature_days': float(a[has_rank, 1].mean()), 'path': float(a[:, 2].mean()),
                      'clip_fraction': float((a[:, 3] > GRAD_NORM).mean()),
                      'effective_pairs': float(a[has_rank, 4].mean()), 'weight_ess': float(a[has_rank, 5].mean())})
        if vic > best_ic + MIN_GAIN:
            best_ic, best_ep, stale = vic, epoch, 0
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == FIXED:
            points['fixed'] = checkpoint(out, 'fixed', model, sel, norms, cols, cell, info, epoch, vic, steps)
            gradients['fixed'] = audit()
        if epoch >= FIXED and stale >= PATIENCE:
            break
    if best is None or 'fixed' not in points:
        raise AssertionError('缺档：未完成固定步或内部验证无有效权重')
    if best_ep == FIXED:
        points['best'] = dict(points['fixed'])
    else:
        model.load_state_dict(best)
        points['best'] = checkpoint(out, 'best', model, sel, norms, cols, cell, info, best_ep, best_ic, steps)
    item = {'config': asdict(cell), 'curve': curve, 'gradients': gradients, 'checkpoints': points}
    dump(out / 'fit.json', item)
    print(f'[locked] {cell.name}: fixed={FIXED} / selected={best_ep}/{len(curve)} IC={best_ic:+.4f}', flush=True)
    return item


def save_scores(path, raw, values, seed):
    f = raw.keys.assign(seed=np.int16(seed), score=values[:, 0], **{
        f'pred_r{h}': values[:, h] * PATH_UNIT for h in range(1, 8)})
    with path.open('xb') as stream:
        f.to_parquet(stream, index=False)
    return sha256(path)


def assess(fold_dir, cell, item, banks, splits, norms, cols, deadline):
    seen = {}
    for tag, point in item['checkpoints'].items():
        key = point['checkpoint']
        if key in seen:
            point.update(seen[key])
            continue
        model, restored_norms = load_best(fold_dir / key, rank_columns=cols, expected_sha256=point['checkpoint_sha256'],
                                          device=banks['fit'].rank.device, architecture=cell.arch)
        if any(restored_norms[k].to_dict() != n.to_dict() for k, n in norms.items()):
            raise AssertionError('评估时归一化统计与拟合快照不符')
        daily = []
        for split, (raw, truth) in splits.items():
            check(deadline)
            pred = predict(model, banks[split], cell.arch, deadline)
            if split != 'fit':
                path = fold_dir / cell.name / f'{tag}_{split}.parquet'
                point[f'{split}_sha256'] = save_scores(path, raw, pred, cell.init)
                point[f'{split}_scores'] = path.relative_to(fold_dir).as_posix()
            if split == 'test':
                frame = evaluate_scores(raw, truth, pred[:, 0])
                if frame['ic_r7'].count() != 40:
                    raise ValueError('后续检验窗的成熟 R7 日不足')
                # Lower Top-N coverage is disclosed in the daily series, never filled.
            else:
                frame = daily_r7(raw, truth, pred[:, 0]).rename('ic_r7').to_frame()
                if split == 'select' and not np.isclose(finite_avg(frame['ic_r7']), point['select_ic'], rtol=0, atol=1e-9):
                    raise ValueError('从归档复评未复现选中轮次的内部 IC')
            if not np.array_equal(frame.index, raw.dates):
                raise ValueError('评估日轴不完整')
            daily.append(frame.rename_axis('date').reset_index().assign(split=split))
        path = fold_dir / cell.name / f'{tag}_daily.parquet'
        with path.open('xb') as stream:
            pd.concat(daily, ignore_index=True).to_parquet(stream, index=False)
        point.update(daily_file=path.relative_to(fold_dir).as_posix(), daily_sha256=sha256(path))
        seen[key] = dict(point)
        check(deadline)
    dump(fold_dir / cell.name / 'evaluated.json', item)


def run(year, *, pilot_only):
    start = time.perf_counter()
    deadline = start + MAX_SECONDS
    if year not in (2021, 2022):
        raise ValueError('仅允许登记的 Train 年份')
    fold_dir = DEST / f'wf{year}'
    if not pilot_only and fold_dir.exists():
        raise FileExistsError(f'拒绝覆盖；已有归档不重训：{fold_dir}')
    if shutil.disk_usage(OUT.parent).free < 2 * GIB:
        raise OSError('可用磁盘不足 2 GiB')
    device, hw = configure_cuda()
    cols = feature_columns()
    splits = load_fold(year, cols)
    raw, truth = splits['fit']
    targets = make_targets(raw, truth)
    steps = list(targets.steps)
    rank_days = [i for i in steps if targets.mask[raw.parts[i], -1].any()]
    if (len(steps), len(rank_days)) != (138, 132):
        raise ValueError('fit 市场日或 R7 成熟日计数越界')
    norms = fit_norms(raw, targets)
    tg = make_day_targets(raw, truth, device)
    banks = {s: DeviceWindow(splits[s][0], norms, device) for s in ('fit', 'select')}
    selection = splits['select'][1]
    bench = pilot(banks, selection, tg, steps, rank_days, device, deadline)
    if pilot_only:
        return
    fold_dir.mkdir(parents=True, exist_ok=False)
    sources = ['return_path_controls.py', 'return_path_controls_data.py', 'return_path_controls_loss.py',
               'return_path_joint_archive.py', 'return_path_joint_model.py', 'return_path_joint_full.py',
               'return_path_joint_data.py', 'return_path_joint_protocol.py', 'return_path_labels.py', 'return_path_joint.py']
    src_hash = {name: sha256(Path(__file__).with_name(name)) for name in sources}
    info = {'protocol': 's29_train_forward', 'year': year, 'fixed_epoch': FIXED, 'max_epochs': MAX_EPOCHS,
            'patience': PATIENCE, 'min_gain': MIN_GAIN, 'pair_attempts': 8192, 'bins': 20, 'steps_per_epoch': len(steps),
            'path_weight': PATH_WEIGHT, 'lr': LR, 'weight_decay': WEIGHT_DECAY, 'gradient_clip': GRAD_NORM,
            'parameters': PARAMETERS, 'source_sha256': src_hash, 'splits': {
                split: {'start': str(x.dates[0]), 'end_and_quote_cap': str(x.dates[-1]), 'warm': str(x.axis[0]),
                        'days': len(x.dates), 'rows': len(x.keys)} for split, (x, _) in splits.items()}}
    dump(fold_dir / 'protocol.json', {**info, 'hardware': hw, 'pilot': bench, 'matrix': [asdict(c) for c in cells()]})
    items = {}
    for cell in cells():
        items[cell.name] = train_cell(fold_dir / cell.name, cell, banks, selection, tg, steps, rank_days,
                                      norms, cols, info, deadline)
        check(deadline)
    print(f'[fold {year}] all checkpoints frozen; evaluating subsequent dates', flush=True)
    banks['test'] = DeviceWindow(splits['test'][0], norms, device)
    for cell in cells():
        assess(fold_dir, cell, items[cell.name], banks, splits, norms, cols, deadline)
    manifest = {**info, 'cells': items, 'hardware': hw, 'pilot': bench, 'peak_cuda_reserved_GiB':
                torch.cuda.max_memory_reserved() / GIB, 'seconds': time.perf_counter() - start}
    check(deadline)
    dump(fold_dir / 'manifest.json', manifest)
    print(f'[complete] {fold_dir} | {manifest["seconds"]:.1f}s | {len(items)} fits', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fold', type=int, choices=(2021, 2022), required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pilot', action='store_true')
    mode.add_argument('--train', action='store_true')
    a = p.parse_args()
    run(a.fold, pilot_only=a.pilot)


if __name__ == '__main__':
    main()
