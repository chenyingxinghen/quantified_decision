"""§30：精确重放 §29 的四路基线，在同一更新点比较真实参数和偏差校正的 EMA。"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.experiments.return_path_controls import DEST as ORIGINAL, cells, dump, finite_avg, save_scores
from scripts.experiments.return_path_controls_data import daily_r7, load_fold
from scripts.experiments.return_path_controls_loss import make_day_targets, step
from scripts.experiments.return_path_controls_report import _fold_file
from scripts.experiments.return_path_ema_state import ParamEMA, assert_raw_replay
from scripts.experiments.return_path_joint import GIB, configure_cuda, optimizer, predict
from scripts.experiments.return_path_joint_archive import load_best, save_best
from scripts.experiments.return_path_joint_data import DeviceWindow, feature_columns, make_targets
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import MAX_RESERVED_GIB, sha256

DEST = ORIGINAL.parent / 'ema30'
PROTOCOL = 's30_same_trajectory_ema'
HALF_LIFE, FIXED, MAX_SECONDS = 138, 8, 300
SELECTED = {2021: {'base7': 5, 'order27': 2}, 2022: {'base7': 2, 'order27': 1}}
BASE_CODES = {'return_path_controls.py', 'return_path_controls_data.py', 'return_path_controls_loss.py',
              'return_path_joint_archive.py', 'return_path_joint_model.py', 'return_path_joint_full.py',
              'return_path_joint_data.py', 'return_path_joint_protocol.py', 'return_path_labels.py', 'return_path_joint.py'}


def gate(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError('EMA 重放超过单折 300 秒，不发布完整清单')
    if torch.cuda.max_memory_reserved() > MAX_RESERVED_GIB * GIB:
        raise MemoryError('EMA 超过 3 GiB 缓存峰值')


def epoch_plan(year, cell, old_cell):
    if year not in SELECTED or cell.name not in SELECTED[year] or old_cell['config'] != asdict(cell):
        raise ValueError('非冻结年份、细胞或随机协议')
    result = {'fixed': FIXED, 'best': SELECTED[year][cell.name]}
    for tag, epoch in result.items():
        pt = old_cell['checkpoints'][tag]
        if (pt['epoch'], pt['updates']) != (epoch, epoch * HALF_LIFE):
            raise ValueError(f'{year}/{cell.name}/{tag} 原始比较点不符')
    return result


def verify_state(model, expected):
    actual = model.state_dict()
    if set(actual) != set(expected):
        raise ValueError('原始权重字段不匹配')
    for name, p in actual.items():
        ref = expected[name]
        if p.dtype != ref.dtype or not torch.equal(p.detach().cpu(), ref):
            raise ValueError(f'原始权重未逐元素复现：{name}')


def sources(year, cols, selected_cells):
    folder = ORIGINAL / f'wf{year}'
    mp = _fold_file(folder, 'manifest.json')
    m = json.loads(mp.read_text(encoding='utf-8'))
    if (m['protocol'] != 's29_train_forward' or m['year'] != year or m['steps_per_epoch'] != HALF_LIFE
            or m['fixed_epoch'] != FIXED or m['pair_attempts'] != 8192 or m['bins'] != 20 or m['path_weight'] != 0.2):
        raise ValueError('§29 训练协议与重放登记不符')
    if set(m['source_sha256']) != BASE_CODES or any(sha256(Path(__file__).with_name(k)) != h
                                                   for k, h in m['source_sha256'].items()):
        raise ValueError('§29 代码指纹已改变，禁止用新版冒充原始轨迹')
    refs, norms = {}, None
    for cell in selected_cells:
        item = m['cells'][cell.name]
        for tag in epoch_plan(year, cell, item):
            src = item['checkpoints'][tag]
            paths = {}
            for key, hash_key in [('checkpoint','checkpoint_sha256'), ('select_scores','select_sha256'),
                                  ('test_scores','test_sha256'), ('daily_file','daily_sha256')]:
                path = _fold_file(folder, src[key])
                if sha256(path) != src[hash_key]:
                    raise ValueError(f'冻结产物 SHA-256 漂移：{path}')
                paths[key] = path
            raw, saved = load_best(paths['checkpoint'], rank_columns=cols, expected_sha256=src['checkpoint_sha256'],
                                   architecture='joint')
            if norms is None:
                norms = saved
            elif {k: n.to_dict() for k, n in saved.items()} != {k: n.to_dict() for k, n in norms.items()}:
                raise ValueError('原始档案间的输入统计不同')
            refs[cell.name,tag] = (raw.state_dict(), paths)
    return m, sha256(mp), refs, norms


def pilot(banks, tg, fit_days, rank_days, cell, deadline):
    dat, sel = banks['fit'], banks['select']
    i = max(rank_days, key=lambda j: dat.raw.parts[j].stop - dat.raw.parts[j].start)
    model = new_model(cell.arch, cell.init).to(dat.rank.device)
    opt, ema = optimizer(model), ParamEMA(model, half_life=HALF_LIFE)
    for j in range(3):
        step(model, opt, dat, tg, i, **cell.kwargs(j + 1))
        ema.update(model)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for j in range(20):
        stats = step(model, opt, dat, tg, i, **cell.kwargs(j + 1))
        ema.update(model)
    torch.cuda.synchronize()
    per_step = (time.perf_counter() - t0) / 20
    if not torch.isfinite(stats).all().item():
        raise FloatingPointError('整日实测损失非有限')
    model.eval()
    t0 = time.perf_counter()
    predict(model, sel, cell.arch, deadline)
    torch.cuda.synchronize()
    infer = (time.perf_counter() - t0) / len(sel.raw.dates)
    # Four comparison points, each scored raw+EMA; an additional selection pass checks a saved EMA's round trip.
    score_days = 4 * (2 * (len(sel.raw.dates) + len(banks['test'].raw.dates)) + len(sel.raw.dates))
    projected = 1.25 * (2 * FIXED * len(fit_days) * per_step + score_days * infer) + 60
    result = {'day': str(dat.raw.dates[i]), 'candidates': int(dat.raw.parts[i].stop - dat.raw.parts[i].start),
              'update_sec': per_step, 'infer_sec_per_day': infer, 'projected_remaining_sec': projected,
              'remaining_budget_sec': deadline - time.perf_counter(), 'peak_cuda_GiB': torch.cuda.max_memory_reserved()/GIB}
    print('[pilot]', json.dumps(result, ensure_ascii=False), flush=True)
    gate(deadline)
    if projected > result['remaining_budget_sec']:
        raise TimeoutError('整日实测外推超预算，未启动正式重放')
    return result


def archive_point(directory, tag, cell, epoch, raw_model, ema, banks, select_truth, ref, norms, cols, info, deadline):
    expected, paths = ref
    verify_state(raw_model, expected)
    raw_model.eval()
    verified = {}
    for split in ('select', 'test'):
        dat = banks[split]
        pred = predict(raw_model, dat, cell.arch, deadline)
        archived = pd.read_parquet(paths[f'{split}_scores'])
        verified[split] = assert_raw_replay(dat.raw.keys, pred, archived, cell.init)
    gate(deadline)
    # No EMA is ever loaded into the actual optimizer's model.
    averaged = copy.deepcopy(raw_model).eval()
    averaged.load_state_dict(ema.state_dict(), strict=True)
    sel = banks['select']
    before = predict(averaged, sel, cell.arch, deadline)
    vic = finite_avg(daily_r7(sel.raw, select_truth, before[:, 0]))
    cp = directory / f'{tag}.pt'
    digest = save_best(cp, averaged.state_dict(), rank_columns=cols, norms=norms, arm=cell.loss, seed=cell.init,
                       epoch=epoch, val_ic=vic, architecture=cell.arch,
                       fit={**info, 'cell': asdict(cell), 'point': tag, 'raw_epoch_frozen': epoch, 'updates': ema.updates})
    point = {'epoch': epoch, 'updates': ema.updates, 'raw_replay': verified, 'raw_state_exact': True,
             'ema_checkpoint': cp.relative_to(directory.parent).as_posix(), 'ema_checkpoint_sha256': digest,
             'ema_select_ic_at_raw_epoch': vic}
    with torch.random.fork_rng(devices=[]):
        restored, saved_norms = load_best(cp, rank_columns=cols, expected_sha256=digest, device=sel.rank.device,
                                          architecture=cell.arch)
    if any(saved_norms[k].to_dict() != n.to_dict() for k, n in norms.items()):
        raise AssertionError('EMA 归档回读改变归一化统计')
    for split in ('select', 'test'):
        dat = banks[split]
        pred = predict(restored, dat, cell.arch, deadline)
        if split == 'select' and not np.array_equal(before, pred):
            raise AssertionError('EMA 档案未精确复现选择窗两个预测头')
        sp = directory / f'{tag}_{split}.parquet'
        point[f'ema_{split}_sha256'] = save_scores(sp, dat.raw, pred, cell.init)
        point[f'ema_{split}_scores'] = sp.relative_to(directory.parent).as_posix()
    dump(directory / f'{tag}.json', point)
    gate(deadline)
    return point


def replay_one(cell, bank, tg, steps, epochs, on_point, deadline):
    if len(steps) != HALF_LIFE:
        raise ValueError('日更新数必须与冻结半衰期相同')
    model = new_model(cell.arch, cell.init).to(bank.rank.device)
    opt, order = optimizer(model), np.random.default_rng(cell.order)
    ema = ParamEMA(model, half_life=HALF_LIFE)
    points = {}
    for epoch in range(1, FIXED+1):
        model.train()
        records = []
        for i in order.permutation(steps):
            gate(deadline)
            records.append(step(model, opt, bank, tg, int(i), **cell.kwargs(epoch)))
            ema.update(model)
        if ema.updates != epoch * HALF_LIFE or not torch.isfinite(torch.stack(records)).all().item():
            raise ValueError('重放步数或训练统计异常')
        for tag, wanted in epochs.items():
            if epoch == wanted:
                points[tag] = on_point(tag, epoch, model, ema)
                print(f'[locked] {cell.name}/{tag}: ep{epoch}, {ema.updates} updates', flush=True)
    if set(points) != {'fixed', 'best'}:
        raise AssertionError('缺少原始指定的比较点')
    return points


def run(year, *, pilot_only=False):
    start = time.perf_counter()
    deadline = start + MAX_SECONDS
    if year not in SELECTED:
        raise ValueError('本轮仅两折 Train 年份')
    fold_dir = DEST / f'wf{year}'
    if fold_dir.resolve() != fold_dir or (not pilot_only and fold_dir.exists()):
        raise FileExistsError(f'归档必须是新的本地实验目录；已有结果请只读复核：{fold_dir}')
    if shutil.disk_usage(ORIGINAL.parent).free < 2 * GIB:
        raise OSError('磁盘剩余不足 2 GiB')
    device, hw = configure_cuda()
    cols = feature_columns()
    chosen = [c for c in cells() if c.name in SELECTED[year]]
    assert len(chosen) == 2
    old, src_hash, refs, norms = sources(year, cols, chosen)
    splits = load_fold(year, cols)
    banks = {}
    for name, (raw, _) in splits.items():
        span = old['splits'][name]
        if (raw.dates[0],raw.dates[-1],raw.axis[0],len(raw.dates),len(raw.keys)) != (
                span['start'],span['end_and_quote_cap'],span['warm'],span['days'],span['rows']):
            raise ValueError(f'{name} 的候选/日轴与原折不符')
        banks[name] = DeviceWindow(raw, norms, device)
    raw, truth = splits['fit']
    targets = make_targets(raw, truth)
    steps = list(targets.steps)
    rank_days = [i for i in steps if targets.mask[raw.parts[i], -1].any()]
    if (len(steps), len(rank_days)) != (HALF_LIFE, 132):
        raise ValueError('fit 的成熟边界漂移')
    tg = make_day_targets(raw, truth, device)
    bench = pilot(banks, tg, steps, rank_days, chosen[0], deadline)
    if pilot_only:
        return
    fold_dir.mkdir(parents=True, exist_ok=False)
    info = {'protocol': PROTOCOL, 'year': year, 'source_manifest_sha256': src_hash, 'splits': old['splits'],
            'source_sha256': {p: sha256(Path(__file__).with_name(p)) for p in ('return_path_ema.py','return_path_ema_state.py')},
            'raw_source_sha256': old['source_sha256'], 'half_life_updates': HALF_LIFE, 'beta': 2 ** (-1/HALF_LIFE),
            'fixed_epoch': FIXED, 'ema_epoch_selection': 'none; both epochs frozen from raw',
            'path_weight': old['path_weight'], 'pair_attempts': old['pair_attempts'], 'bins': old['bins']}
    dump(fold_dir / 'protocol.json', {**info, 'hardware': hw, 'pilot': bench})
    out = {}
    for c in chosen:
        directory = fold_dir / c.name
        directory.mkdir(exist_ok=False)
        def capture(tag, epoch, model, ema):
            return archive_point(directory, tag, c, epoch, model, ema, banks, splits['select'][1], refs[c.name,tag],
                                 norms, cols, info, deadline)
        points = replay_one(c, banks['fit'], tg, steps, epoch_plan(year,c,old['cells'][c.name]), capture, deadline)
        out[c.name] = {'config': asdict(c), 'points': points}
    gate(deadline)
    result = {**info, 'cells': out, 'raw_verified': True, 'hardware': hw, 'pilot': bench,
              'peak_cuda_reserved_GiB': torch.cuda.max_memory_reserved()/GIB, 'seconds': time.perf_counter()-start}
    dump(fold_dir / 'manifest.json', result)
    print(f'[verified] wf{year}: 4 points, both score windows exact; {result["seconds"]:.1f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', type=int, choices=(2021, 2022), required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pilot', action='store_true')
    mode.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    run(args.fold, pilot_only=args.pilot)


if __name__ == '__main__':
    main()
