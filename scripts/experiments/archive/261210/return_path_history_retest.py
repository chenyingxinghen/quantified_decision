"""§32：严格按 §31 的固定步复验，先训练封存两折，再独立给后续检验窗评分。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg
from scripts.experiments.return_path_controls import cells, checkpoint, dump, save_scores, validation_ic
from scripts.experiments.return_path_controls_data import _load_segment, daily_r7
from scripts.experiments.return_path_controls_loss import make_day_targets, step
from scripts.experiments.return_path_coverage import MAX_ROWS, MAX_SECONDS, check, pilot
from scripts.experiments.return_path_coverage_data import BLOCKS, LAG, MATURE, ROUNDS, SLOTS, extend_tail
from scripts.experiments.return_path_ema_state import assert_raw_replay
from scripts.experiments.return_path_history_retest_protocol import (
    DEST, NAMES, POOLS, PROTOCOL, YEARS, calendar, date_log, locked_inputs, norm_digest, plan, predecessor, ruler,
    source_hashes,
)
from scripts.experiments.return_path_joint import GIB, configure_cuda, optimizer, predict
from scripts.experiments.return_path_joint_archive import load_best
from scripts.experiments.return_path_joint_data import DeviceWindow, feature_columns, fit_norms, make_targets
from scripts.experiments.return_path_joint_full import train_read
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import ROOT, sha256
from scripts.experiments.return_path_joint_steps import clip_fraction
from scripts.experiments.return_path_labels import BAR_COLUMNS


def prepare(axis, splits, blocks, cols, device, deadline):
    fit = splits['fit']
    fit_axis = axis[:axis.get_loc(fit.end)+1]
    recent = _load_segment(fit_axis, 'short_fit', fit, cols)
    norms = fit_norms(recent[0], make_targets(*recent))
    banks, tg, meta = [], [], []
    for b, (span, cap) in enumerate(blocks):
        if cap > fit.end or span.end > cap:
            raise ValueError('报价越过共用 fit 上界')
        if b == BLOCKS-1:
            raw, truth = recent
        else:
            raw, truth = _load_segment(fit_axis, 'wide_fit', span, cols)
            tail = fit_axis[fit_axis.slice_indexer(raw.dates[-LAG], cap)]
            quotes = train_read(cfg.CLEAN_DIR, 'daily', BAR_COLUMNS, tail[0], cap)
            extend_tail(raw, truth, quotes, tail)
        t = make_targets(raw, truth)
        want = SLOTS if b == BLOCKS-1 else MATURE
        if t.steps != list(range(want)) or [i for i,s in enumerate(raw.parts) if t.mask[s,-1].any()] != list(range(MATURE)):
            raise ValueError('实际监督日、仅路径日与冻结调度不一致')
        banks.append(DeviceWindow(raw, norms, device))
        tg.append(make_day_targets(raw, truth, device))
        meta.append({**asdict(span), 'quote_cap': cap, 'rows': len(raw.keys), 'mask_rows': t.mask.sum(0).tolist(),
                     'clip_fraction': clip_fraction(SimpleNamespace(raw=raw, target=t), norms)})
        if sum(x['rows'] for x in meta) > MAX_ROWS:
            raise ValueError('扩窗候选超出行数上限')
        check(deadline)
    return norms, banks, tg, meta


def initial_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode()); h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fit_cell(out, c, pool, banks, tg, sel, sel_y, norms, cols, info, expected_dates, deadline):
    out.mkdir(exist_ok=False)
    model = new_model(c.arch, c.init).to(sel.rank.device)
    init = initial_digest(model)
    opt = optimizer(model)
    curve, seen = [], []
    for e, slots in enumerate(plan(c.order, pool), start=1):
        model.train()
        stats, days, row_passes = [], [], 0
        for k, (b, j) in enumerate(slots):
            if not k % 8:
                check(deadline)
            stats.append(step(model, opt, banks[b], tg[b], j, **c.kwargs(e)))
            raw = banks[b].raw
            days.append(str(raw.dates[j])); row_passes += raw.parts[j].stop - raw.parts[j].start
        a = torch.stack(stats).cpu().numpy()
        if a.shape != (SLOTS, 6) or not np.isfinite(a).all() or days != expected_dates[e-1]:
            raise ValueError('更新数、训练统计或实际访问日期异常')
        curve.append({'epoch': e, 'rows': int(row_passes), 'total': float(a[:,0].mean()),
                      'clip_fraction': float((a[:,3] > 1).mean())})
        seen.append(days)
    vic = validation_ic(model, sel, sel_y, c.arch, deadline)
    point = checkpoint(out, 'fixed', model, sel, norms, cols, c, {**info, 'pool': pool, 'selection': 'none'},
                       ROUNDS, vic, range(SLOTS))
    restored, saved = load_best(out.parent / point['checkpoint'], rank_columns=cols,
                                expected_sha256=point['checkpoint_sha256'], device=sel.rank.device, architecture=c.arch)
    if norm_digest(saved) != info['norm_sha256']:
        raise ValueError('归档的四路归一化不符')
    values = predict(restored, sel, c.arch, deadline)
    if not np.isclose(daily_r7(sel.raw, sel_y, values[:, 0]).mean(), vic, atol=1e-9, rtol=0):
        raise AssertionError('从归档重算未复现内部窗固定轮次 IC')
    path = out / 'select.parquet'
    point['select_sha256'] = save_scores(path, sel.raw, values, c.init)
    point['select_scores'] = path.relative_to(out.parent).as_posix()
    assert_raw_replay(sel.raw.keys, values, pd.read_parquet(path), c.init)
    item = {'config': asdict(c), 'point': point, 'initial_state_sha256': init,
            'curve': curve, 'training_row_passes': sum(x['rows'] for x in curve), 'schedule': seen}
    dump(out/'fit.json', item)
    check(deadline)
    print(f'[locked] {info["year"]}/{pool}/{c.name}: {point["updates"]} updates', flush=True)
    return item


def admission():
    if shutil.disk_usage(DEST.parent).free < 2*GIB or psutil.virtual_memory().available < 8*GIB:
        raise OSError('磁盘或 RAM 未达到启动门槛')
    return configure_cuda()


def train(year, *, pilot_only=False):
    start = time.perf_counter(); deadline = start + MAX_SECONDS
    folder = ruler._canonical(DEST / f'wf{year}')
    if not pilot_only and folder.exists():
        raise FileExistsError(f'拒绝覆盖；已有模型不能为复评而重训：{folder}')
    src = predecessor()
    axis, splits, blocks = calendar(year)
    device, hw = admission(); cols = feature_columns()
    norms, banks, tg, block_meta = prepare(axis, splits, blocks, cols, device, deadline)
    # The test market panel/quotes are not loaded in this mode.
    select_axis = axis[:axis.get_loc(splits['select'].end)+1]
    raw, truth = _load_segment(select_axis, 'select', splits['select'], cols)
    sel = DeviceWindow(raw, norms, device)
    chosen = [c for c in cells() if c.name in NAMES]
    bench = pilot(chosen * len(POOLS), banks, tg, sel, deadline)
    if pilot_only:
        return
    folder.mkdir(parents=True, exist_ok=False)
    info = {'protocol': PROTOCOL, 'year': year, 'predecessor_sha256': src, 'source_sha256': source_hashes(),
            'fixed_updates': ROUNDS*SLOTS, 'path_weight': 0.2, 'pair_count': 8192, 'bins': 20,
            'norm_sha256': norm_digest(norms), 'ranges': {k: asdict(v) for k,v in splits.items()},
            'blocks': block_meta, 'select_rows': len(raw.keys)}
    dump(folder/'protocol.json', {**info, 'hardware': hw, 'pilot': bench})
    items = {}
    for pool in POOLS:
        group = items[pool] = {}
        for c in chosen:
            dates = date_log(axis, blocks, c.order, pool)
            group[c.name] = fit_cell(folder/f'{pool}_{c.name}', c, pool, banks, tg, sel, truth, norms, cols,
                                     info, dates, deadline)
            if pool == 'wide' and group[c.name]['initial_state_sha256'] != items['short'][c.name]['initial_state_sha256']:
                raise AssertionError('长短窗不是同一初始化')
    check(deadline)
    dump(folder/'fit.json', {**info, 'cells': items, 'hardware': hw, 'pilot': bench,
                             'peak_cuda_reserved_GiB': torch.cuda.max_memory_reserved()/GIB,
                             'seconds': time.perf_counter()-start})
    print(f'[fit complete] {year}: 8 fits locked in {time.perf_counter()-start:.1f}s; own test not opened', flush=True)


def score_fold(year, m, fit_sha, device):
    start = time.perf_counter(); deadline = start + 120
    folder = ruler._canonical(DEST / f'wf{year}'); directory = folder/'test_scores'
    if directory.exists() or (folder/'manifest.json').exists():
        raise FileExistsError(f'拒绝重写已存在的检验分数：{folder}')
    axis, splits, _ = calendar(year); span = splits['test']; cols = feature_columns()
    raw, _ = _load_segment(axis, 'test', span, cols)
    bank, files = None, {}
    directory.mkdir(exist_ok=False)
    for pool in POOLS:
        group = files[pool] = {}
        for name, item in m['cells'][pool].items():
            pt, c = item['point'], item['config']
            model, norms = load_best(ruler._file(folder, pt['checkpoint']), rank_columns=cols,
                                     expected_sha256=pt['checkpoint_sha256'], device=device, architecture=c['arch'])
            if norm_digest(norms) != m['norm_sha256']:
                raise ValueError('预测时归一化与短窗 fit 不符')
            if bank is None:
                bank = DeviceWindow(raw, norms, device)
            pred = predict(model, bank, c['arch'], deadline)
            path = directory/f'{pool}_{name}.parquet'
            digest = save_scores(path, raw, pred, c['init'])
            parity = assert_raw_replay(raw.keys, pred, pd.read_parquet(path), c['init'])
            group[name] = {'test_scores': path.relative_to(folder).as_posix(), 'test_sha256': digest, 'parity': parity}
            check(deadline)
    dump(folder/'manifest.json', {'protocol': PROTOCOL, 'year': year, 'fit_sha256': fit_sha,
                                  'test': {'start': span.start, 'end_and_quote_cap': span.end, 'warm': span.warm,
                                           'days': span.days, 'rows': len(raw.keys)},
                                  'scores': files, 'seconds': time.perf_counter()-start})
    print(f'[scored] {year}: {len(raw.keys):,} rows × 8 archived models', flush=True)


def score():
    locked = locked_inputs()  # Both folds' full fits and selection files must exist before opening either test panel.
    if any((DEST/f'wf{y}'/'test_scores').exists() or (DEST/f'wf{y}'/'manifest.json').exists() for y in YEARS):
        raise FileExistsError('已有后续窗产物，不覆盖、不重新推理')
    device, _ = admission()
    for year in YEARS:
        score_fold(year, *locked[year], device)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', type=int, choices=YEARS)
    mode = parser.add_mutually_exclusive_group(required=True)
    for opt in ('--pilot', '--train', '--score'):
        mode.add_argument(opt, action='store_true')
    args = parser.parse_args()
    if args.score != (args.fold is None):
        parser.error('--pilot/--train 需要一个 --fold；--score 必须同时核验两折，不能指定 --fold')
    if args.score:
        score()
    else:
        train(args.fold, pilot_only=args.pilot)
