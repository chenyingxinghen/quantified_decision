"""§31：同一组更新槽位、相同短窗归一化，扩大四路及等容量单路的训练日期池。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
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
from scripts.experiments.return_path_controls import cells, checkpoint, dump, save_scores, validation_ic
from scripts.experiments.return_path_controls_data import _load_segment, daily_r7, fold_ranges
from scripts.experiments.return_path_controls_loss import make_day_targets, step
from scripts.experiments.return_path_coverage_data import BLOCKS, MATURE, ROUNDS, SLOTS, load_blocks, schedule
from scripts.experiments.return_path_coverage_report import DEST, NAMES, PROTOCOL, TAGS, reference
from scripts.experiments.return_path_ema_state import assert_raw_replay
from scripts.experiments.return_path_joint import GIB, configure_cuda, optimizer, predict
from scripts.experiments.return_path_joint_archive import load_best
from scripts.experiments.return_path_joint_data import DeviceWindow, feature_columns, make_targets
from scripts.experiments.return_path_joint_full import train_axis
from scripts.experiments.return_path_joint_model import new_model
from scripts.experiments.return_path_joint_protocol import MAX_RESERVED_GIB, sha256
from scripts.experiments.return_path_joint_steps import clip_fraction

MAX_SECONDS, MAX_ROWS = 480, 2_400_000


def check(deadline):
    if time.perf_counter() >= deadline:
        raise TimeoutError('日期覆盖实验超出单折 480 秒，不发布完整清单')
    if torch.cuda.max_memory_reserved() > MAX_RESERVED_GIB * GIB or psutil.Process().memory_info().rss > 8 * GIB:
        raise MemoryError('超过 3 GiB GPU 缓存或 8 GiB 工作集限额')


def prepare(axis, year, cols, norms, device, deadline):
    banks, targets, meta = [], [], []
    for b, (raw, truth, cap) in enumerate(load_blocks(axis, year, cols)):
        t = make_targets(raw, truth)
        steps = list(range(SLOTS if b == BLOCKS - 1 else MATURE))
        if t.steps != steps or [i for i, s in enumerate(raw.parts) if t.mask[s, -1].any()] != list(range(MATURE)):
            raise ValueError(f'块 {b} 的有监督日期或 R7 成熟分布不符')
        banks.append(DeviceWindow(raw, norms, device))
        targets.append(make_day_targets(raw, truth, device))
        meta.append({'start': str(raw.dates[0]), 'end': str(raw.dates[-1]), 'warm': str(raw.axis[0]), 'quote_cap': str(cap),
                     'signal_days': len(raw.dates), 'candidate_rows': len(raw.keys), 'update_days': len(steps),
                     'update_candidate_rows': int(sum(raw.parts[j].stop - raw.parts[j].start for j in steps)),
                     'label_rows': t.mask.sum(axis=0).tolist(),
                     'clip_fraction': clip_fraction(SimpleNamespace(raw=raw, target=t), norms)})
        if sum(x['candidate_rows'] for x in meta) > MAX_ROWS:
            raise ValueError('总候选行数超过 240 万')
        check(deadline)
    return banks, targets, meta


def verify_short(old, refs, chosen, inference, cols, norms, device, deadline):
    out = {}
    for c in chosen:
        out[c.name] = {}
        for tag, oldtag in TAGS.items():
            src = old['cells'][c.name]['checkpoints'][oldtag]
            files = refs[c.name,tag]
            model, n = load_best(files['checkpoint'], rank_columns=cols, expected_sha256=src['checkpoint_sha256'],
                                 architecture=c.arch, device=device)
            if {k: v.to_dict() for k,v in n.items()} != {k: v.to_dict() for k,v in norms.items()}:
                raise ValueError('短窗各臂/时点归一化不一致')
            checked = {}
            for s, dat in inference.items():
                pred = predict(model, dat, c.arch, deadline)
                checked[s] = assert_raw_replay(dat.raw.keys, pred, pd.read_parquet(files[f'{s}_scores']), c.init)
            out[c.name][tag] = checked
            check(deadline)
    return out


def pilot(chosen, banks, targets, sel, deadline):
    b, i = max(((b, i) for b in range(BLOCKS) for i in range(MATURE)),
               key=lambda bi: banks[bi[0]].raw.parts[bi[1]].stop - banks[bi[0]].raw.parts[bi[1]].start)
    raw, train_s, infer_s = banks[b].raw, {}, {}
    for c in chosen:
        if c.arch in train_s:
            continue
        model = new_model(c.arch, c.init).to(sel.rank.device)
        opt = optimizer(model)
        for e in range(1, 4):
            step(model, opt, banks[b], targets[b], i, **c.kwargs(e))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for e in range(1, 21):
            result = step(model, opt, banks[b], targets[b], i, **c.kwargs(e))
        torch.cuda.synchronize()
        train_s[c.arch] = (time.perf_counter() - t0) / 20
        if not torch.isfinite(result).all().item():
            raise ValueError('真实整日损失/梯度非有限')
        model.eval()
        t0 = time.perf_counter()
        predict(model, sel, c.arch, deadline)
        infer_s[c.arch] = (time.perf_counter() - t0) / len(sel.raw.dates)
        check(deadline)
    # Per point: short select/test verification, wide selection IC, then archived wide select/test scores.
    estimate = 1.25 * sum(ROUNDS*SLOTS*train_s[c.arch] + 2*(2*(44+48)+44)*infer_s[c.arch] for c in chosen) + 60
    report = {'date': raw.dates[i], 'n': int(raw.parts[i].stop - raw.parts[i].start), 'train_sec_per_day': train_s,
              'infer_sec_per_day': infer_s, 'projected_remaining_sec': estimate,
              'remaining_budget_sec': deadline - time.perf_counter(), 'peak_GiB': torch.cuda.max_memory_reserved()/GIB}
    print('[pilot]', report, flush=True)
    if estimate > report['remaining_budget_sec']:
        raise TimeoutError('真实吞吐外推超预算，未启动正式扩窗拟合')
    return report


def fit(out, cell, banks, targets, sel, sel_y, cols, norms, old_cell, info, deadline):
    out.mkdir(exist_ok=False)
    model = new_model(cell.arch,cell.init).to(sel.rank.device)
    opt = optimizer(model)
    wanted = {tag: old_cell['checkpoints'][oldtag]['epoch'] for tag,oldtag in TAGS.items()}
    curve, visited, points = [], [], {}
    for e, plan in enumerate(schedule(cell.order), start=1):
        model.train()
        records, dates, rows = [], [], 0
        for k,(b,j) in enumerate(plan):
            if k % 8 == 0:
                check(deadline)
            records.append(step(model, opt, banks[b], targets[b], j, **cell.kwargs(e)))
            raw = banks[b].raw
            dates.append(str(raw.dates[j])); rows += raw.parts[j].stop - raw.parts[j].start
        visited.append(dates)
        a = torch.stack(records).cpu().numpy()
        if a.shape != (SLOTS,6) or not np.isfinite(a).all():
            raise ValueError('实际更新次数或损失异常')
        curve.append({'epoch': e, 'rows': int(rows), 'loss': float(a[:,0].mean()), 'clip_fraction': float((a[:,3]>1).mean())})
        for tag,epoch in wanted.items():
            if e == epoch:
                vic = validation_ic(model, sel, sel_y, cell.arch, deadline)
                point = checkpoint(out, tag, model, sel, norms, cols, cell,
                                   {**info, 'schedule_seed': cell.order, 'selection': 'same updates as short archive'},
                                   e, vic, range(SLOTS))
                points[tag] = point
    if set(points) != set(TAGS):
        raise ValueError('未归档两个冻结更新点')
    item = {'config': asdict(cell), 'points': points, 'schedule': visited, 'curve': curve,
            'training_row_passes': sum(x['rows'] for x in curve)}
    dump(out/'fit.json', item)
    print(f'[locked] {cell.name}: short-selected ep{wanted["short_selected"]}, fixed {ROUNDS*SLOTS} steps', flush=True)
    return item


def run(year, *, pilot_only=False):
    start = time.perf_counter(); deadline = start + MAX_SECONDS
    folder = DEST / f'wf{year}'
    if folder.resolve() != folder or (not pilot_only and folder.exists()):
        raise FileExistsError(f'拒绝覆盖或重定向；已有分数请复核归档：{folder}')
    if shutil.disk_usage(DEST.parent).free < 2*GIB or psutil.virtual_memory().available < 8*GIB:
        raise OSError('磁盘或 RAM 空余未通过门禁')
    old, src_sha, refs = reference(year)
    for name,h in old['source_sha256'].items():
        if Path(name).name != name or sha256(Path(__file__).with_name(name)) != h:
            raise ValueError(f'§29 输入/模型/训练源码与基线不匹配：{name}')
    device, hardware = configure_cuda()
    cols = feature_columns()
    seed_ref = old['cells']['base7']['checkpoints']['fixed']
    _, norms = load_best(refs['base7','fixed']['checkpoint'], rank_columns=cols,
                         expected_sha256=seed_ref['checkpoint_sha256'], architecture='joint')
    norm_blob = json.dumps({k: v.to_dict() for k, v in norms.items()}, sort_keys=True, allow_nan=False, separators=(',', ':'))
    norm_hash = hashlib.sha256(norm_blob.encode()).hexdigest()
    axis = train_axis(); ranges = fold_ranges(axis, year)
    banks, targets, blocks = prepare(axis,year,cols,norms,device,deadline)
    if blocks[-1]['start'] != old['splits']['fit']['start'] or blocks[-1]['end'] != old['splits']['fit']['end_and_quote_cap']:
        raise ValueError('两臂 fit 截止时间或短窗起点不同')
    inference = {}; sel_y = None
    for name in ('select','test'):
        raw, y = _load_segment(axis,name,ranges[name],cols)
        if (len(raw.keys),raw.dates[0],raw.dates[-1]) != (old['splits'][name]['rows'],old['splits'][name]['start'],old['splits'][name]['end_and_quote_cap']):
            raise ValueError(f'{name} 评价轴与短窗不符')
        inference[name] = DeviceWindow(raw,norms,device)
        if name == 'select':
            sel_y = y
    del y
    chosen = [c for c in cells() if c.name in NAMES]
    bench = pilot(chosen,banks,targets,inference['select'],deadline)
    if pilot_only:
        return
    checks = verify_short(old,refs,chosen,inference,cols,norms,device,deadline)
    folder.mkdir(parents=True,exist_ok=False)
    info = {'protocol': PROTOCOL,'year':year,'source_manifest_sha256':src_sha,'fixed_updates': ROUNDS*SLOTS,
            'splits':old['splits'],'splits_note':'fit is the reference short fit; actual wide dates are in blocks',
            'blocks':blocks,'normalization_sha256':norm_hash,'source_sha256':{name:sha256(Path(__file__).with_name(name)) for name in
            ('return_path_coverage.py','return_path_coverage_data.py','return_path_coverage_report.py')}}
    dump(folder/'protocol.json',{**info,'pilot':bench,'hardware':hardware})
    items = {c.name:fit(folder/c.name,c,banks,targets,inference['select'],sel_y,cols,norms,
                        old['cells'][c.name],info,deadline) for c in chosen}
    # All model choices are now fixed. Only inference is used to produce the held-out score tables.
    for c in chosen:
        for tag,p in items[c.name]['points'].items():
            model, saved = load_best(folder/p['checkpoint'],rank_columns=cols,expected_sha256=p['checkpoint_sha256'],
                                     device=device,architecture=c.arch)
            if any(saved[k].to_dict()!=v.to_dict() for k,v in norms.items()):
                raise ValueError('回读权重改变了冻结归一化')
            for split,dat in inference.items():
                v = predict(model,dat,c.arch,deadline)
                if split=='select' and not np.isclose(daily_r7(dat.raw,sel_y,v[:,0]).mean(),p['select_ic'],atol=1e-9,rtol=0):
                    raise ValueError('回读权重未复现同点内部 IC')
                path = folder/c.name/f'{tag}_{split}.parquet'
                p[f'{split}_sha256'] = save_scores(path,dat.raw,v,c.init)
                p[f'{split}_scores'] = path.relative_to(folder).as_posix()
                check(deadline)
    result = {**info,'cells':items,'reference_checks':checks,'hardware':hardware,'pilot':bench,
              'seconds':time.perf_counter()-start,'peak_cuda_reserved_GiB':torch.cuda.max_memory_reserved()/GIB}
    check(deadline)
    dump(folder/'manifest.json', result)
    print(f'[complete] {year}: 4 fits, {result["seconds"]:.1f}s, {result["peak_cuda_reserved_GiB"]:.2f} GiB',flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--fold',type=int,choices=(2021,2022),required=True)
    action = ap.add_mutually_exclusive_group(required=True)
    action.add_argument('--pilot',action='store_true'); action.add_argument('--train',action='store_true')
    args = ap.parse_args()
    run(args.fold,pilot_only=args.pilot)
