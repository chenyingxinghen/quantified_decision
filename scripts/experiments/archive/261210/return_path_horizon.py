"""§35：Train 双折双 seed，固定八轮，仅比较 R1/R7 排序监督。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import psutil
import torch

from config import pipeline as cfg
from core.eval import tilt
from scripts.experiments.return_path_controls_data import _load_segment, evaluate_scores, fold_ranges
from scripts.experiments.return_path_controls_loss import step
from scripts.experiments.return_path_horizon_targets import paired_targets
from scripts.experiments.return_path_joint import configure_cuda, optimizer, predict
from scripts.experiments.return_path_joint_archive import load_best, save_best
from scripts.experiments.return_path_joint_data import DeviceWindow, feature_columns, fit_norms, make_targets
from scripts.experiments.return_path_joint_full import train_axis
from scripts.experiments.return_path_joint_protocol import ROOT, sha256
from scripts.experiments.return_path_metrics import block_interval

DEST = ROOT / 'data/experiments/nn_diagnostics/horizon35'
PROTOCOL = 's35_matched_r1_vs_r7_fixed8'
YEARS, SEEDS, ARMS = (2021, 2022), (7, 27), ('r7', 'r1')
EPOCHS, STEPS, MAX_SECONDS, GIB = 8, 138, 900, 2**30


def dump(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def check(deadline):
    if time.perf_counter() > deadline:
        raise TimeoutError('§35 总墙钟超过900秒，不发布完整结论')
    if psutil.Process().memory_info().rss > 11 * GIB:
        raise MemoryError('§35 RSS超过11 GiB')
    if torch.cuda.max_memory_reserved() > 3 * GIB:
        raise MemoryError('§35 CUDA reserved超过3 GiB')


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_hashes():
    names = ('return_path_horizon.py', 'return_path_horizon_targets.py', 'return_path_controls_data.py',
             'return_path_controls_loss.py', 'return_path_joint.py', 'return_path_joint_data.py',
             'return_path_joint_full.py', 'return_path_joint_model.py', 'return_path_joint_archive.py',
             'return_path_joint_protocol.py', 'return_path_labels.py', 'return_path_metrics.py')
    files = [Path(__file__).with_name(name) for name in names]
    files += [ROOT / 'core/eval' / name for name in ('tilt.py', 'weighted_ic.py')]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}


def state_hash(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build_fit(year, cols, device, deadline):
    axis = train_axis()
    spans = fold_ranges(axis, year)
    raw, truth = _load_segment(axis, 'fit', spans['fit'], cols)
    anchor = make_targets(raw, truth)
    if len(anchor.steps) != STEPS:
        raise ValueError('拟合更新日数不等于138')
    norms = fit_norms(raw, anchor)
    targets, audit = paired_targets(raw, truth, device)
    if audit['rank_days'] != 132:
        raise ValueError('共同成熟排序日数不等于132')
    dat = DeviceWindow(raw, norms, device)
    check(deadline)
    return dat, targets, anchor.steps, norms, spans, audit


def evaluation(raw, truth, scores):
    out = evaluate_scores(raw, truth, scores)
    table, returns = raw.keys.assign(score=scores), raw.keys.assign(r1=truth[:, 0])
    for width in (5, 50):
        series = tilt.tilt_series(table, returns, kind='breadth', top_n=width,
                                  ladder=5, buy_cost=.0008, sell_cost=.0013)
        for name in ('gross', 'active', 'cost', 'turnover_buy', 'turnover_sell', 'missing_weight'):
            out[f'{name}{width}'] = pd.Series(series[name], index=series['dates'])
    return out


def pilot(dat, targets, steps, device, deadline, select, root, norms, cols, load_seconds):
    from scripts.experiments.return_path_joint_model import new_model
    largest = max((i for i in steps if len(targets['r7'][i].rows)),
                  key=lambda i: dat.raw.parts[i].stop - dat.raw.parts[i].start)
    order = np.random.default_rng(7).permutation(steps)[:20]
    timings = {}
    for arm in ARMS:
        model = new_model('joint', 7).to(device)
        opt = optimizer(model)
        for _ in range(3):
            step(model, opt, dat, targets[arm], largest, arch='joint', loss='binned_gain', pair_seed=7, epoch=1)
        for label, days in [('largest', [largest] * 20), ('shuffled', order)]:
            torch.cuda.synchronize()
            started = time.perf_counter()
            for i in days:
                stats = step(model, opt, dat, targets[arm], int(i), arch='joint',
                             loss='binned_gain', pair_seed=7, epoch=1)
                check(deadline)
            torch.cuda.synchronize()
            if not torch.isfinite(stats).all().item():
                raise ValueError('吞吐门禁非有限损失/梯度')
            timings[f'{arm}_{label}'] = (time.perf_counter() - started) / len(days)
        started = time.perf_counter()
        values = predict(model, select[0], 'joint', deadline)
        evaluation(select[0].raw, select[1], values[:, 0])
        path = root / f'pilot_{arm}.pt'
        digest = save_best(path, model.state_dict(), rank_columns=cols, norms=norms, arm=arm, seed=7,
                           epoch=0, val_ic=0., fit={'pilot_only': True}, architecture='joint')
        restored, _ = load_best(path, rank_columns=cols, expected_sha256=digest, device=device, architecture='joint')
        timings[f'{arm}_score_archive'] = time.perf_counter() - started
        del model, opt, restored
    projected = 1.3 * (2 * 2 * EPOCHS * STEPS * sum(max(timings[f'{a}_largest'], timings[f'{a}_shuffled'])
                                                   for a in ARMS)
                       + 4 * (92 / 44) * sum(timings[f'{a}_score_archive'] for a in ARMS)
                       + 3 * load_seconds) + 90
    result = {'seconds_per_complete_day': timings, 'projected_remaining_seconds': projected,
              'remaining_seconds': float(deadline - time.perf_counter()), 'largest_date': str(dat.raw.dates[largest]),
              'largest_n': int(dat.raw.parts[largest].stop - dat.raw.parts[largest].start)}
    if projected > result['remaining_seconds']:
        raise TimeoutError(f'整日门禁预计剩余{projected:.1f}s超过预算，未启动正式训练')
    print('[pilot]', json.dumps(result), flush=True)
    return result


def train_one(folder, dat, target, steps, norms, cols, year, seed, arm, info, deadline):
    from scripts.experiments.return_path_joint_model import new_model
    model = new_model('joint', seed).to(dat.rank.device)
    init_hash = state_hash(model)
    opt = optimizer(model)
    rng = np.random.default_rng(seed)
    schedule, curve = [], []
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(steps)
        schedule.append([str(dat.raw.dates[i]) for i in order])
        stats = torch.zeros(6, device=dat.rank.device)
        for i in order:
            check(deadline)
            stats += step(model, opt, dat, target, int(i), arch='joint', loss='binned_gain',
                          pair_seed=seed, epoch=epoch)
        values = (stats / len(steps)).cpu().tolist()
        if not np.isfinite(values).all():
            raise ValueError('拟合损失或梯度非有限')
        curve.append({'epoch': epoch, 'mean': values})
    path = folder / f'{arm}_s{seed}.pt'
    fit = {**info, 'year': year, 'arm': arm, 'seed': seed, 'epoch': EPOCHS, 'updates': EPOCHS * STEPS,
           'schedule_sha256': json_hash(schedule), 'initial_state_sha256': init_hash,
           'selection': 'none; fixed epoch, val_ic field unused'}
    digest = save_best(path, model.state_dict(), rank_columns=cols, norms=norms, arm=arm, seed=seed,
                       epoch=EPOCHS, val_ic=0., fit=fit, architecture='joint')
    del opt
    restored, saved_norms = load_best(path, rank_columns=cols, expected_sha256=digest,
                                      device=dat.rank.device, architecture='joint')
    if state_hash(restored) != state_hash(model) or any(saved_norms[k].to_dict() != n.to_dict() for k, n in norms.items()):
        raise ValueError('归档权重/归一化回读不一致')
    model.eval()
    with torch.inference_mode():
        x = dat.inputs(steps[0], 'joint')
        if not all(torch.equal(a, b) for a, b in zip(model(*x), restored(*x), strict=True)):
            raise ValueError('归档双头输出不一致')
    item = {'file': path.name, 'sha256': digest, 'fit': fit, 'curve': curve}
    dump(folder / f'{arm}_s{seed}.json', item)
    print(f'[locked] wf{year}/{arm}/s{seed} updates={EPOCHS * STEPS}', flush=True)
    return item


def input_hashes(spans):
    paths = {cfg.MARKET_FEATURE_PANEL, ROOT / 'data/_meta/feature_whitelist.csv'}
    for span in spans.values():
        for year in range(int(span.warm[:4]), int(span.end[:4]) + 1):
            paths.update((cfg.CLEAN_DIR / f'daily_{year}.parquet', cfg.FEATURES_DIR / f'features_{year}.parquet'))
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(paths)}


def score_fold(root, year, manifest, cols, device, deadline):
    axis = train_axis()
    spans = fold_ranges(axis, year)
    folder = root / f'wf{year}'
    daily = {}
    for split in ('select', 'test'):
        raw, truth = _load_segment(axis, split, spans[split], cols)
        dat = None
        for seed in SEEDS:
            for arm in ARMS:
                key = f'{arm}_s{seed}'
                item = manifest['models'][key]
                model, norms = load_best(folder / item['file'], rank_columns=cols,
                                          expected_sha256=item['sha256'], device=device, architecture='joint')
                if dat is None:
                    dat = DeviceWindow(raw, norms, device)
                values = predict(model, dat, 'joint', deadline)
                scores = raw.keys.assign(seed=np.int16(seed), score=values[:, 0], **{
                    f'pred_r{h}': values[:, h] * .05 for h in range(1, 8)})
                path = folder / f'{key}_{split}.parquet'
                with path.open('xb') as stream:
                    scores.to_parquet(stream, index=False)
                frame = evaluation(raw, truth, values[:, 0])
                if not frame.index.equals(raw.dates) or frame['wic5'].count() != spans[split].days - 2:
                    raise ValueError('完整候选日轴或R1成熟日数不符')
                daily[key, split] = frame
                metrics_path = folder / f'{key}_{split}_daily.parquet'
                with metrics_path.open('xb') as stream:
                    frame.rename_axis('date').reset_index().to_parquet(stream, index=False)
                item[f'{split}_scores'] = {'file': path.name, 'sha256': sha256(path)}
                item[f'{split}_daily'] = {'file': metrics_path.name, 'sha256': sha256(metrics_path)}
                del model
                check(deadline)
        del dat, raw, truth
        gc.collect()
        torch.cuda.empty_cache()
    dump(folder / 'evaluated.json', manifest)
    return daily


def metric_unit(metric):
    if metric.startswith(('turnover', 'missing_weight')):
        return 'weight/day'
    return 'unitless' if metric.startswith(('wic', 'ic_')) else 'fraction/day'


def summarize(daily):
    metrics = ('wic5', 'net_active5', 'ic_r7', 'wic50', 'net_active50', 'net5',
               'gross5', 'active5', 'cost5', 'turnover_buy5', 'turnover_sell5', 'missing_weight5',
               'gross50', 'active50', 'cost50', 'turnover_buy50', 'turnover_sell50', 'missing_weight50')
    result = {}
    for split in ('select', 'test'):
        records = {(year, seed): {'year': year, 'seed': seed} for year in YEARS for seed in SEEDS}
        paired = {}
        for metric in metrics:
            parts, folds = [], []
            for year in YEARS:
                frames = [daily[year][f'{arm}_s{seed}', split] for seed in SEEDS for arm in ('r1', 'r7')]
                if any(not frame.index.equals(frames[0].index) for frame in frames[1:]):
                    raise ValueError('配对日轴不一致')
                values = np.stack([frame[metric].to_numpy(dtype=float) for frame in frames])
                common = np.isfinite(values).all(axis=0)
                if common.sum() < 20:
                    raise ValueError(f'{year}/{split}/{metric}共同日期不足20')
                differences = values[::2] - values[1::2]
                part = np.where(common, differences.mean(axis=0), np.nan)
                parts.append(part)
                folds.append({'year': year, 'days': int(common.sum()), 'axis_days': len(common),
                              'mean_delta': float(part[common].mean())})
                for i, seed in enumerate(SEEDS):
                    records[year, seed][metric] = {
                        'r1': float(values[2 * i, common].mean()),
                        'r7': float(values[2 * i + 1, common].mean()),
                        'delta': float(differences[i, common].mean()), 'days': int(common.sum())}
            paired[metric] = {'mean_delta': float(np.nanmean(np.concatenate(parts))),
                              'ci95': block_interval(parts), 'folds': folds, 'unit': metric_unit(metric)}
        result[split] = {'cells': list(records.values()), 'paired_seed_mean_within_fold': paired}
    cells = result['test']['cells']
    p = result['test']['paired_seed_mean_within_fold']
    ci = p['wic5']['ci95']
    gate = (all(c['wic5']['delta'] > 0 for c in cells) and ci is not None and ci[0] > 0
            and p['net_active5']['mean_delta'] > 0
            and all(f['mean_delta'] > 0 for f in p['net_active5']['folds'])
            and all(c['wic5']['r1'] > 0 and c['net_active5']['r1'] > 0 for c in cells))
    result['decision'] = {'status': 'retest_only' if gate else 'do_not_advance',
                          'gate_pass': bool(gate),
                          'caveat': 'Train内已观察前推折；通过也只允许独立复验，不是生产或开发窗晋级。'}
    return result


def run(root):
    started = time.perf_counter()
    deadline = started + MAX_SECONDS
    device, hardware = configure_cuda()
    cols = feature_columns()
    protocol = {'protocol': PROTOCOL, 'years': YEARS, 'seeds': SEEDS, 'arms': ARMS, 'epochs': EPOCHS,
                'steps_per_epoch': STEPS, 'updates_total': 2 * 2 * 2 * EPOCHS * STEPS,
                'source_sha256': source_hashes(), 'max_seconds': MAX_SECONDS, 'hardware': hardware,
                'lr': .001, 'weight_decay': .0001, 'clip': 1., 'path_weight': .2, 'bins': 20, 'pairs': 8192,
                'norm_anchor': 'original finite R7, fit only', 'rank_rows': 'finite R1 AND finite R7 for BOTH arms',
                'selection': 'none; eight epochs fixed before readings', 'costs': [.0008, .0013],
                'gate': 'four paired test wic5 deltas>0, seed-mean/fold-block CI lower>0; net_active delta>0 '
                        'in both folds; candidate absolute wic5/net_active>0 in four cells; retest only'}
    dump(root / 'protocol.json', protocol)
    try:
        manifests = {}
        for year in YEARS:
            folder = root / f'wf{year}'
            folder.mkdir()
            load_started = time.perf_counter()
            dat, targets, steps, norms, spans, audit = build_fit(year, cols, device, deadline)
            load_seconds = time.perf_counter() - load_started
            info = {'protocol': PROTOCOL, 'rank_target_audit': audit, 'source_sha256': protocol['source_sha256'],
                    'normalization_sha256': json_hash({k: n.to_dict() for k, n in norms.items()}),
                    'ranges': {k: asdict(v) for k, v in spans.items()}, 'input_sha256': input_hashes(spans)}
            if year == YEARS[0]:
                raw_select, truth_select = _load_segment(train_axis(), 'select', spans['select'], cols)
                select = (DeviceWindow(raw_select, norms, device), truth_select)
                dump(root / 'pilot.json', pilot(dat, targets, steps, device, deadline,
                                                select, root, norms, cols, load_seconds))
                del select, raw_select, truth_select
                gc.collect()
                torch.cuda.empty_cache()
            models = {}
            for seed in SEEDS:
                for arm in ARMS:
                    models[f'{arm}_s{seed}'] = train_one(folder, dat, targets[arm], steps, norms, cols,
                                                       year, seed, arm, info, deadline)
                a, b = models[f'r7_s{seed}']['fit'], models[f'r1_s{seed}']['fit']
                if any(a[k] != b[k] for k in ('initial_state_sha256', 'schedule_sha256', 'normalization_sha256')):
                    raise ValueError('配对初始化/日序/归一化不一致')
            manifests[year] = {'year': year, 'models': models, **info}
            dump(folder / 'fit.json', manifests[year])
            del dat, targets, norms
            gc.collect()
            torch.cuda.empty_cache()
        dump(root / 'locked.json', {'fits': {str(y): sha256(root / f'wf{y}/fit.json') for y in YEARS},
                                    'models': 8, 'scoring_started_after_all_locks': True})
        daily = {year: score_fold(root, year, manifests[year], cols, device, deadline) for year in YEARS}
        if source_hashes() != protocol['source_sha256']:
            raise ValueError('执行期间源码发生变化')
        for year in YEARS:
            if input_hashes(fold_ranges(train_axis(), year)) != manifests[year]['input_sha256']:
                raise ValueError('执行期间输入文件发生变化')
        result = {'protocol': PROTOCOL, **summarize(daily), 'seconds': time.perf_counter() - started,
                  'peak_reserved_gib': torch.cuda.max_memory_reserved() / GIB,
                  'rss_gib': psutil.Process().memory_info().rss / GIB}
        check(deadline)
        dump(root / 'summary.json', result)
        dump(root / 'complete.json', {'summary_sha256': sha256(root / 'summary.json'),
                                     'seconds': time.perf_counter() - started})
        print('[complete]', json.dumps(result['decision']), result['seconds'], flush=True)
    except Exception as exc:
        dump(root / 'stopped.json', {'error': type(exc).__name__, 'message': str(exc),
                                   'seconds': time.perf_counter() - started})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', required=True)
    parser.add_argument('--attempt', default='attempt01')
    args = parser.parse_args()
    if args.attempt not in ('attempt01', 'attempt02'):
        raise ValueError('仅登记attempt01/02，不接受任意输出路径')
    if cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR or psutil.virtual_memory().available < 8 * GIB:
        raise MemoryError('需要现役开发数据和8GiB可用RAM')
    if shutil.disk_usage(ROOT).free < 2 * GIB:
        raise OSError('需要2GiB可用磁盘')
    root = DEST / args.attempt
    root.mkdir(parents=True, exist_ok=False)
    run(root)


if __name__ == '__main__':
    main()
