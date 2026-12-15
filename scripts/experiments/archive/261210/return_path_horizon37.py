"""§37：R3 与 R7 排序监督配对探索；结果只允许 retest_only。"""
from __future__ import annotations

import argparse
from dataclasses import replace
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
from core.eval.weighted_ic import alpha_for_width, daily_weighted_ic
from scripts.experiments.return_path_controls_data import _load_segment, fold_ranges
from scripts.experiments.return_path_controls_loss import BINS, make_day_targets, step
from scripts.experiments.return_path_joint import configure_cuda, optimizer, predict
from scripts.experiments.return_path_joint_archive import load_best, save_best
from scripts.experiments.return_path_joint_data import DeviceWindow, feature_columns, fit_norms, make_targets
from scripts.experiments.return_path_joint_full import train_axis
from scripts.experiments.return_path_joint_protocol import ROOT, sha256
from scripts.experiments.return_path_metrics import block_interval

DEST = ROOT / 'data/experiments/nn_diagnostics/horizon37'
YEARS, SEEDS, ARMS = (2021, 2022), (7, 27), ('r7', 'r3')
EPOCHS, STEPS, MAX_SECONDS, GIB = 8, 138, 900, 2**30


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def dump(path: Path, value: dict) -> None:
    with path.open('x', encoding='utf-8') as stream:
        json.dump(_json_safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def check(deadline: float) -> None:
    if time.perf_counter() > deadline:
        raise TimeoutError('§37 总墙钟超过900秒')
    if psutil.Process().memory_info().rss > 11 * GIB:
        raise MemoryError('§37 RSS超过11 GiB')
    if torch.cuda.max_memory_reserved() > 3 * GIB:
        raise MemoryError('§37 CUDA reserved超过3 GiB')


def json_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def targets_for(raw, truth: np.ndarray, device):
    base = make_day_targets(raw, truth, device)
    matched = np.isfinite(truth[:, 2]) & np.isfinite(truth[:, 6])
    out = {}
    for horizon in (7, 3):
        days = []
        for day, sl in zip(base, raw.parts, strict=True):
            rows = np.flatnonzero(matched[sl])
            rank2 = (2 * pd.Series(truth[sl, horizon - 1][rows]).rank(method='average')
                     .to_numpy()).astype(np.int64)
            bins = (rank2 * BINS - 1) // (2 * len(rows)) if len(rows) else rank2
            a, r, b = torch.as_tensor(np.stack((rows, rank2, bins)), device=device)
            days.append(replace(day, rows=a, rank2=r, bins=b))
        out[f'r{horizon}'] = tuple(days)
    audit = {'r3_r7_matched_rows': int(matched.sum()),
             'r7_finite_rows': int(np.isfinite(truth[:, 6]).sum()),
             'rank_days': sum(bool(matched[sl].any()) for sl in raw.parts)}
    return out, audit


def score_metrics(raw, truth: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    rows = []
    n_ref = int(np.median([sl.stop - sl.start for sl in raw.parts]))
    alpha = alpha_for_width(min(5, n_ref), n_ref)
    for i, sl in enumerate(raw.parts):
        frame = raw.keys.iloc[sl]
        score = scores[sl]
        result = {'date': str(raw.dates[i])}
        for h in (1, 3, 7):
            ic = daily_weighted_ic(frame['date'], score, truth[sl, h - 1], alpha)
            result[f'wic{h}_top5'] = float(ic['ic'].iloc[0]) if len(ic) else np.nan
        order = np.lexsort((frame['code'].to_numpy(), -score))
        top = order[:5]
        for h in (1, 3, 7):
            y = truth[sl, h - 1]
            valid = np.isfinite(y)
            if len(top) == 5 and valid[top].all() and valid.any():
                result[f'top5_excess_r{h}'] = float(np.mean(y[top]) - np.mean(y[valid]))
            else:
                result[f'top5_excess_r{h}'] = np.nan
        rows.append(result)
    return pd.DataFrame(rows).set_index('date')


def paired_summary(daily: dict) -> dict:
    result = {}
    for metric in ('wic3_top5', 'top5_excess_r3', 'wic1_top5', 'wic7_top5', 'top5_excess_r1'):
        parts, folds, cells = [], [], []
        for year in YEARS:
            pair = [daily[year][f'r3_s{seed}'] for seed in SEEDS]
            base = [daily[year][f'r7_s{seed}'] for seed in SEEDS]
            values = np.stack([f[metric].to_numpy(float) for f in (*pair, *base)])
            common = np.isfinite(values).all(axis=0)
            if common.sum() < 20:
                raise ValueError(f'{year}/{metric}共同有效日期不足20')
            delta_by_seed = values[:2] - values[2:]
            delta = np.where(common, delta_by_seed.mean(axis=0), np.nan)
            parts.append(delta)
            folds.append({'year': year, 'days': int(common.sum()), 'axis_days': len(common),
                          'mean_delta': float(delta[common].mean())})
            for i, seed in enumerate(SEEDS):
                cells.append({'year': year, 'seed': seed,
                              'r3': float(values[i, common].mean()),
                              'r7': float(values[i + 2, common].mean()),
                              'delta': float(delta_by_seed[i, common].mean()),
                              'days': int(common.sum())})
        result[metric] = {'mean_delta': float(np.nanmean(np.concatenate(parts))),
                          'ci95': block_interval(parts), 'folds': folds, 'cells': cells}
    gates = {
        'r3_wic_delta_positive_four_cells': all(c['delta'] > 0 for c in result['wic3_top5']['cells']),
        'r3_wic_ci_lower_positive': result['wic3_top5']['ci95'] is not None and result['wic3_top5']['ci95'][0] > 0,
        'r3_excess_positive_four_cells': all(c['r3'] > 0 for c in result['top5_excess_r3']['cells']),
        'r3_excess_improves_both_folds': all(f['mean_delta'] > 0 for f in result['top5_excess_r3']['folds']),
    }
    passed = all(gates.values())
    result['gate_checks'] = gates
    result['decision'] = {'status': 'retest_only' if passed else 'do_not_advance',
                          'gate_pass': passed,
                          'caveat': '两折已用于既往研究；不构成独立验证，禁止开发窗、账户或生产晋级。'}
    return result


def pilot(dat, targets, steps, device, select, cols, norms, deadline, load_seconds):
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
        for label, indices in (('largest', [largest] * 20), ('shuffled', order)):
            torch.cuda.synchronize()
            started = time.perf_counter()
            for i in indices:
                step(model, opt, dat, targets[arm], int(i), arch='joint', loss='binned_gain', pair_seed=7, epoch=1)
                check(deadline)
            torch.cuda.synchronize()
            timings[f'{arm}_{label}'] = (time.perf_counter() - started) / len(indices)
        select_dat, select_truth = select
        started = time.perf_counter()
        values = predict(model, select_dat, 'joint', deadline)
        score_metrics(select_dat.raw, select_truth, values[:, 0])
        path = ROOT / 'data/experiments/nn_diagnostics/horizon37/pilot_roundtrip.pt'
        digest = save_best(path, model.state_dict(), rank_columns=cols, norms=norms,
                           arm=arm, seed=7, epoch=0, val_ic=0., fit={'pilot_only': True}, architecture='joint')
        restored, _ = load_best(path, rank_columns=cols, expected_sha256=digest, device=device, architecture='joint')
        timings[f'{arm}_score_archive'] = time.perf_counter() - started
        path.unlink()
        del model, opt, restored
        torch.cuda.empty_cache()
    step_s = max(max(timings[f'{arm}_largest'], timings[f'{arm}_shuffled']) for arm in ARMS)
    score_s = sum(timings[f'{arm}_score_archive'] for arm in ARMS)
    projected = 1.3 * (8832 * step_s + 4 * score_s + 2 * load_seconds) + 90
    result = {'timings': timings, 'largest_date': str(dat.raw.dates[largest]),
              'largest_n': int(dat.raw.parts[largest].stop - dat.raw.parts[largest].start),
              'projected_seconds': projected, 'remaining_seconds': deadline - time.perf_counter()}
    if projected > result['remaining_seconds']:
        raise TimeoutError(f'真实吞吐门禁预计剩余{projected:.1f}s超预算')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', required=True)
    parser.add_argument('--attempt', default='attempt01', choices=('attempt01',))
    args = parser.parse_args()
    if cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR or psutil.virtual_memory().available < 8 * GIB:
        raise MemoryError('需要现役开发数据和至少8GiB可用RAM')
    if shutil.disk_usage(ROOT).free < 2 * GIB:
        raise OSError('需要至少2GiB可用磁盘')
    root = DEST / args.attempt
    root.mkdir(parents=True, exist_ok=False)
    started, deadline = time.perf_counter(), time.perf_counter() + MAX_SECONDS
    try:
        device, hardware = configure_cuda()
        cols = feature_columns()
        axis = train_axis()
        protocol = {'protocol': 's37_matched_r3_vs_r7_fixed8', 'years': YEARS, 'seeds': SEEDS,
                    'arms': ARMS, 'epochs': EPOCHS, 'steps_per_epoch': STEPS,
                    'updates_total': 2 * 2 * 2 * EPOCHS * STEPS, 'rank_rows': 'finite R3 AND R7 for both arms',
                    'normalization_anchor': 'finite R7 rows in fit only',
                    'selection': 'none; fixed eight epochs', 'costs': [.0008, .0013],
                    'path_weight': .2, 'bins': BINS, 'pairs': 8192, 'hardware': hardware,
                    'source_sha256': {Path(__file__).name: sha256(Path(__file__)),
                                      'return_path_controls_loss.py': sha256(Path(__file__).with_name('return_path_controls_loss.py')),
                                      'return_path_joint_model.py': sha256(Path(__file__).with_name('return_path_joint_model.py'))}}
        dump(root / 'protocol.json', protocol)
        all_daily, summaries = {}, {}
        from scripts.experiments.return_path_joint_model import new_model
        for year in YEARS:
            check(deadline)
            spans = fold_ranges(axis, year)
            load_started = time.perf_counter()
            raw, truth = _load_segment(axis, 'fit', spans['fit'], cols)
            anchor = make_targets(raw, truth)
            if len(anchor.steps) != STEPS:
                raise ValueError(f'{year} 拟合更新日数不是138')
            norms = fit_norms(raw, anchor)
            targets, audit = targets_for(raw, truth, device)
            dat = DeviceWindow(raw, norms, device)
            load_seconds = time.perf_counter() - load_started
            if year == YEARS[0]:
                select_raw, select_truth = _load_segment(axis, 'select', spans['select'], cols)
                select_dat = DeviceWindow(select_raw, norms, device)
                pilot_report = pilot(dat, targets, anchor.steps, device, (select_dat, select_truth),
                                     cols, norms, deadline, load_seconds)
                dump(root / 'pilot.json', pilot_report)
                del select_raw, select_truth, select_dat
                gc.collect()
                torch.cuda.empty_cache()
            folder = root / f'wf{year}'
            folder.mkdir()
            year_daily = {}
            model_items = {}
            for seed in SEEDS:
                for arm in ARMS:
                    model = new_model('joint', seed).to(device)
                    initial = hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes()
                                                     for t in model.state_dict().values())).hexdigest()
                    opt = optimizer(model)
                    rng = np.random.default_rng(seed)
                    schedule = []
                    for epoch in range(1, EPOCHS + 1):
                        model.train()
                        order = rng.permutation(anchor.steps)
                        schedule.append([str(raw.dates[i]) for i in order])
                        for i in order:
                            check(deadline)
                            step(model, opt, dat, targets[arm], int(i), arch='joint',
                                 loss='binned_gain', pair_seed=seed, epoch=epoch)
                    schedule_hash = json_hash({'days': schedule})
                    path = folder / f'{arm}_s{seed}.pt'
                    digest = save_best(path, model.state_dict(), rank_columns=cols, norms=norms,
                                       arm=arm, seed=seed, epoch=EPOCHS, val_ic=0.,
                                       fit={'year': year, 'arm': arm, 'seed': seed, 'updates': EPOCHS * STEPS,
                                            'initial_sha256': initial, 'schedule_sha256': schedule_hash},
                                       architecture='joint')
                    restored, _ = load_best(path, rank_columns=cols, expected_sha256=digest,
                                            device=device, architecture='joint')
                    model_items[f'{arm}_s{seed}'] = {'file': path.name, 'sha256': digest,
                                                      'initial_sha256': initial, 'schedule_sha256': schedule_hash}
                    del opt, model
                    for split in ('select', 'test'):
                        eval_raw, eval_truth = _load_segment(axis, split, spans[split], cols)
                        eval_dat = DeviceWindow(eval_raw, norms, device)
                        pred = predict(restored, eval_dat, 'joint', deadline)
                        scores = pred[:, 0]
                        daily = score_metrics(eval_raw, eval_truth, scores)
                        key = f'{arm}_s{seed}'
                        year_daily.setdefault(split, {})[key] = daily
                        pf = folder / f'{key}_{split}_daily.parquet'
                        with pf.open('xb') as stream:
                            daily.rename_axis('date').reset_index().to_parquet(stream, index=False)
                        if split == 'test':
                            sf = folder / f'{key}_{split}_scores.parquet'
                            table = eval_raw.keys.assign(seed=np.int16(seed), score=scores)
                            with sf.open('xb') as stream:
                                table.to_parquet(stream, index=False)
                        del eval_raw, eval_truth, eval_dat
                        gc.collect()
                    del restored
                    torch.cuda.empty_cache()
                    print(f'[locked] wf{year}/{arm}/s{seed}', flush=True)
            if model_items['r7_s7']['initial_sha256'] != model_items['r3_s7']['initial_sha256'] or model_items['r7_s7']['schedule_sha256'] != model_items['r3_s7']['schedule_sha256']:
                raise ValueError('seed 7 两臂初始化/日序未配对')
            if model_items['r7_s27']['initial_sha256'] != model_items['r3_s27']['initial_sha256'] or model_items['r7_s27']['schedule_sha256'] != model_items['r3_s27']['schedule_sha256']:
                raise ValueError('seed 27 两臂初始化/日序未配对')
            dump(folder / 'fit.json', {'year': year, 'audit': audit, 'ranges': {k: v.__dict__ for k, v in spans.items()}, 'models': model_items})
            all_daily[year] = year_daily['test']
            summaries[str(year)] = {k: {name: frame.reset_index().to_dict(orient='records')
                                         for name, frame in split.items()} for k, split in year_daily.items()}
            del raw, truth, anchor, norms, targets, dat
            gc.collect()
            torch.cuda.empty_cache()
        summary = {'protocol': protocol['protocol'], 'paired_test': paired_summary(all_daily),
                   'seconds': time.perf_counter() - started,
                   'peak_reserved_gib': torch.cuda.max_memory_reserved() / GIB,
                   'rss_gib': psutil.Process().memory_info().rss / GIB}
        dump(root / 'daily_summary.json', summaries)
        dump(root / 'summary.json', summary)
        dump(root / 'complete.json', {'summary_sha256': sha256(root / 'summary.json')})
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    except Exception as exc:
        dump(root / 'stopped.json', {'error': type(exc).__name__, 'message': str(exc),
                                     'seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    main()
