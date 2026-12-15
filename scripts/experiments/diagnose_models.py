from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import torch

from config import pipeline as cfg
from config.research import (DIAGNOSTIC_ARMS as ARMS, DIAGNOSTIC_COMPARISONS as COMPARISONS, DIAGNOSTIC_COST,
                             DIAGNOSTIC_CPU_THREADS as CPU_THREADS, DIAGNOSTIC_ID, DIAGNOSTIC_PURGE as PURGE,
                             DIAGNOSTIC_REUSED_YEARS, DIAGNOSTIC_SEEDS as SEEDS, DIAGNOSTIC_TRAIN_START as TRAIN_START,
                             DIAGNOSTIC_TREE_ROUNDS as TREE_ROUNDS, DIAGNOSTIC_WIDTHS, DIAGNOSTIC_YEARS as YEARS,
                             FEATURE_SHA, PATH_UNIT)
from core.data.annual_panel import annual_dates, fit_annual_norms, load_annual_panel
from core.data.calendar import trading_calendar
from core.data.research import dev_file, feature_columns
from core.eval.fold_archive import ARCHIVE, archive_path, arm_names, checked_files, exclusive_run, file_sha, read_arm, read_json, write_json
from core.models.annual_fit import NEURAL_RECIPE, HistoryBank, TrainingPanel, fit_neural, make_neural, predict_neural
from core.models.norm import NormStats

TREE = {'objective': 'regression', 'learning_rate': 0.05, 'num_leaves': 31, 'min_data_in_leaf': 200,
        'feature_fraction': 0.6, 'bagging_fraction': 0.65, 'bagging_freq': 1, 'lambda_l2': 1.0,
        'num_threads': CPU_THREADS, 'max_bin': 63, 'force_col_wise': True, 'deterministic': True, 'verbose': -1}


def log(message: str):
    print(f'[{datetime.now():%m-%d %H:%M:%S}] {message}', flush=True)


def protocol(device):
    return {'id': DIAGNOSTIC_ID, 'years': list(YEARS), 'fit_start_year': TRAIN_START, 'purge': PURGE,
            'seeds': list(SEEDS), 'arms': list(ARMS), 'feature_sha256': FEATURE_SHA,
            'target': 'raw adjusted T+1 open to T+2 open, scaled by 0.05 for fitting',
            'annual_quote_cap': True, 'scoring_scope': 'full T-close candidate pool; never filter by future quote',
            'cost': list(DIAGNOSTIC_COST), 'widths': list(DIAGNOSTIC_WIDTHS), 'comparison_family': [list(x) for x in COMPARISONS],
            'reused_years': list(DIAGNOSTIC_REUSED_YEARS), 'oos_access': False,
            'neural': NEURAL_RECIPE, 'tree': TREE | {'rounds': TREE_ROUNDS}, 'device': str(device),
            'libraries': {'torch': str(torch.__version__), 'lightgbm': lgb.__version__, 'numpy': np.__version__,
                          'pandas': pd.__version__, 'arrow': pa.__version__}}


def source_files():
    paths = [cfg.CLEAN_DIR / 'market_daily.parquet', cfg.MARKET_FEATURE_PANEL, cfg.META_DIR / 'feature_whitelist.csv']
    paths.extend(cfg.CLEAN_DIR / f'daily_{y}.parquet' for y in range(TRAIN_START - 1, YEARS[-1] + 1))
    paths.extend(cfg.FEATURES_DIR / f'features_{y}.parquet' for y in range(TRAIN_START, YEARS[-1] + 1))
    return [dev_file(p) for p in paths]


def file_stats(path):
    info = path.stat()
    return [info.st_size, info.st_mtime_ns]


def freeze_inputs(out: Path, spec: dict, inputs):
    p = archive_path(out / 'protocol.json')
    if p.exists() and read_json(p) != spec:
        raise ValueError('冻结配置与已登记版本不符，不得混拼年度结果')
    files = [__file__, 'config/research.py', 'config/models.py', 'core/data/annual_panel.py', 'core/data/calendar.py',
             'core/data/research.py', 'core/labels/return_path.py', 'core/models/annual_fit.py',
             'core/models/multibranch.py', 'core/models/norm.py']
    code = {str(Path(f).resolve().relative_to(ROOT).as_posix()): file_sha(ROOT / f) for f in files}
    stamp = archive_path(out / 'sources.json')
    snapshot = {path.relative_to(ROOT).as_posix(): {'stat': file_stats(path), 'sha256': file_sha(path)} for path in inputs}
    expected = {'code': code, 'inputs': snapshot}
    if stamp.exists() and read_json(stamp) != expected:
        raise ValueError('现役源码或数据快照与已归档的年度模型不一致')
    assert_inputs(inputs, snapshot)
    if not stamp.exists():
        write_json(stamp, expected)
    if not p.exists():
        write_json(p, spec)
    return snapshot


def assert_inputs(inputs, snapshot):
    if any(file_stats(p) != snapshot[p.relative_to(ROOT).as_posix()]['stat'] for p in inputs):
        raise RuntimeError('训练期间开发输入变动；拒绝继续发布')


def prepare_fold(folder, year, cal, train, limits, test):
    fold_start = cal.searchsorted(f'{year}-01-01')
    cutoff = cal[fold_start - PURGE - 1]
    rows = [p.rows_through(n) for p, n in zip(train, limits, strict=True)]
    valid = [int(np.isfinite(p.r1[:n]).sum()) for p, n in zip(train, rows, strict=True)]
    binding = {'year': year, 'train_cut': cutoff, 'train_label_max_date': cal[fold_start - PURGE + 1],
               'train_first': train[0].raw.dates[0], 'train_days': sum(limits), 'train_candidates': sum(rows),
               'train_labeled_rows': sum(valid), 'test_first': test.raw.dates[0],
               'test_last_signal': test.raw.dates[-1], 'test_quote_end': test.quote_end,
               'test_rows': len(test.raw.keys), 'test_days': len(test.raw.parts),
               'test_labeled_rows': int(np.isfinite(test.r1).sum())}
    manifest = archive_path(folder / 'panel.json')
    if manifest.is_file():
        saved = read_json(manifest)
        checked_files(folder, saved['files'])
        if saved['dates'] != binding:
            raise ValueError(f'{year} 折界或样本覆盖与归档不符')
    else:
        norm_file = archive_path(folder / 'norms.json')
        norms = fit_annual_norms(train, limits)
        write_json(norm_file, {name: stats.to_dict() for name, stats in norms.items()})
        universe = archive_path(folder / 'universe.parquet')
        pending = universe.with_suffix('.partial')
        test.universe().to_parquet(pending, index=False)
        os.replace(pending, universe)
        saved = {'dates': binding, 'files': {p.name: file_sha(p) for p in (norm_file, universe)}}
        write_json(manifest, saved)
    return saved


def run_fold(out, year, cal, panel, device, check_snapshot):
    t0 = time.perf_counter()
    folder = archive_path(out / str(year))
    folder.mkdir(exist_ok=True)
    has_arms = [n for n in arm_names() if archive_path(folder / f'{n}.json').is_file()]
    cutoff = cal[cal.searchsorted(f'{year}-01-01') - PURGE - 1]
    train = [panel(y) for y in range(TRAIN_START, year)]
    test = panel(year)
    limits = [p.days_through(cutoff) for p in train]
    manifest = prepare_fold(folder, year, cal, train, limits, test)
    binding = manifest['dates'] | {'panel_sha256': file_sha(folder / 'panel.json'),
                                  'protocol_sha256': file_sha(out / 'protocol.json'),
                                  'sources_sha256': file_sha(out / 'sources.json')}
    for name in has_arms:
        read_arm(folder, name, binding)
    log(f'{year} 训练 {binding["train_labeled_rows"]:,} 成熟行 / {sum(limits)} 日；评价 '
        f'{binding["test_rows"]:,} 候选 / {binding["test_days"]} 日；复用 {len(has_arms)}/{len(arm_names())}')
    if len(has_arms) == len(arm_names()):
        write_json(folder / 'complete.json', binding)
        return

    norm = {name: NormStats.from_dict(value) for name, value in read_json(folder / 'norms.json').items()}
    fit = [TrainingPanel(p, norm['rank'].transform(p.raw.rank[:p.rows_through(n)]), n)
           for p, n in zip(train, limits, strict=True)]
    evaluate = TrainingPanel(test, norm['rank'].transform(test.raw.rank), len(test.raw.parts))
    dataset = None
    banks, test_bank = [None] * len(fit), None
    for arm in ARMS:
        for seed in SEEDS:
            name = f'{arm}_s{seed}'
            if name in has_arms:
                continue
            t1 = time.perf_counter()
            phase = 'CPU LightGBM' if arm == 'gbdt' else f'{device.type.upper()} NN'
            log(f'{year}/{name} {phase} 开始')
            if arm == 'gbdt':
                if dataset is None:
                    truth = [p.panel.r1[:len(p.rank)] for p in fit]
                    known = [np.isfinite(y) for y in truth]
                    x = np.concatenate([p.rank[m] for p, m in zip(fit, known, strict=True)])
                    y = np.concatenate([v[m] for v, m in zip(truth, known, strict=True)]) / PATH_UNIT
                    dataset = lgb.Dataset(x, label=y, params={'max_bin': TREE['max_bin'], 'num_threads': CPU_THREADS}).construct()
                    del x, y
                def tree_progress(env):
                    if (env.iteration + 1) % 40 == 0:
                        log(f'{year}/{name} CPU boosting {env.iteration + 1}/{TREE_ROUNDS}')
                booster = lgb.train(TREE | {'seed': seed}, dataset, num_boost_round=TREE_ROUNDS,
                                    callbacks=[tree_progress])
                weight = archive_path(folder / f'{name}.txt')
                temp = weight.with_suffix('.partial')
                booster.save_model(str(temp))
                os.replace(temp, weight)
                score = booster.predict(evaluate.rank, num_threads=CPU_THREADS) * PATH_UNIT
                history = {'boost_rounds': booster.current_iteration()}
                del booster
            else:
                if arm == 'joint' and test_bank is None:
                    log(f'{year} 建立紧凑 60 日行情库；仅逐块前向')
                    banks = [HistoryBank(p, norm, device) for p in fit]
                    test_bank = HistoryBank(evaluate, norm, device)
                model = make_neural(arm, seed, evaluate.rank.shape[1])
                history = {'fit_mse_epochs': fit_neural(model, arm, seed, fit, banks, device,
                                                        lambda msg: log(f'{year}/{name} {msg}'))}
                weight = archive_path(folder / f'{name}.pt')
                temp = weight.with_suffix('.partial')
                torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, temp)
                os.replace(temp, weight)
                score = predict_neural(model, arm, evaluate, test_bank, device)
                del model
            if score.shape != (binding['test_rows'],) or not np.isfinite(score).all():
                raise ValueError(f'{name} 分数行不完整或非有限')
            check_snapshot()
            dest = archive_path(folder / f'{name}.npy')
            temp = dest.with_suffix('.partial')
            with temp.open('wb') as handle:
                np.save(handle, score.astype(np.float32, copy=False), allow_pickle=False)
            os.replace(temp, dest)
            write_json(archive_path(folder / f'{name}.json'), {'arm_seed': name, 'binding': binding,
                       'elapsed_seconds': time.perf_counter() - t1, 'fit': history,
                       'files': {p.name: file_sha(p) for p in (weight, dest)}})
            log(f'{year}/{name} 已封存权重与同日全候选分数，{time.perf_counter()-t1:.1f}s')
        if arm == 'gbdt':
            del dataset
    write_json(archive_path(folder / 'complete.json'), binding)
    log(f'{year} 折完整，{time.perf_counter()-t0:.1f}s')


def main(argv=None):
    ap = argparse.ArgumentParser(description='阶段1/2：开发期年度前推的共同 R1 模型对照')
    ap.add_argument('--years', type=int, nargs='+', choices=YEARS, default=YEARS)
    ap.add_argument('--preflight', action='store_true')
    args = ap.parse_args(argv)
    paths = source_files()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    pa.set_cpu_count(CPU_THREADS)
    pa.set_io_thread_count(2)
    columns = feature_columns()
    cal = pd.Index(trading_calendar())
    if cal.hasnans or not cal.is_unique or not cal.is_monotonic_increasing or cal[-1] > cfg.SPLIT['val_end']:
        raise ValueError('开发期日历无效')
    device = torch.device('cuda' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'cpu')
    log(f'设备 {device}，PyArrow/LightGBM 各最多 {CPU_THREADS} CPU 线程；无 OOS 访问')
    if args.preflight:
        for y in sorted(set(args.years)):
            w = annual_dates(cal, y)
            p = load_annual_panel(cal, y, columns)
            log(f'{y} {w.warm} .. {w.last_signal} 报价截至 {w.last_quote}：'
                f'{len(p.r1):,} 候选，{np.isfinite(p.r1).mean():.4%} 成熟，{len(p.raw.parts)} 日')
        return
    out = archive_path(ARCHIVE)
    out.mkdir(exist_ok=True)
    with exclusive_run(out / 'run.lock'):
        log('哈希校验开发期年度分区与训练源码（CPU/磁盘）')
        snapshot = freeze_inputs(out, protocol(device), paths)
        def check():
            assert_inputs(paths, snapshot)
        panels = {}
        def panel(year):
            if year not in panels:
                log(f'{year} CPU 数据准备：点时特征、候选和年内成熟 R1')
                panels[year] = load_annual_panel(cal, year, columns)
            return panels[year]
        for year in sorted(set(args.years)):
            check()
            run_fold(out, year, cal, panel, device, check)
        log(f'请求的年度折已封存：{out}')


if __name__ == '__main__':
    main()
