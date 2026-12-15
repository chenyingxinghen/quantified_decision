"""§31：独立复评短窗归档与等更新数扩窗模型。从同候选分数测宽度 IC 和扣费超额。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg
from core.eval.weighted_ic import alpha_for_width
from scripts.experiments import return_path_ema_report as ruler
from scripts.experiments.return_path_joint_protocol import OUT, SEEDS, sha256

ORIGINAL = OUT.parent / 'nn_diagnostics' / 'controls29'
DEST = ORIGINAL.parent / 'coverage31'
PROTOCOL = 's31_fixed_updates_date_coverage'
NAMES = ('base7', 'base27', 'rank7', 'rank27')
TAGS = {'fixed': 'fixed', 'short_selected': 'best'}
FILES = {k: v for k, v in ruler.RAW_FILES.items() if k != 'daily_file'}


def reference(year):
    if year not in (2021, 2022) or cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR:
        raise ValueError('只接受登记的本仓库 Train 前推折')
    folder = ruler._canonical(ORIGINAL / f'wf{year}')
    path = ruler._file(folder, 'manifest.json')
    m = json.loads(path.read_text(encoding='utf-8'))
    if (m['protocol'], m['year'], m['fixed_epoch'], m['steps_per_epoch'], m['bins'], m['pair_attempts'],
            m['path_weight']) != ('s29_train_forward', year, 8, 138, 20, 8192, 0.2):
        raise ValueError('短窗基线配置与登记不一致')
    ruler._split_spec(m['splits'], year, path)
    files, digests = {}, {}
    for name in NAMES:
        cell = m['cells'][name]
        seed = int(name[4:]); arch = 'rank' if name.startswith('rank') else 'joint'
        if cell['config'] != dict(name=name, arch=arch, init=seed, order=seed, pairs=seed, loss='binned_gain'):
            raise ValueError(f'{name}: 基线细胞不符')
        for tag, original_tag in TAGS.items():
            p = cell['checkpoints'][original_tag]
            if not 1 <= p['epoch'] <= 8 or p['updates'] != 138*p['epoch'] or (tag == 'fixed' and p['epoch'] != 8):
                raise ValueError(f'{name}/{tag}: 基线更新次数不符')
            files[name,tag] = ruler._verified_files(folder, p, ruler.RAW_FILES, digests)
    return m, sha256(path), files


def read_scores(path, span, seed):
    with pq.ParquetFile(path) as source:
        if not ruler.SCORE_SCHEMA.issubset(source.schema_arrow.names) or source.metadata.num_rows != span['rows']:
            raise ValueError(f'{path}: 缺少完整预测或候选数不符')
        frame = ruler._sorted_keys(source.read(columns=ruler.SCORE_FIELDS).to_pandas(), path)
    ruler._check_dates(pd.Index(frame['date'].unique()), span, path)
    values = frame['score'].to_numpy(dtype=float)
    if (not np.isfinite(values).all() or not pd.api.types.is_integer_dtype(frame['seed'])
            or not frame['seed'].eq(seed).fillna(False).all()):
        raise ValueError(f'{path}: seed 或分数非法')
    return frame[ruler.KEY], values


def _inputs(year):
    old, src_sha, refs = reference(year)
    folder = ruler._canonical(DEST / f'wf{year}')
    m = json.loads(ruler._file(folder, 'manifest.json').read_text(encoding='utf-8'))
    if (m.get('protocol') != PROTOCOL or m.get('year') != year or m.get('source_manifest_sha256') != src_sha
            or m['splits'] != old['splits'] or set(m['cells']) != set(NAMES) or m['fixed_updates'] != 1104):
        raise ValueError(f'{year}: 扩窗清单与基线不符')
    wide, digests = {}, {}
    for name in NAMES:
        cell = m['cells'][name]
        if cell['config'] != old['cells'][name]['config'] or set(cell['points']) != set(TAGS):
            raise ValueError(f'{name}: 训练协议不匹配')
        plan = cell['schedule']
        if not (len(plan) == 8 and all(len(ep) == 138 and len(set(ep)) == 138 for ep in plan)):
            raise ValueError('扩窗日组更新数不符')
        dates, counts = np.unique([d for ep in plan for d in ep], return_counts=True)
        if (len(dates) != 534 or list(counts[-6:]) != [8]*6 or not (counts[:-6] == 2).all()
                or dates[0] != m['blocks'][0]['start'] or dates[-1] >= old['splits']['select']['start']):
            raise ValueError('日期覆盖或出现次数不符')
        for tag, orig in TAGS.items():
            point, base = cell['points'][tag], old['cells'][name]['checkpoints'][orig]
            if (point['epoch'], point['updates']) != (base['epoch'], base['updates']):
                raise ValueError('长短窗更新不配对')
            for s in ('select','test'):
                gate = m['reference_checks'][name][tag][s]
                if (gate['rows'] != m['splits'][s]['rows'] or gate['max_abs_score_diff'] != 0
                        or gate['max_abs_path_diff'] != 0):
                    raise ValueError('短窗归档复现门未通过')
            wide[name,tag] = ruler._verified_files(folder, point, FILES, digests)
    return m, refs, wide


def fold_report(year, inputs):
    m, refs, wide = inputs
    labels, dates = ruler._test_labels(year, m['splits']['test'])
    n_ref = int(np.median(labels.groupby('date',sort=False).size()))
    alphas = {n: alpha_for_width(n, n_ref) for n in ruler.WIDTHS}
    select_keys, cells, diff = None, {}, {}
    for name in NAMES:
        seed = m['cells'][name]['config']['init']
        cells[name] = {}
        for tag in TAGS:
            daily = {}
            for which, files in [('short',refs[name,tag]),('wide',wide[name,tag])]:
                keys, _ = read_scores(files['select_scores'], m['splits']['select'], seed)
                if select_keys is None:
                    select_keys = keys
                ruler._require_keys(keys, select_keys, files['select_scores'])
                keys, values = read_scores(files['test_scores'], m['splits']['test'], seed)
                ruler._require_keys(keys, labels[ruler.KEY], files['test_scores'])
                daily[which] = ruler._daily(labels, dates, values, alphas)
                if which == 'short':
                    ruler._verify_daily(files['daily_file'], daily[which])
            delta = diff[name,tag] = ruler._difference(daily['wide'], daily['short'])
            cells[name][tag] = {'epoch': m['cells'][name]['points'][tag]['epoch'],
                               'short': ruler._summarize(daily['short']), 'wide': ruler._summarize(daily['wide']),
                               'wide_minus_short': ruler._summarize(delta, paired=True)}
    paired = {arch: {tag: ruler._summarize(ruler._equal_order(diff[prefix+'7',tag], diff[prefix+'27',tag]), paired=True)
                     for tag in TAGS} for arch,prefix in [('joint','base'),('rank','rank')]}
    return {'dates': dates.tolist(), 'n_reference': n_ref, 'cells': cells, 'equal_seed': paired}


def decision(folds):
    fold_ok, seed_ok = {}, {}
    for k, f in folds.items():
        d = f['equal_seed']['joint']['fixed']
        net, ic = d['net_active5']['mean'], d['wic5']['mean']
        fold_ok[k] = {'delta_net_active5': net, 'delta_wic5': ic,
                      'passed': net is not None and ic is not None and net > 0 and ic >= 0}
    for seed in SEEDS:
        v = [f['cells'][f'base{seed}']['fixed']['wide_minus_short']['net_active5']['mean'] for f in folds.values()]
        mean = None if None in v else sum(v)/len(v)
        seed_ok[str(seed)] = {'delta_net_active5': mean, 'passed': mean is not None and mean > 0}
    return {'folds': fold_ok, 'seeds': seed_ok, 'retest_only': all(s['passed'] for s in (*fold_ok.values(), *seed_ok.values())),
            'production_evidence': False}


def run():
    inputs = {year: _inputs(year) for year in (2021, 2022)}
    folds = {str(year): fold_report(year, v) for year, v in inputs.items()}
    return {'protocol': PROTOCOL, 'metric_units': ruler.METRIC_UNITS, 'primary': 'joint/fixed/top5',
            'bootstrap': [ruler.BLOCK_DAYS,ruler.BOOT_REPS,ruler.BOOT_SEED], 'folds': folds, 'gate': decision(folds)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--save-result', action='store_true')
    args = ap.parse_args()
    target = ruler._canonical(DEST) / 'summary.json'
    if args.save_result and target.exists():
        raise FileExistsError(f'拒绝覆盖：{target}')
    text = json.dumps(run(), ensure_ascii=False, allow_nan=False, indent=2)
    if args.save_result:
        with target.open('x',encoding='utf-8') as f:
            f.write(text + '\n')
        print(target)
    else:
        print(text)
