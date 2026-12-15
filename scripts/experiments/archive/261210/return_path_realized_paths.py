"""固定 T 日选股，比较随后真实的七个开盘收益；不拟合、不用预测路径或账户。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg
from core.data.calendar import calendar_range
from core.eval.model_evaluation import EvaluationWindow, development_path, read_score_table
from scripts.experiments.return_path_joint_protocol import DEV, FIT_FILE, KEY, OUT, ROOT, SCORE_FILE, SEEDS, sha256
from scripts.experiments.return_path_labels import BAR_COLUMNS, HORIZON, build_return_paths, return_columns
from scripts.experiments.return_path_metrics import BLOCK_DAYS, BOOT_REPS, BOOT_SEED, block_interval
from scripts.experiments.return_path_score_returns import DEST, MODELS, RESULT as SCORE_REPORT

WIDTHS = (5, 50)
RESULT = DEST / 'realized_paths_vs_gbdt.json'


def basket_paths(scores, paths, days, widths=WIDTHS):
    if not scores[KEY].equals(paths[KEY]):
        raise ValueError('七点标签与全截面评分键不一致')
    n = max(widths)
    ranked = scores.reset_index(drop=True).sort_values(['date', 'score', 'code'], ascending=[True, False, True])
    picks = ranked.groupby('date', sort=False).head(n)
    if not np.array_equal(picks['date'].to_numpy(), np.repeat(days, n)):
        raise ValueError('信号日轴缺失或有交易日不满 Top-N')
    ids = picks.index.to_numpy().reshape(len(days), n)
    truth = paths[return_columns()].to_numpy(dtype=float)
    # One absent observation invalidates that day's full basket path, never its original picks.
    result = {}
    for width in widths:
        selected = truth[ids[:, :width]]
        complete = np.isfinite(selected).all(axis=(1, 2))
        curve = np.full((len(days), HORIZON), np.nan)
        curve[complete] = selected[complete].mean(axis=1)
        result[width] = curve
    return result


def paired(curve, base, *, reference='gbdt'):
    own, ref = np.isfinite(curve).all(axis=1), np.isfinite(base).all(axis=1)
    valid = own & ref
    out = {'eligible_days': len(valid), 'model_complete_days': int(own.sum()),
           f'{reference}_complete_days': int(ref.sum()), 'paired_days': int(valid.sum())}
    if not valid.any():
        return out
    # Percentage points. Signed deviation above the chord is early realization, not a drawdown.
    delta = np.where(valid[:, None], (curve - base) * 100, np.nan)
    shape = (delta[:, :-1] - delta[:, [-1]] * (np.arange(1, HORIZON) / HORIZON)).mean(axis=1)
    out[f'{reference}_path_pct'] = (100 * base[valid].mean(axis=0)).tolist()
    out.update(model_path_pct=(100 * curve[valid].mean(axis=0)).tolist(),
               delta_path_pp=delta[valid].mean(axis=0).tolist(), r7_ci95_pp=block_interval([delta[:, -1]]),
               early_shape_delta_pp=float(shape[valid].mean()), early_shape_ci95_pp=block_interval([shape]))
    return out


def run(*, capacity_control=False):
    if cfg.DATA_DIR != cfg.ACTIVE_DATA_DIR:
        raise ValueError('只复核现役开发期分数与报价')
    manifest = development_path(OUT / FIT_FILE if capacity_control else SCORE_REPORT)
    prior = json.loads(manifest.read_text(encoding='utf-8'))
    models = ('rank', 'joint') if capacity_control else MODELS
    hashes = {}
    report = {'protocol': 'selected_basket_realized_open_paths', 'widths': list(WIDTHS), 'cost': 0,
              'bootstrap_block_reps_seed': [BLOCK_DAYS, BOOT_REPS, BOOT_SEED],
              'score_report_sha256': sha256(manifest), 'windows': {}}
    if capacity_control:
        report['control'] = {'source': FIT_FILE, 'baseline': 'rank', 'parameters': prior['parameters'],
                             'loss': prior['loss'], 'epochs': prior['epochs']}
    for w in DEV:
        window = EvaluationWindow(w.start, w.end)
        days = calendar_range(w.start, w.end)
        if len(days) != w.days:
            raise ValueError(f'{w.name} 市场日历漂移')
        bars = pd.read_parquet(development_path(cfg.CLEAN_DIR / f'daily_{w.start[:4]}.parquet'),
                               columns=list(BAR_COLUMNS), filters=[('date', '>=', w.start), ('date', '<=', w.end)])
        labels = build_return_paths(bars, days, start=w.start, end=w.end, label_end=w.end)
        aligned, cells = None, {}
        for seed in SEEDS:
            curves = {}
            for name in models:
                if capacity_control:
                    path, digest, field = development_path(OUT / SCORE_FILE), prior['score_sha256'], f'{name}_score'
                else:
                    source = prior['windows'][w.name]['models'][f'{name}/s{seed}']['score_file']
                    path, digest = development_path(ROOT / source), prior['score_sha256'][source]
                    field = 'rank' if name == 'gbdt_oof' else 'score'
                if not path.is_relative_to(DEST.parent):
                    raise ValueError(f'评分不属于冻结的实验目录：{path}')
                if path not in hashes:
                    hashes[path] = sha256(path)
                if hashes[path] != digest:
                    raise ValueError(f'评分 SHA-256 不符：{path}')
                model = read_score_table(path, window, score_column=field, seed=seed)
                scores = model.scores.sort_values(KEY, ignore_index=True)
                if model.coverage != 'full' or len(scores) != w.rows:
                    raise ValueError(f'{name}/{seed}/{w.name} 并非完整截面')
                if aligned is None:
                    aligned = scores[KEY].merge(labels, how='left', on=KEY, validate='one_to_one', indicator=True)
                    if not aligned['_merge'].eq('both').all():
                        raise ValueError('部分 T 日候选缺标签键')
                curves[name] = basket_paths(scores, aligned, days)
            mature = slice(0, len(days) - HORIZON - 1)
            for name in models[1:]:
                cells[f'{name}/s{seed}'] = {
                    f'top{n}': paired(curves[name][n][mature], curves[models[0]][n][mature],
                                      reference='rank' if capacity_control else 'gbdt') for n in WIDTHS}
        report['windows'][w.name] = {'start': w.start, 'quote_end': w.end, 'mature_signal_days': days[mature].tolist(),
                                     'comparisons': cells}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capacity-control', action='store_true', help='单独比较历史 §6 的 joint 与同容量 rank-only')
    parser.add_argument('--save-result', action='store_true')
    args = parser.parse_args()
    result = DEST / 'realized_paths_capacity.json' if args.capacity_control else RESULT
    if args.save_result and result.exists():
        raise FileExistsError(f'拒绝覆盖：{result}')
    text = json.dumps(run(capacity_control=args.capacity_control), ensure_ascii=False, indent=2, allow_nan=False)
    if args.save_result:
        with result.open('x', encoding='utf-8') as f:
            f.write(text + '\n')
        print(result)
    else:
        print(text)


if __name__ == '__main__':
    main()
