"""§33 只读冻结分数的倾斜尺与原引擎账户诊断，不训练、不选模。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config import pipeline as cfg
from core.data.calendar import calendar_range
from core.eval import tilt
from core.eval.model_evaluation import EvaluationWindow, evaluate_account, read_score_table
from scripts.experiments.return_path_full_train import DEST, dump
from scripts.experiments.return_path_joint_protocol import DEV, KEY, OUT, ROOT, SEEDS, sha256
from scripts.experiments.return_path_score_returns import BOOT, profile


def same_keys(scores, keys):
    if not scores[KEY].equals(keys):
        raise ValueError('模型完整候选键不同；不允许静默交集或补股')


def run(*, account=False, deadline=None, dest=DEST):
    deadline = deadline or time.perf_counter()+1800
    sources = json.loads((dest/'scores.json').read_text(encoding='utf-8'))
    ref = OUT/'oof_scores.parquet'
    if sha256(ref) != json.loads((OUT/'oof_manifest.json').read_text(encoding='utf-8'))['score_sha256']:
        raise ValueError('折外GBDT分数SHA不匹配')
    report = {'protocol': 'section33_full_training', 'return_units': 'tilt: pp/day; account: percent',
              'tilt_costs': [0.0008, 0.0013], 'account_costs': [0.005, 0.005],
              'selection_sha256': sha256(dest/'selection.json'), 'windows': {},
              'caveat': 'Observed development windows; GBDT differs in fit dates and target; no production promotion.'}
    for w in DEV:
        window = EvaluationWindow(w.start, w.end)
        models = []
        for seed in SEEDS:
            for arch in ('joint', 'rank', 'gbdt'):
                if arch == 'gbdt':
                    path, column = ref, 'rank'
                else:
                    matches = [s for s in sources if s['window'] == w.name and s['arch'] == arch and s['seed'] == seed]
                    if len(matches) != 1:
                        raise ValueError('模型分数清单不完整')
                    src = matches[0]
                    path, column = ROOT/src['file'], 'score'
                    if sha256(path) != src['sha256']:
                        raise ValueError('NN分数SHA不符')
                model = read_score_table(path, window, seed=seed, score_column=column)
                model.name = f'{arch}_s{seed}'
                model.scores = model.scores.sort_values(KEY, ignore_index=True)
                if len(model.scores) != w.rows:
                    raise ValueError('开发窗候选数与冻结协议不同')
                models.append(model)
        keys = models[0].scores[KEY]
        for model in models:
            same_keys(model.scores, keys)
        days = calendar_range(w.start, w.end)
        if list(keys['date'].unique()) != list(days):
            raise ValueError('完整信号日覆盖不符')
        bars = pd.read_parquet(cfg.CLEAN_DIR/f'daily_{w.start[:4]}.parquet',
                               columns=list(tilt.BAR_COLUMNS), filters=[('date', '>=', w.start), ('date', '<=', w.end)])
        quotes = tilt.next_open_returns(bars, days, start=w.start, end=w.end, quote_end=w.end)
        returns = keys.merge(quotes, on=KEY, how='left', validate='one_to_one', indicator=True)
        if not returns['_merge'].eq('both').all():
            raise ValueError('候选缺少报价键')
        returns = returns.drop(columns='_merge')
        entries, series = {}, {}
        for model in models:
            if time.perf_counter() >= deadline:
                raise TimeoutError('§33评价总预算耗尽')
            entries[model.name], series[model.name] = profile(model.scores, returns)
        for seed in SEEDS:
            for arch in ('joint', 'rank'):
                name = f'{arch}_s{seed}'
                entries[name]['paired_net_active_minus'] = {}
                for baseline in ('rank', 'gbdt'):
                    if arch == baseline:
                        continue
                    other = f'{baseline}_s{seed}'
                    entries[name]['paired_net_active_minus'][other] = {
                        width: tilt._summ((s-series[other][width]).to_numpy(), *BOOT)
                        for width, s in series[name].items()}
        summary = {'tilt': entries}
        dump(dest/f'tilt_{w.name}.json', summary) if account else None
        if account:
            remaining = int(deadline-time.perf_counter())
            if remaining <= 0:
                raise TimeoutError('账户前总预算耗尽')
            summary['account'] = evaluate_account(window, models, production_root=ROOT.with_name('quantified_decision'),
                                                   max_positions=5, buy_cost=0.005, sell_cost=0.005,
                                                   timeout=min(600, remaining))
            dump(dest/f'account_{w.name}.json', summary['account'])
        report['windows'][w.name] = summary
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--account', action='store_true')
    parser.add_argument('--directory', type=Path, default=DEST, help='已归档full33实验目录；只读复评不重新拟合')
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not directory.is_relative_to(DEST.resolve()):
        raise ValueError('复评目录必须在full33内')
    print(json.dumps(run(account=args.account, dest=directory), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
