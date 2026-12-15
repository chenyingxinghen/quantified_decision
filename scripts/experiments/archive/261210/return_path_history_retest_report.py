"""§32 冻结复验的只读收益报告；仅用本次 2017/2018 日配对差判门，不并入 §31。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.eval.weighted_ic import alpha_for_width
from scripts.experiments.return_path_coverage_report import decision, read_scores
from scripts.experiments.return_path_history_retest_protocol import DEST, NAMES, POOLS, PROTOCOL, YEARS, locked_inputs, ruler
from scripts.experiments.return_path_joint_protocol import sha256


def verified(year, fit, fit_sha):
    folder = ruler._canonical(DEST / f'wf{year}')
    m = json.loads(ruler._file(folder, 'manifest.json').read_bytes())
    if (m.get('protocol'), m.get('year'), m.get('fit_sha256')) != (PROTOCOL, year, fit_sha):
        raise ValueError('评分和拟合不是同一折/同一清单')
    span = m['test']; expected = fit['ranges']['test']
    if ((span['warm'],span['start'],span['end_and_quote_cap'],span['days']) !=
            (expected['warm'], expected['start'], expected['end'], expected['days'])
            or not 0 < span['rows'] <= 5200*span['days'] or set(m['scores']) != set(POOLS)):
        raise ValueError('后续评分窗口/规模不符')
    for pool, cells in m['scores'].items():
        if set(cells) != set(NAMES):
            raise ValueError('复验矩阵不完整')
        for name, point in cells.items():
            ruler._expect_sha(sha256(ruler._file(folder, point['test_scores'])), point['test_sha256'], name)
            parity = point['parity']
            if (parity['rows'] != span['rows'] or parity['max_abs_score_diff'] != 0 or parity['max_abs_path_diff'] != 0
                    or parity['seed'] != fit['cells'][pool][name]['config']['init']):
                raise ValueError('完整轴上的交易分/路径分数回读不符')
    return m


def evaluate(year, fit, m):
    folder = DEST / f'wf{year}'
    labels, dates = ruler._test_labels(year, m['test'])
    n_ref = int(np.median(labels.groupby('date',sort=False).size()))
    alphas = {n: alpha_for_width(n, n_ref) for n in ruler.WIDTHS}
    span = fit['ranges']['select']; sel = {**span, 'end_and_quote_cap':span['end'], 'rows':fit['select_rows']}
    first_select, cells, ds = None, {}, {}
    for name in NAMES:
        seed = int(name[4:]); daily = {}
        for pool in POOLS:
            point = fit['cells'][pool][name]['point']
            p = ruler._file(folder, point['select_scores'])
            keys, _ = read_scores(p, sel, seed)
            if first_select is None:
                first_select = keys
            ruler._require_keys(keys, first_select, p)
            p = ruler._file(folder, m['scores'][pool][name]['test_scores'])
            keys, scores = read_scores(p, m['test'], seed)
            ruler._require_keys(keys, labels[ruler.KEY], p)
            daily[pool] = ruler._daily(labels, dates, scores, alphas)
        delta = ds[name] = ruler._difference(daily['wide'], daily['short'])
        cells[name] = {'fixed': {'short':ruler._summarize(daily['short']), 'wide':ruler._summarize(daily['wide']),
                                 'wide_minus_short':ruler._summarize(delta, paired=True)}}
    paired = {a:{'fixed': ruler._summarize(ruler._equal_order(ds[p+'7'], ds[p+'27']), paired=True)}
              for a,p in [('joint','base'),('rank','rank')]}
    return {'dates':dates.tolist(), 'n_reference':n_ref, 'wic_alpha':alphas, 'cells':cells, 'equal_seed':paired}


def run():
    locked = locked_inputs()
    manifests = {y: verified(y, *locked[y]) for y in YEARS}
    folds = {str(y):evaluate(y, locked[y][0], manifests[y]) for y in YEARS}
    return {'protocol':PROTOCOL, 'scope':'earlier Train retest only; not production OOS',
            'point':'fixed 1104', 'primary':'joint/top5', 'metric_units':ruler.METRIC_UNITS,
            'bootstrap':[ruler.BLOCK_DAYS,ruler.BOOT_REPS,ruler.BOOT_SEED],
            'folds':folds, 'gate':decision(folds)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save-result', action='store_true')
    args = parser.parse_args()
    target = ruler._canonical(DEST) / 'summary.json'
    if args.save_result and target.exists():
        raise FileExistsError(f'拒绝覆盖：{target}')
    text = json.dumps(run(), ensure_ascii=False, indent=2, allow_nan=False)
    if args.save_result:
        with target.open('x', encoding='utf-8') as stream:
            stream.write(text + '\n')
        print(target)
    else:
        print(text)
