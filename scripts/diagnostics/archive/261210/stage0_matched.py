import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from config import pipeline as cfg
from core.data.calendar import calendar_range
from core.eval.fixed_holding import fixed_holding_daily
from core.eval.fold_archive import file_sha, read_json
from core.eval.model_evaluation import EvaluationWindow, development_path, json_result, read_score_table
from core.eval.ruler import eval_causal_candidates, load_ruler
from core.eval.tilt import load_bars, next_open_returns

history = cfg.DATA_DIR / 'experiments/archive/261210'
base = history / 'nn_diagnostics'
run = base / 'full33/attempt04'
reference = history / 'return_path/oof_scores.parquet'
ref_manifest = read_json(reference.with_name('oof_manifest.json'))
assert file_sha(reference) == ref_manifest['score_sha256']
bridge = read_json(base / 'bridge34/attempt03.json')
for name, sha in bridge['source_sha256'].items():
    assert file_sha(run / name) == sha, name
sources = read_json(run / 'scores.json')
sc = {k['window'] + '/' + k['arch'] + '_s' + str(k['seed']): k for k in sources}
summary = {}
for window, start, end in [('2023-Q3', '2023-07-01', '2023-09-30'), ('2024-Q4', '2024-10-01', '2024-12-31')]:
    period = EvaluationWindow(start, end)
    days = calendar_range(start, end)
    raw = load_bars(start, end)
    returns = next_open_returns(raw, days, start=start, end=str(days[-3]), quote_end=end)
    lab = load_ruler('causal', years=period.years)
    lab = lab.loc[lab['date'].between(start, end)]
    prior = bridge['windows'][window]
    models = {}
    keys = None
    for seed in (7, 27):
        for arm in ('gbdt', 'joint', 'rank'):
            name = f'{arm}_s{seed}'
            if arm == 'gbdt':
                src, col = reference, 'rank'
            else:
                item = sc[f'{window}/{name}']
                src, col = run / 'scores' / Path(item['file']).name, 'score'
                assert file_sha(src) == item['sha256']
            model = read_score_table(development_path(src), period, score_column=col, seed=seed)
            d = model.scores.sort_values(['date', 'code'], ignore_index=True)
            if keys is None:
                keys = d[['date', 'code']]
            else:
                pd.testing.assert_frame_equal(keys, d[['date', 'code']])
            scores = d.loc[d['date'].le(days[-3])]
            r1, _ = fixed_holding_daily(scores, returns, buy_cost=cfg.BUY_COST, sell_cost=cfg.SELL_COST)
            event = eval_causal_candidates(lab, d.rename(columns={'score': 'rank'}), reps=200)
            ic = d.merge(returns, on=['date', 'code'], validate='one_to_one').dropna(subset='r1')
            ic = ic.groupby('date').apply(lambda g: g.score.rank().corr(g.r1.rank()), include_groups=False).mean()
            p = prior[name]
            models[name] = {'r1_days': r1['date'].nunique(), 'r1_gross': r1['top5_gross'].mean(),
                            'r1_net_low_cost': r1['top5_net'].mean(),
                            'r1_excess': (r1['top5_gross'] - r1['pool_gross']).mean(), 'r1_rank_ic': ic,
                            'event': {k: event[k] for k in ('days', 'pool_net', 'top5_net', 'excess_vs_pool', 'avg_hold')},
                            'tilt_top5_net_pp_per_day': p['tilt_top5']['net']['mean_pp'],
                            'account': {k: p['account'][k] for k in ('net_pnl_pp_initial', 'same_path_gross_pnl_pp_initial', 'cash_fee_pp_initial')}}
    summary[window] = {'candidates': len(keys), 'days': len(days), 'models': models}
    print(window, len(keys), len(days), flush=True)

out = cfg.DATA_DIR / 'experiments/model_diagnostics/stage0_matched_frozen.json'
with out.open('x', encoding='utf-8') as f:
    f.write(json_result({'target': 'same raw R1 and causal event returns for scoring; old fit targets differ',
                         'warning': 'development only; OOF source scores frozen; no model fit or account replay',
                         'bridge_sha256': file_sha(base / 'bridge34/attempt03.json'),
                         'gbdt_score_sha256': ref_manifest['score_sha256'],
                         'nn_score_index_sha256': file_sha(run / 'scores.json'), 'windows': summary}) + '\n')
print(out)
