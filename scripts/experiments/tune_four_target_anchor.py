"""保留原个股排名作底分，只允许四目标综合预测部分改变入选名次。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config.research import DIAGNOSTIC_SEEDS, KEY
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.four_target_returns import evaluate
from scripts.experiments.fit_four_target_fusion import FIT_END, OUT as SOURCE, ROOT, read_bars

FINE = ROOT/'residual_fine_v1'
OUT = ROOT/'rank_anchor_v1'
WEIGHTS = (.25, .5)


def score_ranks(frame, strength):
    columns = frame[['rank_only', 'additive', 'interaction_component']]
    if not np.isfinite(columns.to_numpy()).all():
        raise ValueError('invalid score components')
    model = frame.additive + strength*frame.interaction_component
    return pd.DataFrame({'native': frame.rank_only, 'fusion': model}).groupby(frame.date, sort=False).rank(
        pct=True, method='average')


def main():
    if (OUT/'summary.json').is_file():
        result = read_json(OUT/'summary.json')
        if any(file_sha(OUT/file) != digest for file, digest in result['files'].items()):
            raise ValueError('anchor result changed')
        print(f'Verified: {OUT / "summary.json"}')
        return
    fine = read_json(FINE/'summary.json')
    if file_sha(FINE/'choice.json') != fine['files']['choice.json']:
        raise ValueError('residual strength changed')
    strength = read_json(FINE/'choice.json')['nonzero_strength']
    source = read_json(SOURCE/'summary.json')
    if file_sha(SOURCE/'protocol.json') != source['files']['protocol.json']:
        raise ValueError('account contract changed')
    contract = read_json(SOURCE/'protocol.json')['execution']
    OUT.mkdir(exist_ok=False)
    write_json(OUT/'protocol.json', {'weights': list(WEIGHTS), 'locked_residual_strength': strength,
               'selection': 'higher mean 2023 H2 net return, ties keep smaller fusion weight',
               'scope': 'adaptive development: design followed observing unanchored 2024 performance',
               'source_sha256': file_sha(SOURCE/'summary.json'), 'choice_sha256': file_sha(FINE/'choice.json'),
               'code_sha256': file_sha(Path(__file__))})
    results = {}
    for year, window in ((2023, 'tune_2023H2'), (2024, 'replay_2024')):
        if year == 2024 and not (OUT/'choice.json').is_file():
            raise ValueError('freeze weight before replay')
        bars = read_bars(year)
        if year == 2023:
            bars = bars.loc[bars.date.gt(FIT_END)]
        days = sorted(bars.date.unique())
        metrics = {str(w): {} for w in WEIGHTS}
        for seed in DIAGNOSTIC_SEEDS:
            path = SOURCE/f's{seed}'/window/'full_scores.parquet'
            if file_sha(path) != source['files'][path.relative_to(SOURCE).as_posix()]:
                raise ValueError('frozen score components changed')
            frame = pd.read_parquet(path)
            ranks = score_ranks(frame, strength)
            for w in WEIGHTS:
                score = (1-w)*ranks.native + w*ranks.fusion
                values, daily, trades = evaluate(bars, days, frame[KEY], score.to_numpy(), contract)
                values['half_returns'] = {str(h): float((1 + d.net_return).prod() - 1) for h, d in
                                          daily.groupby(daily.date.str[5:7].astype(int).gt(6).astype(int)+1)}
                daily.to_parquet(OUT/f'{window}_s{seed}_w{w}_daily.parquet', index=False)
                trades.to_parquet(OUT/f'{window}_s{seed}_w{w}_trades.parquet', index=False)
                metrics[str(w)][str(seed)] = values
        results[window] = metrics
        if year == 2023:
            best = max(WEIGHTS, key=lambda w: (np.mean([v['net_return'] for v in metrics[str(w)].values()]), -w))
            write_json(OUT/'choice.json', {'weight': best, 'tune': metrics})
            print(f'2023 H2 selected fusion weight {best}', flush=True)
    write_json(OUT/'summary.json', {'weight': read_json(OUT/'choice.json')['weight'], 'results': results,
                                   'files': {p.name: file_sha(p) for p in OUT.iterdir() if p.is_file()}})
    print(OUT/'summary.json', flush=True)


if __name__ == '__main__':
    main()
