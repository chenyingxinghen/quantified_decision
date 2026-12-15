"""只读封存分数，在开发调参窗补两档较弱的交互。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config.research import DIAGNOSTIC_SEEDS, KEY
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.four_target_returns import evaluate
from scripts.experiments.fit_four_target_fusion import FIT_END, NAMES, OUT as SOURCE, ROOT, read_bars

OUT = ROOT/'residual_fine_v1'
GRID = {**NAMES, .125: 'eighth', .25: 'quarter'}


def cached_replay(year, strengths, contract, files):
    window = 'tune_2023H2' if year == 2023 else 'replay_2024'
    bars = read_bars(year)
    if year == 2023:
        bars = bars.loc[bars.date.gt(FIT_END)]
    days = sorted(bars.date.unique())
    metrics = {GRID[k]: {} for k in strengths}
    for seed in DIAGNOSTIC_SEEDS:
        path = SOURCE/f's{seed}'/window/'full_scores.parquet'
        if file_sha(path) != files[path.relative_to(SOURCE).as_posix()]:
            raise ValueError('cached readout scores changed')
        frame = pd.read_parquet(path, columns=[*KEY, 'additive', 'interaction_component'])
        for strength in strengths:
            arm = GRID[strength]
            score = frame.additive.to_numpy() + strength * frame.interaction_component.to_numpy()
            stats, daily, trades = evaluate(bars, days, frame[KEY], score, contract)
            stats['half_returns'] = {str(h): float(np.prod(1 + d.net_return) - 1)
                                     for h, d in daily.groupby(daily.date.str[5:7].astype(int).gt(6).astype(int)+1)}
            metrics[arm][str(seed)] = stats
            base = OUT/f'{window}_s{seed}_{arm}'
            daily.to_parquet(base.with_suffix('.daily.parquet'), index=False)
            trades.to_parquet(base.with_suffix('.trades.parquet'), index=False)
    return metrics


def main():
    if (OUT/'summary.json').is_file():
        complete = read_json(OUT/'summary.json')
        if any(file_sha(OUT/p) != digest for p, digest in complete['files'].items()):
            raise ValueError('cached fine tuning result changed')
        print(f'Verified: {OUT / "summary.json"}')
        return
    protocol = read_json(SOURCE/'protocol.json')
    files = read_json(SOURCE/'summary.json')['files']
    if file_sha(SOURCE/'choice.json') != files['choice.json'] or file_sha(SOURCE/'protocol.json') != files['protocol.json']:
        raise ValueError('source choice or contract changed')
    OUT.mkdir(exist_ok=False)
    write_json(OUT/'protocol.json', {'additional_strengths': [.125, .25], 'training': False,
               'selection': 'highest mean 2023 H2 account net return over both seeds; retain best nonzero separately',
               'scope': 'adaptive development tuning; do not choose strength on 2024',
               'source_summary_sha256': file_sha(SOURCE/'summary.json'), 'code_sha256': file_sha(Path(__file__))})
    tune = read_json(SOURCE/'choice.json')['tune'] | cached_replay(2023, (.125, .25), protocol['execution'], files)
    def key(k):
        return (sum(tune[GRID[k]][str(s)]['net_return'] for s in DIAGNOSTIC_SEEDS)/len(DIAGNOSTIC_SEEDS), -k)
    best = max(GRID, key=key)
    challenger = max((k for k in GRID if k > 0), key=key)
    choice = {'best': GRID[best], 'best_nonzero': GRID[challenger], 'strength': best,
              'nonzero_strength': challenger, 'tune': tune}
    write_json(OUT/'choice.json', choice)
    print(f'Frozen on 2023 H2: best={best}, best nonzero={challenger}', flush=True)
    old = read_json(SOURCE/'summary.json')['results']['replay_2024']
    replay = {k: old[k] for k in {'rank_only', 'additive', GRID[best], GRID[challenger]} if k in old}
    new = sorted({k for k in (best, challenger) if k not in NAMES})
    if new:
        replay.update(cached_replay(2024, new, protocol['execution'], files))
    write_json(OUT/'summary.json', {'best': GRID[best], 'best_nonzero': GRID[challenger], 'tune': tune,
                                   'replay': replay, 'files': {p.name: file_sha(p) for p in OUT.iterdir() if p.is_file()}})
    print(OUT/'summary.json', flush=True)


if __name__ == '__main__':
    main()
