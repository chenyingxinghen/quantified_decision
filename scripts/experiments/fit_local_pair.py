"""只用已归档的四路开发分数；近邻监督与同样名次约束下的旧残差对照。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS, KEY, TOP_K
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.four_target_returns import evaluate
from core.models.local_pair import L2, MAX_ITER, bounded_score, fit_pair_model, pair_signal, positions
from scripts.experiments.fit_four_target_fusion import FIT_END, ROOT, read_bars, training_target

SOURCE = ROOT/'calibration_residual_v1'
READOUT = ROOT/'readout_v1'
OUT = ROOT/'local_pair_v1'
ARMS = ('rank_only', 'local_pair', 'old_bounded')


def choose(tune):
    means = {}
    for arm in ('rank_only', 'local_pair'):
        if set(tune[arm]) != {str(s) for s in DIAGNOSTIC_SEEDS}:
            raise ValueError('selection requires both registered seed accounts')
        returns = np.array([v['net_return'] for v in tune[arm].values()], dtype=float)
        if not np.isfinite(returns).all():
            raise ValueError('nonfinite tuning return')
        means[arm] = float(returns.mean())
    return {'selected': 'local_pair' if means['local_pair'] > means['rank_only'] else 'rank_only',
            'tune_net_means': means}


def head_stats(pos, new_pos, dates):
    keep = new_pos <= TOP_K
    head = pd.DataFrame({'date': np.asarray(dates)[keep], 'prior': pos[keep]})
    retained = head.prior.le(TOP_K)
    by_day = retained.groupby(head.date, sort=False).sum()
    return {'n_selected': len(head), 'retained_fraction': float(retained.mean()),
            'unchanged_set_days': int(by_day.eq(TOP_K).sum()), 'disjoint_days': int(by_day.eq(0).sum()),
            'original_rank_median': float(head.prior.median()), 'original_rank_p90': float(head.prior.quantile(.9)),
            'original_rank_max': int(head.prior.max())}


def paired_excess(daily, native):
    if not daily.date.equals(native.date) or not np.allclose(daily.pool_r10, native.pool_r10, equal_nan=True):
        raise ValueError('technical returns do not use the same calendar and candidate pool')
    delta = daily.top5_excess - native.top5_excess
    return {name: {'days': int(values.count()), 'mean_delta': float(values.mean()) if values.notna().any() else None}
            for name, mask in [('pool_up', native.pool_r10.gt(0)), ('pool_nonup', native.pool_r10.le(0))]
            for values in [delta[mask]]}


def checked(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f'archive binding changed: {path}')
    return path


def archive_file(folder, manifest, name):
    return checked(folder/name, manifest['files'][name])


def signals(year, seed, prior, source_hashes):
    cache = ROOT/'native_v1'/f'{year}_s{seed}'
    stamp = read_json(checked(cache/'complete.json', prior['native_bindings'][f'{year}_s{seed}']))
    if ((stamp['native']['year'], stamp['native']['seed']) != (year, seed)
            or stamp['builder_sha256'] != source_hashes['core/data/four_target_scores.py']):
        raise ValueError('native predictions do not match the sealed builder or window')
    return pd.read_parquet(checked(cache/'signals.parquet', stamp['score_sha256']))


def replay(folder, window, frame, subset, model, seed, old, execution):
    days = sorted(subset.date.unique())
    if sorted(frame.date.unique()) != days:
        raise ValueError('incomplete signal calendar')
    keys = frame[KEY].reset_index(drop=True)
    archived = pd.read_parquet(archive_file(SOURCE, old, f's{seed}/{window}/scores.parquet'),
                               columns=[*KEY, 'rank_only', 'calibrated', 'residual'])
    native = frame['rank'].to_numpy()
    if not keys.equals(archived[KEY]) or not np.array_equal(native, archived.rank_only):
        raise ValueError('old residual and native keys/scores do not align')
    pos = positions(keys, native)
    signal = pair_signal(frame, model)
    scores = {'rank_only': native, 'local_pair': bounded_score(frame.date, pos, signal),
              'old_bounded': bounded_score(frame.date, pos, archived.residual)}
    folder.mkdir()
    keys.assign(native_position=pos, pair_context=signal, **scores).to_parquet(folder/'scores.parquet', index=False)
    result = {}
    for name, score in scores.items():
        metrics, daily, trades = evaluate(subset, days, keys, score, execution)
        if name == 'rank_only':
            if metrics != old['results'][window]['0.0'][str(seed)]:
                raise ValueError('original account failed to reproduce')
            native_daily = daily
        p = pos if name == 'rank_only' else positions(keys, score)
        stats = head_stats(pos, p, frame.date)
        if stats['original_rank_max'] >= 2*TOP_K:
            raise ValueError('local correction exceeded its rank bound')
        result[name] = {**metrics, 'head': stats, 'market_split': paired_excess(daily, native_daily)}
        daily.to_parquet(folder/f'{name}_daily.parquet', index=False)
        trades.to_parquet(folder/f'{name}_trades.parquet', index=False)
    if window == 'tune_2023H2':
        old_score = (archived.calibrated + .125*archived.residual).to_numpy()
        write_json(folder/'prior_head.json', head_stats(pos, positions(keys, old_score), frame.date))
    print(window, seed, {k: round(100*v['net_return'], 3) for k, v in result.items()}, flush=True)
    return result


def verify():
    summary = read_json(OUT/'summary.json')
    for name, digest in summary['files'].items():
        checked(OUT/name, digest)
    for name, digest in read_json(OUT/'protocol.json')['source_sha256'].items():
        checked(cfg.ROOT/name, digest)
    if read_json(OUT/'choice.json')['selected'] != summary['selected']:
        raise ValueError('frozen choice changed')
    print(f'Verified {len(summary["files"])} experiment files: {OUT / "summary.json"}', flush=True)


def run():
    if (OUT/'summary.json').is_file():
        verify()
        return
    old = read_json(SOURCE/'summary.json')
    first = read_json(READOUT/'summary.json')
    original = read_json(archive_file(READOUT, first, 'protocol.json'))
    source = {name: digest for name, digest in original['source_sha256'].items() if not name.startswith('data/')}
    for name, digest in source.items():
        checked(cfg.ROOT/name, digest)
    for path in [Path(__file__).resolve(), cfg.ROOT/'core/models/local_pair.py', cfg.ROOT/'config/research.py',
                 SOURCE/'summary.json', READOUT/'summary.json', READOUT/'protocol.json']:
        source[path.relative_to(cfg.ROOT).as_posix()] = file_sha(path)
    execution = original['execution']
    if execution != read_json(archive_file(SOURCE, old, 'protocol.json'))['execution']:
        raise ValueError('different execution contracts')
    OUT.mkdir(exist_ok=False)
    write_json(OUT/'protocol.json', {'fit_end': FIT_END, 'seeds': list(DIAGNOSTIC_SEEDS), 'arms': list(ARMS),
        'target': 'within-day mature R10 preference; quote cutoff June 30, drop missing endpoints and ties',
        'pairs': 'full native ordinal r to r+1 and r+max(1,r//2), unique, within day, inverse-r then day equal',
        'fit': 'logistic on context differences and log2 rank gap; no intercept; zero init', 'l2': L2, 'max_iter': MAX_ITER,
        'score': '-log2(native position) + same-day centered midpoint rank of context (or archived residual)',
        'select': '2023H2 mean seed net return of local_pair vs rank_only only; ties keep native',
        'replay': 'frozen weights and choice before 2024; all predeclared arms; no reselection',
        'scope': 'adaptive development, upstream reused development years', 'execution': execution, 'source_sha256': source})
    results, models, quotes, native_bindings = {}, {}, {}, {}
    for year, window in [(2023, 'tune_2023H2'), (2024, 'replay_2024')]:
        if year == 2024:
            choice = read_json(OUT/'choice.json')
            if choice['model_sha256'] != models or choice['selected'] != choose(results['tune_2023H2'])['selected']:
                raise ValueError('missing or changed pre-replay choice')
        quote_name = f'data/clean/daily_{year}.parquet'
        quotes[quote_name] = original['source_sha256'][quote_name]
        checked(cfg.CLEAN_DIR/f'daily_{year}.parquet', quotes[quote_name])
        bars = read_bars(year)
        subset = bars.loc[bars.date.gt(FIT_END)] if year == 2023 else bars
        results[window] = {arm: {} for arm in ARMS}
        for seed in DIAGNOSTIC_SEEDS:
            name = str(seed)
            frame = signals(year, seed, old, source)
            binding = old['native_bindings'][f'{year}_s{seed}']
            native_bindings[f'{year}_s{seed}'] = binding
            folder = OUT/f's{seed}'
            if year == 2023:
                train = frame.loc[frame.date.le(FIT_END)]
                target = training_target(train[KEY], bars, FIT_END)
                model = fit_pair_model(train, target)
                folder.mkdir()
                write_json(folder/'model.json', {**model, 'fit_start': str(train.date.min()), 'quote_end': FIT_END,
                                                 'native_sha256': binding})
                models[name] = file_sha(folder/'model.json')
                print('Fit', seed, model['pairs'], 'pairs through', model['last_pair_day'], flush=True)
                frame = frame.loc[frame.date.gt(FIT_END)]
                del train, target
            model = read_json(checked(folder/'model.json', models[name]))
            values = replay(folder/window, window, frame.reset_index(drop=True), subset, model, seed, old, execution)
            for arm, metric in values.items():
                results[window][arm][name] = metric
        if year == 2023:
            write_json(OUT/'choice.json', {**choose(results[window]), 'model_sha256': models})
            print('Frozen', read_json(OUT/'choice.json')['selected'], flush=True)
    files = {p.relative_to(OUT).as_posix(): file_sha(p) for p in OUT.rglob('*') if p.is_file()}
    write_json(OUT/'summary.json', {'selected': choice['selected'], 'results': results, 'native_bindings': native_bindings,
                                    'quote_sha256': quotes, 'files': files})
    verify()


if __name__ == '__main__':
    pa.set_cpu_count(4)
    pa.set_io_thread_count(2)
    with threadpool_limits(limits=3, user_api='blas'):
        run()
