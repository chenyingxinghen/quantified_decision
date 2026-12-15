"""Paired evaluation of rank targets. Pick first, require five labels per outcome."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from core.eval.fold_archive import file_sha, read_json, write_json
from scripts.eval import replay_atr_rank as replay

OUT = replay.OUT.parent / 'atr_rank_paired_v1'
KEY = ['date', 'code']
REASONS = ('stop_loss', 'take_profit', 'time_stop', 'delist')


def score(frame, labels, pool):
    chosen = frame[['date', 'top5']].assign(code=frame.top5.str.split('|')).explode('code')
    if chosen.duplicated(KEY).any() or not chosen.groupby('date').size().eq(5).all():
        raise ValueError('invalid top5')
    rows = labels.loc[pd.MultiIndex.from_frame(chosen[KEY])].reset_index()
    rows['blocked'] = rows.blocked_days.gt(0)
    rows['downside'] = rows.net.clip(upper=0)
    rows['loss10'] = rows.net.le(-.10)
    for reason in REASONS:
        rows[reason] = rows.reason.eq(reason)
        rows[reason+'_pnl'] = rows.net.where(rows[reason], 0.)
    rows['time_win'] = rows.time_stop & rows.net.gt(0)
    rows['time_loss'] = rows.time_stop & rows.net.lt(0)
    group = rows.groupby('date')
    outcome = ['net', 'gross', 'hold', 'downside', 'loss10', 'time_win', 'time_loss',
               *REASONS, *(s+'_pnl' for s in REASONS)]
    exit_means = group[outcome].mean()
    exit_means.loc[group.net.count() != 5] = np.nan
    np.testing.assert_allclose(exit_means[[s+'_pnl' for s in REASONS]].sum(axis=1, min_count=4),
                               exit_means.net, atol=1e-10)
    daily = frame.set_index('date').join(exit_means).join(group[['filled', 'blocked']].mean())
    daily['net_excess'] = daily.net - pool.net
    daily['gross_excess'] = daily.gross - pool.gross
    daily['coverage'] = daily.net.notna()
    daily['down_ic'] = daily.r10_ic.where(daily.market10 < 0)
    daily['joint_net'] = daily.net_excess.where(daily.excess.notna())
    np.testing.assert_allclose((group.r_10.sum(min_count=5)/5-pool.r_10).reindex(daily.index),
                               daily.excess, atol=1e-6)
    return daily.reset_index()


def paired(group, names):
    metrics = group.select_dtypes(include=['number', 'bool']).columns.difference(['seed','year','market10'])
    table = group.pivot(index='date', columns='arm', values=list(metrics))
    result = []
    for metric in metrics:
        valid = table[metric][names].dropna().astype(float)
        if valid.empty:
            raise ValueError(metric)
        result.append(dict(metric=metric, days=len(valid), **valid.mean().to_dict()))
    return result


def main():
    source = replay.OUT/'daily.parquet'
    inputs = {str(p):file_sha(p) for p in (Path(__file__), replay.OUT/'complete.json',
              replay.train.OUT/'complete.json', replay.screen.OUT/'complete.json')}
    manifest = read_json(replay.OUT/'complete.json')
    if not manifest['complete'] or file_sha(source) != manifest['outputs'][source.name]:
        raise ValueError(source)
    for path, digest in manifest['inputs'].items():
        if file_sha(Path(path)) != digest:
            raise ValueError(path)
    raw = pd.read_parquet(source)
    archive = pd.read_parquet(replay.train.OUT/'daily.parquet')
    frames = []
    for year, fold in raw.groupby('year'):
        path = replay.screen.OUT/f'labels_{year}.parquet'
        if file_sha(path) != read_json(path.parent/'complete.json')['outputs'][path.name]:
            raise ValueError(path)
        labels = pd.read_parquet(path).set_index(KEY, verify_integrity=True)
        pool = labels.groupby(level='date')[['net','gross','r_10']].mean()
        for (seed, objective, mode), frame in fold.groupby(['seed','objective','mode']):
            d = score(frame, labels, pool)
            if mode == 'live':
                original = archive.loc[archive.year.eq(year) & archive.seed.eq(seed) & archive.objective.eq(objective)]
                for col in ['date','top5','net_excess','excess']:
                    pd.testing.assert_series_equal(d[col], original[col].reset_index(drop=True), check_dtype=False)
            frames.append(d.assign(arm=objective+'_'+mode))
    daily = pd.concat(frames, ignore_index=True)
    live = [s+'_live' for s in replay.train.ARMS]
    both = live + [s+'_off' for s in replay.train.ARMS]
    summaries = []
    for (year,seed), group in daily.groupby(['year','seed']):
        for scope, names in [('live', live), ('both', both)]:
            summaries.extend(dict(year=year, seed=seed, scope=scope, **row) for row in paired(group, names))
    detail = pd.DataFrame(summaries)
    overall = detail.groupby(['scope','metric'])[both].mean()
    OUT.mkdir()
    daily.to_parquet(OUT/'daily.parquet', index=False)
    detail.to_csv(OUT/'detail.csv', index=False)
    overall.to_csv(OUT/'overall.csv')
    print(overall.to_string())
    print(detail.loc[detail.metric.eq('net_excess')].to_string(index=False))
    write_json(OUT/'complete.json', dict(complete=True, inputs=inputs,
               outputs={p.name:file_sha(p) for p in OUT.iterdir()}))


if __name__ == '__main__':
    main()
