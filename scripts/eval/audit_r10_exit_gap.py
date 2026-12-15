"""Decompose the sealed four-fold R10 vs ATR model differences on paired signals."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from config import pipeline as cfg
from core.eval.fold_archive import file_sha, read_json, write_json

ROOT = cfg.DATA_DIR/'experiments/dual_alpha/input_value_v1'
OUT = ROOT/'r10_exit_gap_v1'
IDX = ['year', 'seed', 'date']
KEY = ['date', 'code']
REASONS = ['stop_loss', 'take_profit', 'time_stop', 'delist']


def explain_missing(selected, bars, calendar):
    # Mirror the R10 entry and terminal quote tests without reading beyond the fold.
    signal = calendar.get_indexer(selected.date)
    if (signal < 0).any():
        raise ValueError('signal outside calendar')
    why = np.full(len(selected), 'ok', dtype=object)
    for offset, name in [(1, 'entry'), (11, 'end')]:
        when = signal + offset
        late = when >= len(calendar)
        dates = calendar.take(when.clip(max=len(calendar)-1))
        quotes = bars.reindex(pd.MultiIndex.from_arrays([dates, selected.code]))
        prices = quotes[['open', 'close', 'nav']].to_numpy(float)
        cause = np.select([late, quotes.present.isna(), quotes.is_suspended.ne(0).fillna(True),
                           ~np.isfinite(prices).all(axis=1) | (prices <= 0).any(axis=1)],
                          ['cutoff', name+'_absent', name+'_suspended', name+'_price'], default='ok')
        why = np.where(why == 'ok', cause, why)
    np.testing.assert_array_equal(why != 'ok', selected.r_10.isna())
    return why


def load(year, inputs):
    folder = ROOT/'r10_replication_v2'/str(year)
    manifest = read_json(folder/'complete.json')
    if not manifest['complete']:
        raise ValueError(folder)
    inputs[str(folder/'complete.json')] = file_sha(folder/'complete.json')
    for name in ['daily.parquet', 'labels.parquet', 'label_audit.json', 'binding.json']:
        if file_sha(folder/name) != manifest['outputs'][name]:
            raise ValueError(name)
    bind = read_json(folder/'binding.json')['hashes']
    cap = read_json(folder/'label_audit.json')[-1]['path']['quote_cap']
    market, daily = cfg.CLEAN_DIR/'market_daily.parquet', cfg.CLEAN_DIR/f'daily_{year}.parquet'
    for p in [market, daily]:
        inputs[str(p)] = file_sha(p)
        if inputs[str(p)] != bind[str(p)]:
            raise ValueError(p)
    cal = pd.Index(pd.read_parquet(market, columns=['date'], filters=[('date','<=',cap)]).date.sort_values())
    bars = pd.read_parquet(daily, columns=KEY+['is_suspended','open','close','nav'],
                           filters=[('date','<=',cap)]).assign(present=True).set_index(KEY)
    d = pd.read_parquet(folder/'daily.parquet')
    if not d['mode'].eq('live').all() or not d.year.eq(year).all():
        raise ValueError(year)
    labels = pd.read_parquet(folder/'labels.parquet')
    selected = d[IDX+['arm','top5']].assign(code=d.top5.str.split('|')).explode('code')
    selected = selected.merge(labels, on=KEY, how='left', validate='m:1')
    if selected.duplicated(IDX+['arm','code']).any() or selected.reason.isna().any():
        raise ValueError('invalid selections')
    selected['missing'] = explain_missing(selected, bars, cal)
    # Keep all dates in the original grid. Require all five outcomes before comparisons.
    for reason in REASONS:
        mask = selected.reason.eq(reason)
        selected[reason+'_gap'] = (selected.gross - selected.r_10).where(mask, 0.)
        selected[reason+'_net'] = selected.net.where(mask, 0.)
    features = ['gross','net','r_10']+[r+s for r in REASONS for s in ('_gap','_net')]
    g = selected.groupby(IDX+['arm'])
    if not g.size().eq(5).all():
        raise ValueError('incomplete top five')
    stats = g[features].sum(min_count=5)/5
    original = d.set_index(IDX+['arm']).reindex(stats.index)
    for m in ['net','gross']:
        np.testing.assert_allclose(original[m], stats[m], atol=1e-10)
    np.testing.assert_array_equal(original.excess.isna(), stats.r_10.isna())
    stats['excess'] = original.excess
    stats['net_excess'] = original.net_excess
    w = stats.unstack('arm')
    if set(w.columns.levels[1]) != {'A','C','D'} or not g.size().unstack().notna().all().all():
        raise ValueError('unpaired arms')
    masks = pd.DataFrame({'r10_ok':w.r_10.notna().all(axis=1), 'atr_ok':w.net.notna().all(axis=1)})
    return w, masks, selected.join(masks, on=IDX)


def decompose(w, masks):
    rows = []
    for (year, seed), group in w.groupby(level=['year','seed']):
        m = masks.loc[group.index]
        both = m.r10_ok & m.atr_ok
        only = m.atr_ok & ~m.r10_ok
        for pair in ('DA','DC','CA'):
            x = (group.xs(pair[0], level='arm', axis=1)-group.xs(pair[1], level='arm', axis=1))*100
            np.testing.assert_allclose(x.r_10, x.excess, atol=.0001)
            np.testing.assert_allclose(x.net, x.net_excess, atol=1e-8)
            joint = x[both].mean()
            r10 = x.excess[m.r10_ok].mean()
            net = x.net_excess[m.atr_ok].mean()
            path = {r:joint[r+'_gap'] for r in REASONS}
            mix = {r+'_mix':x.loc[m.atr_ok,r+'_net'].mean()-joint[r+'_net'] for r in REASONS}
            fees = joint.net - joint.gross
            np.testing.assert_allclose(joint.r_10 + sum(path.values()) + fees, joint.net, atol=1e-8)
            np.testing.assert_allclose(joint.net + sum(mix.values()), net, atol=1e-8)
            rows.append(dict(year=year, seed=seed, pair=pair, n_r10=m.r10_ok.sum(), n_atr=m.atr_ok.sum(),
                             n_joint=both.sum(), n_only=only.sum(), original=r10, joint_r10=joint.excess,
                             align=joint.excess-r10, path=sum(path.values()), fees=fees, joint_net=joint.net,
                             only_net=x.net[only].mean(), mix=net-joint.net, final=net, **path, **mix))
    return pd.DataFrame(rows)


def sensitivity(selected):
    # Only for attribution. The archive values delistings at half the last mark.
    rows = selected.loc[selected.atr_ok].copy()
    gone = rows.reason.eq('delist')
    rows['delisted_code'] = rows.code.where(gone)
    rows['missing_r10'] = rows.r_10.isna()
    rows['net_full_mark'] = rows.net + (1 + rows.net).where(gone, 0.)
    rows['deep'] = rows.net.le(-.1)
    rows['deep_full_mark'] = rows.net_full_mark.le(-.1)
    rows['missing_part'] = rows.net.where(rows.missing_r10, 0.)
    rows['observed_part'] = rows.net.where(~rows.missing_r10, 0.)
    detail = rows.groupby(['year','seed','arm'])[['net','net_full_mark','deep','deep_full_mark',
                                                 'missing_r10','missing_part','observed_part']].mean()
    counts = rows.groupby(['year','arm']).delisted_code.agg(['count','nunique'])
    return detail.reset_index(), counts.reset_index()


def main():
    inputs = {str(Path(__file__)):file_sha(Path(__file__))}
    parts = [load(year, inputs) for year in (2012,2016,2020,2022)]
    w, masks, selected = [pd.concat(x) for x in zip(*parts)]
    detail = decompose(w, masks)
    summary = detail.drop(columns=['year','seed']).groupby('pair').mean()
    extra = selected.loc[selected.atr_ok & ~selected.r10_ok].copy()
    extra['deep'] = extra.net.le(-.1)
    groups = extra.groupby(['year','arm','missing','reason'])
    missing = groups.agg(positions=('code','size'), codes=('code','nunique'),
                         net=('net','mean'), deep=('deep','mean')).reset_index()
    OUT.mkdir(exist_ok=True)
    stress, counts = sensitivity(selected)
    tables = {'detail':detail,'summary':summary.reset_index(),'missing':missing,
              'sensitivity':stress,'delist_positions':counts}
    for name, frame in tables.items():
        frame.to_csv(OUT/f'{name}.csv', index=False)
    write_json(OUT/'complete.json', dict(complete=True, inputs=inputs,
               outputs={k+'.csv':file_sha(OUT/(k+'.csv')) for k in tables}))
    print(summary.round(6).T.to_string())
    print(detail.query('pair=="DA"').drop(columns=['seed','pair']).groupby('year').mean().round(5).T.to_string())
    print(missing.query('year>=2020 and arm=="D" and missing!="ok"').to_string(index=False))
    print(extra.groupby(['year','arm'])[['net','deep']].mean().round(5))


if __name__ == '__main__':
    main()
