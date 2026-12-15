"""Read-only R10 Top5 attribution. Keep historical and retrained weights separate."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg
from core.eval.fold_archive import file_sha, read_json
from core.labels.atr_exit import KEY, adjusted_prices

ROOT = cfg.DATA_DIR / 'experiments/dual_alpha/input_value_v1'
AUDIT = ROOT / 'r10_retrained_audit_v1'
TRAIN = ROOT / 'r10_settled_v1/A_C_D_K20_K20H5'
INDEX = ['year', 'seed', 'date']
PRIOR = ROOT / 'r10_settled_audit_v1'


def verify(path, digest):
    if file_sha(path) != digest:
        raise ValueError(f'Changed input: {path}')


def load_labels(meta, prior):
    labels = []
    for year in (2020, 2022):
        fold = TRAIN / str(year)
        verify(fold / 'complete.json', meta['inputs'][str(fold / 'complete.json')])
        archive = read_json(fold / 'complete.json')
        for name in ('binding.json', 'labels.parquet'):
            verify(fold / name, archive['outputs'][name])
        hashes = read_json(fold / 'binding.json')['hashes']
        labels.append(pd.read_parquet(fold / 'labels.parquet', columns=KEY + ['r_10', 'r10_reason']))
    verify(cfg.ROOT / 'core/labels/atr_exit.py', hashes[str(cfg.ROOT / 'core/labels/atr_exit.py')])
    # For earlier folds the settlement audit saved only non-scheduled outcomes.
    for year in (2012, 2014, 2016, 2018):
        base = 'r10_replication_v2' if year in (2012, 2016) else 'r10_head_v1'
        fold = ROOT / base / str(year)
        verify(fold / 'complete.json', prior['inputs'][str(fold / 'complete.json')])
        archive = read_json(fold / 'complete.json')
        verify(fold / 'labels.parquet', archive['outputs']['labels.parquet'])
        changed = f'changes_{year}.parquet'
        verify(PRIOR / changed, prior['outputs'][changed])
        old = pd.read_parquet(fold / 'labels.parquet', columns=KEY + ['r_10'])
        delta = pd.read_parquet(PRIOR / changed, columns=KEY + ['r_10', 'r10_reason'])
        joined = old.merge(delta, on=KEY, how='left', validate='1:1', suffixes=('', '_new'))
        missing = joined.r_10.isna()
        if missing.sum() != len(delta) or not missing.equals(joined.r10_reason.notna()):
            raise ValueError('Mismatched settlement keys')
        joined['r_10'] = joined.r_10.fillna(joined.pop('r_10_new'))
        joined['r10_reason'] = joined.r10_reason.fillna('scheduled')
        labels.append(joined)
    frames = []
    for year in range(2009, 2023):
        path = cfg.CLEAN_DIR / f'daily_{year}.parquet'
        verify(path, hashes[str(path)])
        frames.append(pd.read_parquet(path, columns=KEY + ['open', 'close', 'high', 'low', 'preclose']))
    bars = pd.concat(frames, ignore_index=True).sort_values(['code', 'date'], ignore_index=True)
    _, close, atr = adjusted_prices(bars)
    bars['vol'] = np.divide(atr, close, out=np.full_like(atr, np.nan), where=close > 0)
    return pd.concat(labels, ignore_index=True).merge(bars[KEY + ['vol']], on=KEY, how='left', validate='1:1')


def diagnose(daily, lab, arms):
    # Bin on all signal-day candidates before checking availability of future outcomes.
    pct = lab.groupby('date').vol.rank(method='average', pct=True)
    lab['bin'] = np.ceil((10 * pct).round(10))
    lab['pct'] = np.ceil((100 * pct).round(10))
    lab['delist'] = lab.r10_reason.eq('delisted')
    lab['gain'] = lab.r_10.ge(.10).where(lab.r_10.notna()).astype(float)
    lab['loss'] = (lab.r_10.le(-.10) & ~lab.delist).where(lab.r_10.notna()).astype(float)
    metrics = ['r_10', 'gain', 'loss']
    excess = lab[metrics] - lab.groupby(['date', 'bin'])[metrics].transform('mean')
    lab = lab.join(excess.add_prefix('adj_'))
    fine = lab[metrics] - lab.groupby(['date', 'pct'])[metrics].transform('mean')
    lab = lab.join(fine.add_prefix('fine_'))
    lab['pool'] = lab.groupby('date').r_10.transform('mean')
    daily = daily[daily.arm.isin(arms)].copy()
    grid = daily.pivot(index=INDEX, columns='arm', values='excess')[arms]
    picks = daily.assign(code=daily.top5.str.split('|')).explode('code').merge(lab, on=KEY, how='left', validate='m:1')
    if picks.r10_reason.isna().any() or len(picks) != len(daily) * 5:
        raise ValueError('Missing archived picks')
    if picks.duplicated(INDEX + ['arm', 'code']).any() or not picks.groupby(INDEX + ['arm']).size().eq(5).all():
        raise ValueError('Invalid Top5')
    pnl = (picks.r_10 - picks.pool).groupby([picks[k] for k in INDEX + ['arm']])
    replay = pnl.mean().where(pnl.count().eq(5)).unstack('arm')
    np.testing.assert_allclose(replay[arms], grid, atol=1e-6, equal_nan=True)
    print('All original slots by settlement reason')
    print(pd.crosstab(picks.arm, picks.r10_reason).to_string())
    target = arms[-1]
    for control in arms[:-1]:
        pair = [control, target]
        common = grid[pair].dropna()
        p = picks[picks.arm.isin(pair)].merge(common.reset_index()[INDEX], on=INDEX, validate='m:1')
        if len(p) != len(common)*10 or not p.r_10.notna().all():
            raise ValueError('Incomplete paired picks')
        p['other'] = p.r_10.where(~p.delist, 0.)
        p['charge'] = -.5 * p.delist
        print(f'{target} vs {control}, paired seed-days {len(common)}')
        cols = ['r_10', 'charge', 'other', 'vol', 'gain', 'loss', 'adj_r_10', 'adj_gain', 'adj_loss']
        cols.extend(['fine_r_10', 'fine_gain', 'fine_loss'])
        if p[cols].isna().any().any():
            raise ValueError('Missing bin or outcome')
        by_group = p.groupby(['year', 'seed', 'arm'])[cols].mean() * 100
        diff = by_group.xs(target, level='arm') - by_group.xs(control, level='arm')
        np.testing.assert_allclose(diff.r_10, (common[target] - common[control]).groupby(level=['year', 'seed']).mean()*100, atol=1e-5)
        np.testing.assert_allclose(diff.charge + diff.other, diff.r_10)
        print(by_group.groupby(level='arm').mean().round(5).to_string())
        print(diff.assign(n=common.groupby(level=['year', 'seed']).size()).round(5).to_string())
        print('Mean delta in pp', diff.mean().round(5).to_dict())
        events = p[p.delist]
        counts = events.groupby(['code', 'arm']).size().unstack(fill_value=0).reindex(columns=pair, fill_value=0)
        print('Delist slots', counts.sum().to_dict(), 'codes', counts.gt(0).sum().to_dict())
        extra = (counts[target] - counts[control]).sort_values(ascending=False)
        print('Largest excess delist counts per code', extra.head(5).tolist(), 'total', extra.sum())
        # Sensitivity of the contribution to repeated picks. Keep dates and denominators fixed.
        den = p.groupby(['year', 'seed', 'arm']).size()
        per_code = events.groupby(['year', 'seed', 'arm', 'code']).size().unstack(fill_value=0)
        rates = per_code.reindex(den.index, fill_value=0).div(den, axis=0)
        charge = -50 * (rates.xs(target, level='arm') - rates.xs(control, level='arm')).mean()
        np.testing.assert_allclose(charge.sum(), diff.charge.mean(), atol=1e-8)
        sensitivity = diff.r_10.mean() - charge
        print('Gap omitting one code delisting contribution at a time', sensitivity.min(), sensitivity.max())
        print('Highest decile share and delist counts by decile')
        print(p.assign(high=p.bin.eq(10)).groupby('arm').high.mean().round(5).to_dict())
        print(pd.crosstab(events.arm, events.bin).to_string())
        p['band'] = pd.cut(p.pct, [0, 90, 99, 100])
        print(p.groupby(['arm', 'band'], observed=True).agg(
            positions=('code','size'), delisted=('delist','sum'), gains=('gain','sum'),
            other_losses=('loss','sum'), r10=('r_10','mean')).to_string())
        contrib = p.groupby(['year','seed','arm','band'], observed=True).r_10.sum().unstack(fill_value=0)
        contrib = contrib.div(den, axis=0) * 100
        gap = contrib.xs(target, level='arm') - contrib.xs(control, level='arm')
        np.testing.assert_allclose(gap.sum(axis=1), diff.r_10)
        print('Band contributions to gap in pp')
        print(gap.round(5).to_string(), gap.mean().round(5))
        print('Annual gap and contribution from top percentile')
        print(pd.concat([diff.r_10, gap[pd.Interval(99, 100)]], axis=1).groupby(level='year').mean().round(5))


if __name__ == '__main__':
    meta = read_json(AUDIT / 'complete.json')
    verify(AUDIT / 'daily.parquet', meta['outputs']['daily.parquet'])
    verify(PRIOR / 'complete.json', meta['inputs'][str(PRIOR / 'complete.json')])
    prior = read_json(PRIOR / 'complete.json')
    verify(PRIOR / 'daily.parquet', prior['outputs']['daily.parquet'])
    labels = load_labels(meta, prior)
    for folder, years, arms in [
        (AUDIT, [2020, 2022], ['A', 'K20', 'K20H5']),
        (PRIOR, [2012, 2016], ['A', 'D']),
        (PRIOR, [2014, 2018], ['K20', 'K20H5']),
    ]:
        print(folder.name, years)
        daily = pd.read_parquet(folder / 'daily.parquet', filters=[('year', 'in', years)])
        diagnose(daily, labels[labels.date.isin(daily.date)].copy(), arms)
