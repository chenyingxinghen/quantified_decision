"""Rebuild paired metrics and check all sealed inference tables before reporting."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
from core.eval.fold_archive import read_json, file_sha
from core.eval.input_value import paired, path_summary
from scripts.eval.evaluate_input_value import OUT, archive, MASKS, binding


METRICS = ['energy_ic', 'r10_ic', 'excess', 'down_ic']


def validate_year(year):
    daily = pd.read_parquet(OUT/f'daily_{year}.parquet')
    paths = pd.read_parquet(OUT/f'paths_{year}.parquet')
    controls = [arm for arms in archive.ARMS.values() for arm in arms]
    interventions = ['no_market', *MASKS]
    dates = pd.read_parquet(archive.ROOT/'routes'/str(year)/'validation_universe.parquet', columns=['date']).date.astype(str).unique()
    for frame, arms, horizons in [(daily, controls+interventions, {}), (paths, controls, {'h':range(1,11)})]:
        axes = dict(seed=archive.SEEDS, arm=arms, date=dates, **horizons)
        expected = pd.MultiIndex.from_product(axes.values(), names=axes.keys())
        if not frame.year.eq(year).all() or not frame.set_index(list(axes)).index.sort_values().equals(expected.sort_values()):
            raise ValueError(f'incomplete or duplicated records for {year}')
    if not daily.top5.map(lambda s: len(set(s.split('|'))) == 5).all():
        raise ValueError('invalid basket')
    rows, summaries = [], []
    for seed in archive.SEEDS:
        by_arm = dict(tuple(daily[daily.seed.eq(seed)].groupby('arm')))
        for arm in interventions:
            rows.append(dict(year=year, seed=seed, removed=arm, **paired(by_arm['fixed'], by_arm[arm])))
        for arm, frame in paths[paths.seed.eq(seed)].groupby('arm'):
            summaries.append(path_summary(frame).assign(year=year, seed=seed, arm=arm))
    return pd.DataFrame(rows), pd.concat(summaries)


def main():
    manifest = read_json(OUT/'complete.json')
    if not manifest['complete'] or manifest['epoch'] != 8 or any(manifest[k]!=v for k,v in binding().items()):
        raise ValueError('binding changed')
    for name, digest in manifest['outputs'].items():
        if file_sha(OUT/name) != digest:
            raise ValueError(name)
    pairs, paths = [pd.concat(parts) for parts in zip(*(validate_year(y) for y in archive.YEARS))]
    for frame, name, keys in [(pairs,'fixed_minus_mask',['year','seed','removed']),
                              (paths,'path_summary',['year','seed','arm','h'])]:
        saved = pd.read_csv(OUT/f'{name}.csv')
        pd.testing.assert_frame_equal(frame.set_index(keys).sort_index(), saved.set_index(keys).sort_index(), rtol=1e-10, atol=1e-12)
    print(pairs.groupby('removed')[METRICS].mean().join(pairs.groupby('removed').excess_days.agg(['min','max'])).to_string())
    for key in ['year','seed']:
        print(pairs.groupby(['removed',key])[METRICS].mean().to_string())
    full = paths[paths.h.eq(0)].copy()
    for model, baseline in [('full','no_common'), ('market','market_zero'), ('residual','residual_zero'), ('residual','interpolation'), ('full','full_zero')]:
        full[f'{model}_vs_{baseline}'] = full[model]/full[baseline]-1
    print(full.groupby('arm').mean(numeric_only=True).to_string())
    print(full[full.arm.eq('fixed')].to_string(index=False))
    print(paths[paths.arm.eq('fixed')].groupby('h')[['path_ic','shape_ic','residual','interpolation']].mean())


if __name__ == '__main__':
    main()
