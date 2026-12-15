"""Paired and common-day audit for fixed-vs-mixed market context."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.experiments import train_context10 as trial
from scripts.experiments import train_mixed_loss10 as exp

base = trial.base
OUT = exp.OUT / 'audit'
METRICS = ('energy_ic', 'r10_ic', 'excess')


def audit(year, seed):
    refdir, newdir = trial.OUT / str(year), exp.OUT / str(year)
    frames = {
        'mse_on': pd.read_parquet(refdir / f'live_s{seed}.parquet').set_index('date'),
        'mse_off': pd.read_parquet(refdir / f'infer_off_s{seed}.parquet').set_index('date'),
        'mixed_on': pd.read_parquet(newdir / f'live_s{seed}.parquet').set_index('date'),
        'mixed_off': pd.read_parquet(newdir / f'infer_off_s{seed}.parquet').set_index('date'),
    }
    if len({len(f) for f in frames.values()}) != 1 or not all(f.index.equals(frames['mse_on'].index) for f in frames.values()):
        raise ValueError('daily universe mismatch')
    # Require common observations for every arm for each primary endpoint independently.
    rows, paired_rows = [], []
    comparisons = ('mixed_on_minus_mse_on', 'mixed_off_minus_mse_off',
                   'mse_on_minus_mse_off', 'mixed_on_minus_mixed_off')
    sides = {name: (name.split('_minus_')[0], name.split('_minus_')[1]) for name in comparisons}
    for metric in METRICS:
        wide = pd.concat({k: f[metric] for k, f in frames.items()}, axis=1)
        if metric == 'excess':
            wide = wide.join(frames['mse_on']['market10'].rename('market10'))
        c = wide.dropna(subset=list(frames))
        deltas = {}
        for name, (left, right) in sides.items():
            deltas[name] = c[left] - c[right]
        deltas['market_context_difference_in_differences'] = deltas['mixed_on_minus_mixed_off'] - deltas['mse_on_minus_mse_off']
        for name, delta in deltas.items():
            rows.append(dict(year=year, seed=seed, metric=metric, comparison=name,
                             n_days=len(c), mean=delta.mean(), median=delta.median(),
                             positive_days=int((delta > 0).sum())))
        for left, right in [('mixed_on', 'mse_on'), ('mixed_off', 'mse_off'),
                            ('mse_on', 'mse_off'), ('mixed_on', 'mixed_off')]:
            a, b = frames[left][metric], frames[right][metric]
            valid = a.notna() & b.notna()
            delta = a[valid] - b[valid]
            paired_rows.append(dict(year=year, seed=seed, metric=metric,
                                    comparison=f'{left}_minus_{right}', n_days=int(valid.sum()),
                                    mean=delta.mean(), median=delta.median()))
    # Ex-post down-market R10 IC diagnostic on common R10-valid days only.
    wide = pd.concat({k: f['r10_ic'] for k, f in frames.items()}, axis=1)
    wide = wide.join(frames['mse_on']['market10'].rename('market10'))
    down = wide.loc[wide.market10 < 0].dropna(subset=list(frames))
    deltas = {name: down[left] - down[right] for name, (left, right) in sides.items()}
    deltas['market_context_difference_in_differences'] = deltas['mixed_on_minus_mixed_off'] - deltas['mse_on_minus_mse_off']
    for name, delta in deltas.items():
        rows.append(dict(year=year, seed=seed, metric='down_r10_ic', comparison=name,
                         n_days=len(down), mean=delta.mean(), median=delta.median(),
                         positive_days=int((delta > 0).sum())))
    for left, right in [('mixed_on', 'mse_on'), ('mixed_off', 'mse_off'),
                        ('mse_on', 'mse_off'), ('mixed_on', 'mixed_off')]:
        a, b = frames[left]['r10_ic'], frames[right]['r10_ic']
        valid = (a.notna() & b.notna() & (frames['mse_on']['market10'] < 0))
        delta = a[valid] - b[valid]
        paired_rows.append(dict(year=year, seed=seed, metric='down_r10_ic',
                                comparison=f'{left}_minus_{right}', n_days=int(valid.sum()),
                                mean=delta.mean(), median=delta.median()))
    return rows, paired_rows


def main():
    with exclusive_run(base.ev.archive.ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/input_value_v1.lock'):
        manifest = read_json(exp.OUT / 'complete.json')
        if not manifest['complete'] or exp.snapshot() != read_json(exp.OUT / 'binding.json'):
            raise ValueError('training binding incomplete or changed')
        for name, sha in manifest['outputs'].items():
            if file_sha(exp.OUT / name) != sha:
                raise ValueError(name)
        OUT.mkdir(exist_ok=True)
        common_rows, paired_rows = [], []
        for year in base.YEARS:
            for seed in base.SEEDS:
                c, p = audit(year, seed)
                common_rows.extend(c)
                paired_rows.extend(p)
        common = pd.DataFrame(common_rows)
        paired = pd.DataFrame(paired_rows)
        common.to_csv(OUT/'four_way_common_days.csv', index=False)
        paired.to_csv(OUT/'pairwise.csv', index=False)
        print('Four-way common days, equal year/seed:', flush=True)
        print(common.groupby(['metric','comparison'])[['n_days','mean','positive_days']].mean().to_string(), flush=True)
        print('Separate pairwise support, equal year/seed:', flush=True)
        print(paired.groupby(['metric','comparison'])[['n_days','mean']].mean().to_string(), flush=True)
        write_json(OUT/'complete.json', dict(complete=True, parent=file_sha(exp.OUT/'complete.json'),
                  script=file_sha(Path(__file__)), outputs={p.name:file_sha(p) for p in OUT.iterdir() if p.is_file() and p.name != 'complete.json'}))

if __name__ == '__main__':
    main()


