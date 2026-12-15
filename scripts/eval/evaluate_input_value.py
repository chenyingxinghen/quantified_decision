"""Epoch-8 path checks and inference-only interventions on sealed models."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import torch
from core.eval.fold_archive import file_sha, write_json, exclusive_run
from core.eval.input_value import measure, paired, path_summary
from core.models.input_value import InputValue, MASKS
from scripts.eval import archive_path_diagnostics as archive

OUT = archive.BASE/'input_value_v1'/'inference'


def checked_fold(year):
    with tempfile.TemporaryDirectory() as tmp:
        fold = archive.Fold(year, Path(tmp))
        for name in ('norms.json', 'label_audit.json', 'validation_universe.parquet'):
            if file_sha(Path(tmp)/name) != file_sha(archive.ROOT/'routes'/str(year)/name):
                raise ValueError(f'{year}/{name} differs from sealed fold')
    return fold


def evaluate(year, sources):
    fold = checked_fold(year)
    daily, details, comparisons, summaries = [], [], [], []
    for seed in archive.SEEDS:
        for part, arms in archive.ARMS.items():
            for arm in arms:
                state = archive.load_state(part, arm, year, seed, 8, sources)
                model = archive.MarketRoute(arm)
                model.load_state_dict(state)
                base, paths = measure(model.cuda(), fold, paths=True)
                keys = dict(year=year, seed=seed, arm=arm)
                daily.append(base.assign(**keys))
                details.append(paths.assign(**keys))
                summaries.append(path_summary(paths).assign(**keys))
                if arm != 'fixed':
                    continue
                for mask in ('no_market', *MASKS):
                    masked = InputValue(mask)
                    masked.load_state_dict(state)
                    frame, _ = measure(masked.cuda(), fold)
                    daily.append(frame.assign(year=year, seed=seed, arm=mask))
                    comparisons.append(dict(year=year, seed=seed, removed=mask, **paired(base, frame)))
        print(year, seed, 'done', flush=True)
    pd.concat(daily).to_parquet(OUT/f'daily_{year}.parquet', index=False)
    pd.concat(details).to_parquet(OUT/f'paths_{year}.parquet', index=False)
    return pd.concat(summaries), pd.DataFrame(comparisons)


def binding():
    sources, inputs = archive.verify_sources()
    files = [Path(__file__), Path(archive.__file__), *(archive.ref.cfg.ROOT/p for p in (
        'core/eval/input_value.py', 'core/models/input_value.py', 'scripts/eval/evaluate_temporal_joint.py'))]
    return dict(sources=sources, inputs=inputs, evaluation={str(p):file_sha(p) for p in files})


def main():
    torch.set_float32_matmul_precision('high')
    initial = binding()
    OUT.mkdir(parents=True, exist_ok=True)
    with exclusive_run(archive.ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/input_value_v1.lock'):
        if (OUT/'complete.json').exists():
            raise FileExistsError(OUT)
        results = [evaluate(y, initial['sources']) for y in archive.YEARS]
        paths, pairs = [pd.concat(parts, ignore_index=True) for parts in zip(*results)]
        paths.to_csv(OUT/'path_summary.csv', index=False)
        pairs.to_csv(OUT/'fixed_minus_mask.csv', index=False)
        if initial != binding():
            raise ValueError('inputs changed')
        outputs = {p.name:file_sha(p) for p in OUT.iterdir() if p.suffix in ('.csv','.parquet')}
        write_json(OUT/'complete.json', dict(**initial, outputs=outputs, epoch=8, complete=True))
        print(pairs.groupby('removed')[['energy_ic','r10_ic','excess','down_ic']].mean())


if __name__ == '__main__':
    main()

