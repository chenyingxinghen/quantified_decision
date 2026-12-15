"""Replay both stock-side context modes from the sealed epoch-eight rank experiment."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.eval import audit_atr_exit as screen
from scripts.experiments import train_atr_rank_objective as train

OUT = train.OUT.parent / 'atr_rank_replay_v1'


def verify():
    meta = read_json(train.OUT / 'binding.json')
    manifest = read_json(train.OUT / 'complete.json')
    if not manifest['complete'] or meta != train.snapshot():
        raise ValueError('training binding')
    for name, digest in manifest['files'].items():
        path = train.OUT / name
        if file_sha(path) != digest:
            raise ValueError(name)
    for year in train.base.YEARS:
        for objective in train.ARMS:
            for seed in train.base.SEEDS:
                for epoch in range(9):
                    p = train.OUT / str(year) / f'{objective}_s{seed}_e{epoch:02}.pt'
                    side = read_json(p.with_suffix('.json'))
                    if side['epoch'] != epoch or side['sha'] != manifest['files'][str(p.relative_to(train.OUT))]:
                        raise ValueError(p)
    return meta['sources']


def check_labels(year):
    manifest = read_json(screen.OUT/'complete.json')
    p = screen.OUT/f'labels_{year}.parquet'
    if not manifest['complete'] or file_sha(p) != manifest['outputs'][p.name]:
        raise ValueError(p)
    frame, inputs = screen.labels(year)
    if any(manifest['inputs'][key] != value for key, value in inputs.items()):
        raise ValueError('quotes changed')
    pd.testing.assert_frame_equal(frame, pd.read_parquet(p), check_exact=True)
    print(year, 'verified labels', len(frame), flush=True)


def replay(year, folder, sources):
    fold = train.base.Fold(year, folder)
    archive = train.OUT / str(year)
    for name in ('norms.json', 'label_audit.json', 'validation_universe.parquet'):
        if file_sha(folder/name) != file_sha(archive/name):
            raise ValueError(name)
    for arm in train.ARMS:
        for seed in train.base.SEEDS:
            key = f'{arm}_s{seed}'
            state = torch.load(archive/f'{key}_e08.pt', map_location='cpu', weights_only=False)
            if (state['objective'], state['seed'], state['epoch'], state['sources']) != (arm, seed, 8, sources):
                raise ValueError(key)
            control = pd.read_parquet(archive/f'{key}.parquet')
            for mode in ('live', 'off'):
                model = train.trial.Context(mode).cuda()
                model.load_state_dict(state['state_dict'])
                daily, _ = train.base.measure(model, fold)
                train.base.paired(daily, control)
                if mode == 'live':
                    ic = ['energy_ic', 'r10_ic']
                    print('max IC drift', (daily[ic]-control[ic]).abs().max().to_dict(), flush=True)
                    pd.testing.assert_frame_equal(daily[ic], control[ic], check_dtype=False,
                                                  rtol=0, atol=0.001)
                print(year, key, mode, 'identical lists', daily.top5.eq(control.top5).sum(), flush=True)
                yield daily.assign(year=year, seed=seed, objective=arm, mode=mode)
                del model


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(train.LOCK):
        sources = verify()
        print('training archive verified', flush=True)
        inputs = {str(p): file_sha(p) for p in [Path(__file__), Path(screen.__file__),
                  train.OUT/'complete.json', screen.OUT/'complete.json']}
        frames = []
        for year in train.base.YEARS:
            check_labels(year)
            with TemporaryDirectory() as tmp:
                frames.extend(replay(year, Path(tmp), sources))
            torch.cuda.empty_cache()
        OUT.mkdir()
        p = OUT/'daily.parquet'
        pd.concat(frames, ignore_index=True).to_parquet(p, index=False)
        write_json(OUT/'complete.json', dict(complete=True, inputs=inputs, outputs={p.name:file_sha(p)},
                   targets=dict(zip(train.ARMS, ['energy', 'r_10', 'net']))))


if __name__ == '__main__':
    main()

