"""Resume only the unfinished 2023 small pair from a sealed epoch boundary."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.experiments.train_market_routes import OUT, ROUTES, SEEDS, Fold, Run, ref, train_pair

PART = OUT/'capacity'/'2023'


def verify(binding, last):
    for name, sha in {**binding['sources'], **binding['inputs']}.items():
        if file_sha(ref.cfg.ROOT/name) != sha:
            raise ValueError(name)
    for name, arms in [('routes', ROUTES), ('capacity', ['small'])]:
        for year in ref.YEARS:
            folder = OUT/name/str(year)
            epochs = range((last if folder == PART else ref.EPOCHS) + 1)
            index = pd.MultiIndex.from_product([[year], arms, SEEDS, epochs, ['train_recent', 'validation']])
            observed = pd.read_csv(folder/'curves.csv').set_index(['year','arm','seed','epoch','split']).index
            expected = {folder/f'{arm}_s{seed}_e{e:02}.pt' for arm in arms for seed in SEEDS for e in epochs}
            if (len(index) != len(observed) or len(index.difference(observed)) or
                    set(folder.glob('*.pt')) != expected or any(folder.glob('*.partial'))):
                raise ValueError(f'incomplete epoch: {folder}')
            for path in expected:
                if file_sha(path) != read_json(path.with_suffix('.json'))['sha']:
                    raise ValueError(path)


def resume():
    binding = read_json(OUT/'binding.json')
    decision = read_json(OUT/'benchmark'/'decision.json')
    if (decision['parallel'] or decision['sources'] != binding['sources'] or
            read_json(OUT/'benchmark'/'verified.json')['inputs'] != binding['inputs'] or
            read_json(OUT/'routes'/'verified.json')['count'] != 408):
        raise ValueError('unexpected routing setup')
    if (OUT/'complete.json').exists() or (OUT/'capacity'/'verified.json').exists():
        raise FileExistsError('already sealed')
    curves = PART/'curves.csv'
    rows = pd.read_csv(curves, float_precision='round_trip')
    last = int(rows.epoch.max())
    if not 0 <= last <= ref.EPOCHS:
        raise ValueError(last)
    verify(binding, last)
    journal = OUT/f'capacity_resume_{len(list(OUT.glob("capacity_resume_*")))}'
    journal.mkdir()
    shutil.copyfile(curves, journal/'curves.csv')
    entry = file_sha(Path(__file__))
    write_json(journal/'resume.json', dict(entry=entry, epoch=last, curves=file_sha(curves),
               checkpoints={str(s): file_sha(PART/f'small_s{s}_e{last:02}.pt') for s in SEEDS}))
    print('Verified through', last, flush=True)
    with tempfile.TemporaryDirectory(dir=journal) as tmp:
        fold = Fold(2023, Path(tmp))
        for name in ['norms.json', 'label_audit.json', 'validation_universe.parquet']:
            if file_sha(Path(tmp)/name) != file_sha(PART/name):
                raise ValueError(name)
    pair = [Run('small', seed, False) for seed in SEEDS]
    for run in pair:
        saved = torch.load(PART/f'small_s{run.seed}_e{last:02}.pt', map_location='cpu', weights_only=False)
        if (saved['arm'], saved['seed'], saved['epoch'], saved['batch_days'], saved['sources'], saved['norms']) != (
                'small', run.seed, last, 2, binding['sources'], fold.norms):
            raise ValueError('checkpoint binding')
        run.model.load_state_dict(saved['state_dict'])
        run.opt.load_state_dict(saved['optimizer'])
        run.rng.bit_generator.state = saved['rng']
        if bool(run.opt.state) != bool(last) or any(int(v['step']) != last*len(fold.work) for v in run.opt.state.values()):
            raise ValueError('optimizer clock')
    records = rows.to_dict('records')
    stop = min(last + 3, ref.EPOCHS)
    for epoch in range(last+1, stop+1):
        train_pair(pair, fold, False)
        for run in pair:
            run.save(PART, fold, epoch, binding['sources'])
        for run in pair:
            records.extend(run.evaluate(fold, epoch))
        pd.DataFrame(records).to_csv(PART/'curves.partial', index=False)
        os.replace(PART/'curves.partial', curves)
        print(records[-1], flush=True)
    verify(binding, stop)
    if file_sha(Path(__file__)) != entry:
        raise ValueError('resume entry changed')
    if stop != ref.EPOCHS:
        return
    write_json(OUT/'capacity'/'verified.json', dict(count=102))
    write_json(OUT/'complete.json', dict(complete=True, sources_inputs_unchanged=True, resumed=True))


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/market_routes_v1.lock'):
        resume()
