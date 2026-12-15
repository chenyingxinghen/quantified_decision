"""Two-fold explicit-window sweep, reusing sealed 10 and 60 day controls."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import torch
from core.models.input_value import MASKS, HISTORY
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.experiments import train_input_value as base

ev = base.ev
OUT = base.OUT.parent/'windows_2014_2018'
NEW = (5, 20, 30)
PAIRS = [(n, 60) for n in (5, 10, 20, 30)] + [(n, 10) for n in NEW]


def snapshot():
    meta = base.snapshot()
    manifest = read_json(base.OUT/'complete.json')
    if meta != read_json(base.OUT/'binding.json') or not manifest['complete']:
        raise ValueError('screen binding changed')
    for year in base.YEARS:
        for seed in base.SEEDS:
            path = base.OUT/str(year)/f'short10_s{seed}.parquet'
            if file_sha(path) != manifest['outputs'][str(path.relative_to(base.OUT))]:
                raise ValueError(path)
    meta['sources'][__file__] = file_sha(Path(__file__))
    meta.update(arms=[f'short{n}' for n in NEW], pairs=[list(p) for p in PAIRS],
                screen=file_sha(base.OUT/'complete.json'))
    return meta


def screen(year, meta):
    folder = OUT/str(year)
    folder.mkdir()
    fold = base.Fold(year, folder)
    for name in ('norms.json', 'label_audit.json', 'validation_universe.parquet'):
        if file_sha(folder/name) != file_sha(ev.archive.ROOT/'routes'/str(year)/name):
            raise ValueError(name)
    control = pd.read_parquet(ev.OUT/f'daily_{year}.parquet')
    rows = []
    for seed in base.SEEDS:
        initial = ev.archive.load_state('routes','fixed',year,seed,0,read_json(ev.OUT/'complete.json')['sources'])
        frames = {60: control[control.arm.eq('fixed') & control.seed.eq(seed)],
                  10: pd.read_parquet(base.OUT/str(year)/f'short10_s{seed}.parquet')}
        for n in NEW:
            frames[n] = base.fit(folder, fold, f'short{n}', seed, initial, meta['sources'])
        for n, ref in PAIRS:
            rows.append(dict(year=year, seed=seed, comparison=f'{n:02} - {ref}',
                             **base.paired(frames[n], frames[ref])))
        pd.DataFrame(rows).to_csv(folder/'paired.csv', index=False)
    return rows


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    if HISTORY != 60 or MASKS['short10'] != (0, 50):
        raise ValueError('window definition changed')
    # Extend only this training process. Preserve the sealed inference mask set on disk.
    MASKS.update({f'short{n}': (0, HISTORY-n) for n in NEW})
    with exclusive_run(ev.archive.ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/input_value_v1.lock'):
        meta = snapshot()
        OUT.mkdir()
        write_json(OUT/'binding.json', meta)
        rows = []
        for year in base.YEARS:
            print('loading', year, flush=True)
            rows.extend(screen(year, meta))
            torch.cuda.empty_cache()
        df = pd.DataFrame(rows)
        if len(df)!=28 or not np.isfinite(df.select_dtypes('number')).all().all() or snapshot()!=meta:
            raise ValueError('incomplete comparisons or changed inputs')
        checkpoints = list(OUT.glob('*/*.pt'))
        if len(checkpoints)!=108 or any(file_sha(p)!=read_json(p.with_suffix('.json'))['sha'] for p in checkpoints):
            raise ValueError('checkpoint archive')
        base.OUT = OUT  # redirect the existing report writer within this process
        base.report(df)
        path = OUT/'report.md'
        text = path.read_text(encoding='utf8').split('\n',1)[1]
        path.write_text('# 显式时序窗口两折初筛\n\n窗口以交易日计，10 和 60 日复用上轮结果，5、20 和 30 日重新训练。\n'+text, encoding='utf8')
        write_json(OUT/'complete.json', dict(complete=True, checkpoints=len(checkpoints),
                   outputs={str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.suffix in ('.csv','.parquet','.md')}))
        print('complete', flush=True)


if __name__ == '__main__':
    main()
