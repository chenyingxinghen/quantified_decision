"""Single mixed window trial, relative to archived uniform 5 and 10 days."""
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import torch
from core.models.input_value import HISTORY, InputValue, _mask
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.experiments import train_windows as win

base = win.base
ARM = 'w5_10_10'
OUT = win.OUT.parent/'mixed_5_10_10'


class Mixed(InputValue):
    def __init__(self, arm):
        if arm != ARM or HISTORY != 60:
            raise ValueError(arm)
        super().__init__('fixed')
        self.arm = arm
        for module, days in ((self.stage,5), (self.industry,10), (self.market,10)):
            module.register_forward_pre_hook(partial(_mask, start=0, end=HISTORY-days,
                                                    coverage=module is not self.market))


def snapshot():
    meta = win.snapshot()
    manifest = read_json(win.OUT/'complete.json')
    if meta != read_json(win.OUT/'binding.json') or not manifest['complete']:
        raise ValueError('window binding')
    for year in base.YEARS:
        for seed in base.SEEDS:
            path = win.OUT/str(year)/f'short5_s{seed}.parquet'
            if file_sha(path) != manifest['outputs'][str(path.relative_to(win.OUT))]:
                raise ValueError(path)
    meta['sources'][__file__] = file_sha(Path(__file__))
    meta.update(arms=[ARM], pairs=[[ARM,5],[ARM,10]], windows=file_sha(win.OUT/'complete.json'))
    return meta


def screen(year, meta):
    folder = OUT/str(year)
    folder.mkdir()
    fold = base.Fold(year, folder)
    for name in ('norms.json','label_audit.json','validation_universe.parquet'):
        if file_sha(folder/name) != file_sha(win.ev.archive.ROOT/'routes'/str(year)/name):
            raise ValueError(name)
    rows = []
    for seed in base.SEEDS:
        state = win.ev.archive.load_state('routes','fixed',year,seed,0,read_json(win.ev.OUT/'complete.json')['sources'])
        with patch.object(base, 'InputValue', Mixed):
            trial = base.fit(folder, fold, ARM, seed, state, meta['sources'])
        for n, root in ((5,win.OUT),(10,base.OUT)):
            control = pd.read_parquet(root/str(year)/f'short{n}_s{seed}.parquet')
            rows.append(dict(year=year, seed=seed, comparison=f'5/10/10 - {n}/{n}/{n}', **base.paired(trial,control)))
        pd.DataFrame(rows).to_csv(folder/'paired.csv',index=False)
    return rows


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(win.ev.archive.ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/input_value_v1.lock'):
        meta = snapshot()
        OUT.mkdir()
        write_json(OUT/'binding.json',meta)
        rows = []
        for year in base.YEARS:
            print('loading',year,flush=True)
            rows.extend(screen(year,meta))
            torch.cuda.empty_cache()
        df = pd.DataFrame(rows)
        if len(df)!=8 or df.isna().any().any() or snapshot()!=meta:
            raise ValueError('incomplete comparisons or changed inputs')
        files = list(OUT.glob('*/*.pt'))
        if len(files)!=36 or any(file_sha(p)!=read_json(p.with_suffix('.json'))['sha'] for p in files):
            raise ValueError('checkpoint archive')
        with patch.object(base, 'OUT', OUT):
            base.report(df)
        write_json(OUT/'complete.json',dict(complete=True,checkpoints=len(files),outputs={
            str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.suffix in ('.csv','.parquet','.md')}))
        print('complete',flush=True)


if __name__ == '__main__':
    main()
