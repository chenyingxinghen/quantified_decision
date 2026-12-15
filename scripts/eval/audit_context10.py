"""Post-hoc half-strength dynamic market context and common-day audit."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import torch
from scripts.experiments import train_context10 as trial
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json

base = trial.base
OUT = trial.OUT.parent/'market_context10_half'


class Half(trial.Context):
    def __init__(self):
        super().__init__('neutral')

    def replace(self, module, args):
        neutral, = super().replace(module,args)
        return ((args[0] + neutral)*.5,)


def audit(year, seed, fold):
    path = trial.OUT/str(year)
    frames = {name:pd.read_parquet(path/f'{name}_s{seed}.parquet') for name in
              ('live','infer_neutral','infer_off','infer_lag10','off')}
    model = Half().cuda()
    model.load_state_dict(torch.load(trial.archive(year,seed),map_location='cpu',weights_only=False)['state_dict'])
    frames['half'], _ = base.measure(model,fold)
    frames['half'].to_parquet(OUT/f'half_{year}_{seed}.parquet', index=False)
    common = pd.DataFrame({k:v.set_index('date').excess for k,v in frames.items()}).dropna()
    rows = []
    for left,right in [('live',k) for k in frames if k!='live'] + [('half','infer_neutral'),('infer_neutral','infer_off')]:
        rows.append(dict(year=year,seed=seed,comparison=f'{left} - {right}',
                         common_days=len(common),common_pp=100*(common[left]-common[right]).mean(),
                         **base.paired(frames[left],frames[right])))
    return rows


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(base.ev.archive.ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/input_value_v1.lock'):
        manifest = read_json(trial.OUT/'complete.json')
        if not manifest['complete'] or trial.snapshot()!=read_json(trial.OUT/'binding.json'):
            raise ValueError('binding')
        for name, sha in manifest['outputs'].items():
            if file_sha(trial.OUT/name)!=sha:
                raise ValueError(name)
        OUT.mkdir()
        rows=[]
        for year in base.YEARS:
            fold = base.ev.checked_fold(year)
            for seed in base.SEEDS:
                rows.extend(audit(year,seed,fold))
            del fold
            print(year,flush=True)
        df = pd.DataFrame(rows)
        df['pair_pp'] = df.excess*100
        df.to_csv(OUT/'audit.csv',index=False)
        print(df.groupby('comparison')[['energy_ic','r10_ic','down_ic','pair_pp','common_pp']].mean().to_string())
        write_json(OUT/'complete.json',dict(complete=True,script=file_sha(Path(__file__)),
                   parent=file_sha(trial.OUT/'complete.json'),outputs={p.name:file_sha(p) for p in OUT.iterdir()}))


if __name__ == '__main__':
    main()
