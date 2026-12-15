"""10/10/10 stock-side market context. Archived interventions and refit without context."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import torch
from core.models.input_value import InputValue
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from scripts.experiments import train_input_value as base

OUT = base.OUT.parent/'market_context10_replay'
MODES = ('off','neutral','lag10')


class Context(InputValue):
    def __init__(self, mode):
        super().__init__('short10')
        self.arm = mode
        if mode == 'off':
            self.context_market.register_forward_pre_hook(lambda m,a: (torch.zeros_like(a[0]),))
        elif mode in ('neutral','lag10'):
            self.market.register_forward_pre_hook(self.alternate, prepend=True)
            self.context_market.register_forward_pre_hook(self.replace)
        elif mode != 'live':
            raise ValueError(mode)

    def alternate(self, module, args):
        x, observed = args
        other = torch.zeros_like(x)
        if self.arm == 'lag10':
            other[:, -10:] = x[:, -20:-10]
        # Only the stock context receives this alternative. Keep the market head intact.
        self.other = module.forward(other, observed).detach()

    def replace(self, module, args):
        other = self.other
        del self.other
        return (other,)


def archive(year, seed):
    return base.OUT/str(year)/f'short10_s{seed}_e08.pt'


def snapshot():
    meta = base.snapshot()
    manifest = read_json(base.OUT/'complete.json')
    if meta != read_json(base.OUT/'binding.json') or not manifest['complete']:
        raise ValueError('screen binding')
    weights = {}
    for year in base.YEARS:
        for seed in base.SEEDS:
            path = base.OUT/str(year)/f'short10_s{seed}.parquet'
            if file_sha(path) != manifest['outputs'][str(path.relative_to(base.OUT))]:
                raise ValueError(path)
            p = archive(year,seed)
            weights[str(p)] = file_sha(p)
            if weights[str(p)] != read_json(p.with_suffix('.json'))['sha']:
                raise ValueError(p)
    meta['sources'][__file__] = file_sha(Path(__file__))
    meta.update(arms=['off'], inference_modes=list(MODES), weights=weights, screen=file_sha(base.OUT/'complete.json'))
    return meta


def screen(year, meta):
    folder = OUT/str(year)
    folder.mkdir()
    fold = base.Fold(year, folder)
    for name in ('norms.json','label_audit.json','validation_universe.parquet'):
        if file_sha(folder/name) != file_sha(base.ev.archive.ROOT/'routes'/str(year)/name):
            raise ValueError(name)
    rows = []
    for seed in base.SEEDS:
        saved = torch.load(archive(year,seed),map_location='cpu',weights_only=False)
        if (saved['arm'],saved['seed'],saved['epoch'],saved['sources']) != ('short10',seed,8,read_json(base.OUT/'binding.json')['sources']):
            raise ValueError('control weights')
        control = pd.read_parquet(base.OUT/str(year)/f'short10_s{seed}.parquet')
        for mode in ('live', *MODES, 'refit'):
            if mode == 'refit':
                state = base.ev.archive.load_state('routes','fixed',year,seed,0,read_json(base.ev.OUT/'complete.json')['sources'])
                with patch.object(base, 'InputValue', Context):
                    frame = base.fit(folder, fold, 'off', seed, state, meta['sources'])
            else:
                model = Context(mode).cuda()
                model.load_state_dict(saved['state_dict'])
                frame, _ = base.measure(model, fold)
                if mode == 'live':
                    print('replay vs archive', base.paired(frame,control), flush=True)
                    frame.to_parquet(folder/f'live_s{seed}.parquet',index=False)
                    control = frame
                    continue
                frame.to_parquet(folder/f'infer_{mode}_s{seed}.parquet',index=False)
            changes = [5-len(set(a.split('|')) & set(b.split('|'))) for a,b in zip(control.top5,frame.top5)]
            rows.append(dict(year=year,seed=seed,comparison='live - '+mode, replaced=sum(changes)/len(changes),
                             **base.paired(control,frame)))
            pd.DataFrame(rows).to_csv(folder/'paired.csv',index=False)
            print(year,seed,mode,'done',flush=True)
    return rows


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(base.ev.archive.ref.cfg.ACTIVE_DATA_DIR/'experiments/model_diagnostics/input_value_v1.lock'):
        meta = snapshot()
        OUT.mkdir()
        write_json(OUT/'binding.json',meta)
        df = pd.DataFrame([row for year in base.YEARS for row in screen(year,meta)])
        files = list(OUT.glob('*/*.pt'))
        if len(df)!=16 or df.isna().any().any() or snapshot()!=meta or len(files)!=36:
            raise ValueError('incomplete archive or changed inputs')
        for p in files:
            if file_sha(p)!=read_json(p.with_suffix('.json'))['sha']:
                raise ValueError(p)
        with patch.object(base, 'OUT', OUT):
            base.report(df)
        write_json(OUT/'complete.json',dict(complete=True,checkpoints=len(files),outputs={
            str(p.relative_to(OUT)):file_sha(p) for p in OUT.rglob('*') if p.suffix in ('.csv','.parquet','.md')}))
        print('complete',flush=True)


if __name__ == '__main__':
    main()

