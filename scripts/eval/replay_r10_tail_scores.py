"""Recover K20H5 validation scores for the exact tail rows used by the shallow probes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.models.norm import NormStats
from scripts.eval import audit_r10_learnability as probe

six = probe.six
rep, ref = six.rep, six.ref
OUT = six.refs.ROOT / 'r10_tail_scores_v1'


@torch.no_grad()
def scores(year, tail, old, inputs):
    folder = six.refs.panel(year)
    six.prior.check(folder, ['labels.parquet', 'norms.json', 'binding.json', 'daily.parquet'], inputs)
    lab = pd.read_parquet(folder/'labels.parquet', columns=['date','code','r_10','r10_reason'])
    daily = pd.read_parquet(folder/'daily.parquet', filters=[('arm', '==', 'K20H5')])
    norms = {k: NormStats.from_dict(v) for k,v in read_json(folder/'norms.json').items()}
    cal = pd.Index(ref.trading_calendar())
    raw = ref.load_annual_panel(cal[cal <= f'{year}-12-31'], year, ref.feature_columns())
    if not raw.raw.keys[['date','code']].reset_index(drop=True).equals(lab[['date','code']]):
        raise ValueError('universe')
    panel = ref.TrainingPanel(raw, norms['rank'].transform(raw.raw.rank), len(raw.raw.parts))
    bank = ref.HistoryBank(panel, norms, torch.device('cuda'))
    keys = ['date','code']
    idx = pd.MultiIndex.from_frame(lab[keys]).get_indexer(pd.MultiIndex.from_frame(tail[keys]))
    if (idx < 0).any() or (np.diff(idx) <= 0).any():
        raise ValueError('tail alignment')
    np.testing.assert_allclose(lab.r_10.to_numpy()[idx], tail.r_10.to_numpy())
    codes = lab.code.to_numpy(str)
    result = tail[keys].copy()
    for seed in (7, 27):
        ckpt = rep.checkpoint(folder, 'K20H5', seed, 8)
        six.prior.check(folder, [ckpt.name, ckpt.with_suffix('.json').name], inputs)
        model = rep.f.ref.trial.Context('live').cuda()
        model.load_state_dict(rep.restore(ckpt, file_sha(folder/'binding.json'))['state_dict'])
        model.eval()
        day = daily[daily.seed.eq(seed)].sort_values('date')
        expected = old[old.seed.eq(seed)].set_index('date')
        values = np.full(len(lab),np.nan)
        for i,row in enumerate(day.itertuples()):
            one = slice(i,i+1)
            s = panel.rows(one)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out = model.block_outputs(torch.as_tensor(panel.rank[s],device='cuda'), *bank.inputs(one,s))
            v = out['score'].float().cpu().numpy()
            values[s] = v
            if row.date != lab.date.iat[s.start] or codes[s][np.lexsort((codes[s],-v))[:20]].tolist() != row.top200.split('|')[:20]:
                raise ValueError((year,seed,row.date,'rank replay'))
            j = idx[slice(*np.searchsorted(idx, [s.start, s.stop]))]
            rec = six.direction(values[j],lab.r_10.to_numpy()[j],lab.r10_reason.to_numpy()[j]=='delisted')
            np.testing.assert_allclose(list(rec.values()),expected.loc[row.date,list(rec)].to_numpy(float),atol=1e-8)
        if len(day)!=len(expected) or not np.isfinite(values).all():
            raise ValueError('day coverage')
        result[f'k{seed}'] = values[idx]
        print('verified',year,seed,len(day),len(tail),flush=True)
    return result


def main():
    if (OUT/'complete.json').exists():
        rep.coverage.verify(OUT)
        return
    inputs = {str(Path(__file__)):file_sha(Path(__file__))}
    for folder in (six.OUT,probe.OUT):
        meta = rep.coverage.verify(folder)
        for p,h in meta['inputs'].items():
            if file_sha(Path(p))!=h:
                raise ValueError(p)
        inputs[str(folder/'complete.json')] = file_sha(folder/'complete.json')
    d = pd.read_parquet(probe.OUT/'predictions.parquet')
    old = pd.read_parquet(six.OUT/'daily.parquet',filters=[('arm','==','K20H5')])
    frames = [scores(y, a, old[old.year.eq(y)],inputs) for y,a in d.groupby('year')]
    OUT.mkdir(exist_ok=True)
    path = OUT/'scores.parquet'
    pd.concat(frames,ignore_index=True).to_parquet(path,index=False)
    write_json(OUT/'complete.json',dict(complete=True,inputs=inputs,outputs={path.name:file_sha(path)}))


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(rep.f.ref.LOCK):
        main()

