"""Exploratory replay of a single signal-day risk screen on archived scores."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.eval.fold_archive import exclusive_run, file_sha, read_json
from core.models.norm import NormStats
from scripts.eval import audit_r10_head_risk as risk
from scripts.eval.audit_r10_k20h import bootstrap
from scripts.eval.audit_r10_retrained import prior, ref, rep


def replace_top5(order, extreme):
    """Use only the first 20 ranks. Keep overflow originals if replacements run out."""
    chosen = order[:5].copy()
    reserves = order[5:20]
    available = reserves[~extreme[reserves]]
    slots = np.flatnonzero(extreme[chosen])[:len(available)]
    chosen[slots] = available[:len(slots)]
    return chosen


@torch.no_grad()
def replay(year, lab, daily, meta):
    calendar = pd.Index(ref.trading_calendar())
    raw = ref.load_annual_panel(calendar[calendar <= f'{year}-12-31'], year, ref.feature_columns())
    if not raw.raw.keys[risk.KEY].reset_index(drop=True).equals(lab[risk.KEY]):
        raise ValueError('Panel alignment')
    decile = lab.groupby('date').vol.rank(pct=True)
    extreme = decile.gt(.99).to_numpy()
    values = lab.r_10.to_numpy(float)
    delisted = lab.r10_reason.eq('delisted').to_numpy()
    codes = lab.code.to_numpy(str)
    rows = []
    for (arm, seed), days in daily.groupby(['arm', 'seed']):
        if year in (2020, 2022):
            folder = risk.TRAIN / str(year)
        elif year in (2014, 2018):
            folder = risk.ROOT / ('r10_k20h_v1' if arm == 'K20H5' else 'r10_head_v1') / str(year)
        else:
            folder = rep.OUT / str(year)
        risk.verify(folder / 'complete.json', meta['inputs'][str(folder / 'complete.json')])
        ckpt = rep.checkpoint(folder, arm, seed, rep.EPOCHS)
        prior.check(folder, ['binding.json', 'norms.json', ckpt.name, ckpt.with_suffix('.json').name], {})
        norm = NormStats.from_dict(read_json(folder / 'norms.json')['rank'])
        if not rows:
            norms = {k: NormStats.from_dict(v) for k, v in read_json(folder / 'norms.json').items()}
            norm_digest = file_sha(folder / 'norms.json')
            panel = ref.TrainingPanel(raw, norm.transform(raw.raw.rank), len(raw.raw.parts))
            bank = ref.HistoryBank(panel, norms, torch.device('cuda'))
        elif file_sha(folder / 'norms.json') != norm_digest:
            raise ValueError('Mixed norms')
        model = rep.f.ref.trial.Context('live').cuda()
        model.load_state_dict(rep.restore(ckpt, file_sha(folder / 'binding.json'))['state_dict'])
        model.eval()
        for d, row in zip(range(panel.days), days.sort_values('date').itertuples(), strict=True):
            ds = slice(d, d+1)
            s = panel.rows(ds)
            if row.date != lab.date.iat[s.start]:
                raise ValueError('Date mismatch')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                output = model.block_outputs(torch.as_tensor(panel.rank[s], device='cuda'), *bank.inputs(ds, s))
            score = output['score'].float().cpu().numpy()
            order = np.lexsort((codes[s], -score))[:20] + s.start
            old = order[:5]
            if '|'.join(codes[old]) != row.top5 or not np.isfinite(score).all():
                raise ValueError((year, arm, seed, row.date, 'Top5 mismatch'))
            if decile.iloc[order].isna().any():
                raise ValueError('Unknown signal-day volatility')
            new = replace_top5(order, extreme)
            market = np.nanmean(values[s]) if np.isfinite(values[s]).any() else np.nan
            original = values[old].mean() - market
            np.testing.assert_allclose(original, row.excess, atol=1e-6)
            record = dict(year=year, seed=seed, date=row.date, arm=arm,
                          replaced=(old != new).sum(), remaining=extreme[new].sum())
            for prefix, ids in [('old', old), ('new', new)]:
                y = values[ids]
                record[prefix] = (y.mean()-market)*100
                record[prefix+'_delisted'] = delisted[ids].sum()
                record[prefix+'_gain'] = (y >= .1).sum()
                record[prefix+'_loss'] = ((y <= -.1) & ~delisted[ids]).sum()
                record[prefix+'_unknown'] = np.isnan(y).sum()
            rows.append(record)
        print(year, arm, seed, 'Top5 verified', flush=True)
    return pd.DataFrame(rows)


def report(frame, arms):
    wide = frame.pivot(index=risk.INDEX, columns='arm', values=['old','new'])
    effects = wide.new - wide.old
    first, last = arms[0], arms[-1]
    effects['both_screened'] = wide.new[last] - wide.new[first]
    effects['vs_original'] = wide.new[last] - wide.old[first]
    means = effects.groupby(level=['year', 'seed']).mean()
    intervals = bootstrap(effects)
    print('Paired changes in pp', means.round(5).to_string(), sep='\n')
    print(intervals.assign(delta=means.mean(), n=effects.count()).round(5).to_string())
    counts = ['replaced', 'remaining', 'old_delisted', 'new_delisted', 'old_unknown', 'new_unknown']
    print('All slots', frame.groupby('arm')[counts].sum().to_string(), sep='\n')
    matched = frame.dropna(subset=['old', 'new'])
    print('Paired slots', matched.groupby('arm')[counts[:4]+['old_gain','new_gain','old_loss','new_loss']].sum().to_string(), sep='\n')
    same = wide.dropna().groupby(level=['year', 'seed']).mean()
    print('All common days', len(wide.dropna()), same.mean().round(5).to_string(), sep='\n')


def main():
    meta = read_json(risk.AUDIT / 'complete.json')
    risk.verify(risk.PRIOR / 'complete.json', meta['inputs'][str(risk.PRIOR / 'complete.json')])
    before = read_json(risk.PRIOR / 'complete.json')
    labels = risk.load_labels(meta, before)
    for years, arms, folder, manifest in [
        ((2020, 2022), ['A', 'K20H5'], risk.AUDIT, meta),
        ((2014, 2018), ['K20', 'K20H5'], risk.PRIOR, before),
        ((2012, 2016), ['A', 'D'], risk.PRIOR, before),
    ]:
        risk.verify(folder / 'daily.parquet', manifest['outputs']['daily.parquet'])
        daily = pd.read_parquet(folder / 'daily.parquet', filters=[('arm','in',arms)])
        results = []
        for year in years:
            lab = labels.loc[labels.date.str.startswith(str(year))].reset_index(drop=True)
            results.append(replay(year, lab, daily.loc[daily.year.eq(year)], manifest))
        report(pd.concat(results, ignore_index=True), arms)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(rep.f.ref.LOCK):
        main()
