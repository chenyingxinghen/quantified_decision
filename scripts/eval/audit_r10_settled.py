"""Replay sealed live scores with settled R10, without fitting or replacing picks."""
import gc
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from config import pipeline as cfg
from config.research import PATH_UNIT
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.labels import r10
from core.models.norm import NormStats
from scripts.eval.evaluate_temporal_joint import correlation
from scripts.experiments import train_market_interaction as ref
from scripts.experiments import train_r10_k20h as combo

head, rep = combo.head, combo.rep
OUT = rep.OUT.parent/'r10_settled_audit_v1'


def check(folder, names, inputs):
    manifest = folder/'complete.json'
    meta = read_json(manifest)
    if not meta['complete']:
        raise ValueError(folder)
    inputs[str(manifest)] = file_sha(manifest)
    for name in names:
        if file_sha(folder/name) != meta['outputs'][name]:
            raise ValueError(folder/name)


@torch.no_grad()
def replay(panel, bank, lab, folder, inputs):
    daily = pd.read_parquet(folder/'daily.parquet')
    digest = file_sha(folder/'binding.json')
    codes = lab.code.to_numpy(str)
    old, new = [(lab[k].to_numpy(float)/PATH_UNIT).astype(np.float32) for k in ('original', 'r_10')]
    reasons = lab.r10_reason.to_numpy(str)
    market = r10.market_r10(lab)
    rows = []
    for (arm, seed), frame in daily.loc[daily['mode'].eq('live')].groupby(['arm','seed']):
        p = rep.checkpoint(folder, arm, seed, rep.EPOCHS)
        check(folder, [p.name, p.with_suffix('.json').name], inputs)
        saved = rep.restore(p, digest)
        model = (head.Interaction if arm == 'M' else rep.f.ref.trial.Context)('live').cuda()
        model.load_state_dict(saved['state_dict'])
        model.eval()
        for d, record in zip(range(panel.days), frame.sort_values('date').itertuples(), strict=True):
            ds = slice(d, d+1)
            s = panel.rows(ds)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model.block_outputs(torch.as_tensor(panel.rank[s], device='cuda'), *bank.inputs(ds, s))
            score = out['score'].float().cpu().numpy()
            if record.date != lab.date.iat[s.start]:
                raise ValueError('date alignment')
            # GPU replay can shift nearly tied scores. Always price the sealed picks.
            chosen = pd.Index(codes[s]).get_indexer(record.top5.split('|'))
            if len(set(chosen)) != 5 or len(chosen) != 5 or min(chosen) < 0:
                raise ValueError(record.top5)
            order = np.lexsort((codes[s], -score))[:5]
            settled = reasons[s][chosen]
            def price(y):
                values = y[s]
                if not np.isfinite(values[chosen]).all():
                    return np.nan
                return (values[chosen].mean()-values[np.isfinite(values)].mean())*PATH_UNIT
            excess = price(old)
            np.testing.assert_allclose(excess, record.excess, atol=1e-7)
            rows.append(dict(year=record.year, seed=seed, arm=arm, date=record.date, top5=record.top5,
                             same_top5=np.array_equal(order,chosen), archived_ic=record.r10_ic,
                             old_ic=correlation(score, old[s], True), ic=correlation(score, new[s], True),
                             old_excess=excess, excess=price(new), market=market.at[record.date],
                             resumed=(settled=='resumed').sum(), delisted=(settled=='delisted').sum()))
        print(folder.name, arm, seed, 'verified', flush=True)
    return pd.DataFrame(rows)


def year_result(year, inputs):
    folders = [rep.OUT/str(year)] if year in rep.YEARS else [head.OUT/str(year), combo.OUT/str(year)]
    base = folders[0]
    for folder in folders:
        check(folder, ['binding.json','labels.parquet','daily.parquet','label_audit.json','norms.json'], inputs)
        for name in ['norms.json','labels.parquet','label_audit.json']:
            if file_sha(base/name) != file_sha(folder/name):
                raise ValueError(name)
    bound = read_json(base/'binding.json')['hashes']
    for p in (cfg.CLEAN_DIR/'market_daily.parquet', cfg.CLEAN_DIR/f'daily_{year}.parquet'):
        inputs[str(p)] = file_sha(p)
        if inputs[str(p)] != bound[str(p)]:
            raise ValueError(p)
    cutoff = read_json(base/'label_audit.json')[-1]['path']['quote_cap']
    cal = pd.Index(ref.trading_calendar())
    cal = cal[cal <= cutoff]
    prior = pd.read_parquet(base/'labels.parquet', columns=r10.KEY+['r_10'])
    lab = r10.load_r10(prior, cal, cutoff)
    lab['original'] = prior.r_10
    np.testing.assert_array_equal(lab.original, lab.r_10.where(lab.r10_reason.eq('scheduled')))
    raw = ref.load_annual_panel(cal, year, ref.feature_columns())
    if raw.quote_end != cutoff or not raw.raw.keys[r10.KEY].reset_index(drop=True).equals(lab[r10.KEY]):
        raise ValueError('replay alignment')
    norms = {k:NormStats.from_dict(v) for k,v in read_json(base/'norms.json').items()}
    panel = ref.TrainingPanel(raw, norms['rank'].transform(raw.raw.rank), len(raw.raw.parts))
    bank = ref.HistoryBank(panel, norms, torch.device('cuda'))
    daily = pd.concat([replay(panel, bank, lab, folder, inputs) for folder in folders], ignore_index=True)
    lab.loc[lab.r10_reason.ne('scheduled')].to_parquet(OUT/f'changes_{year}.parquet', index=False)
    return daily, dict(year=year, quote_cap=cutoff, rows=len(lab), **lab.r10_reason.value_counts().to_dict())


def paired(daily):
    rows = []
    groups = [rep.ARMS, ('K20',combo.ARM), *[('K20',a) for a in head.ARMS if a != 'K20']]
    for arms in groups:
        subset = daily.loc[daily.arm.isin(arms)]
        for (year,seed), frame in subset.groupby(['year','seed']):
            if not frame.groupby('date').size().eq(len(arms)).all():
                raise ValueError('incomplete dates')
            for metric in ['ic','excess']:
                wide = frame.pivot(index='date',columns='arm',values=metric)
                old = frame.pivot(index='date',columns='arm',values='old_'+metric)
                before, after = old.notna().all(axis=1), wide.notna().all(axis=1)
                if (before & ~after).any():
                    raise ValueError('lost observations')
                for a in arms:
                    rows.append(dict(group='+'.join(arms),year=year,seed=seed,metric=metric,arm=a,
                                     n_old=before.sum(),n=after.sum(),old=old.loc[before,a].mean(),
                                     same_days=wide.loc[before,a].mean(),new=wide.loc[after,a].mean()))
    return pd.DataFrame(rows)


def main():
    if (OUT/'complete.json').exists():
        meta = rep.coverage.verify(OUT)
        for name, digest in meta['inputs'].items():
            if file_sha(Path(name)) != digest:
                raise ValueError(name)
        print(pd.read_csv(OUT/'summary.csv').to_string(index=False))
        return
    OUT.mkdir(exist_ok=True)
    inputs = {str(p):file_sha(p) for p in (Path(__file__),Path(r10.__file__),cfg.ROOT/'core/labels/return_path.py')}
    results, counts = [], []
    for year in sorted((*rep.YEARS,*rep.f.base.YEARS)):
        rows, coverage = year_result(year, inputs)
        results.append(rows)
        counts.append(coverage)
        gc.collect()
        torch.cuda.empty_cache()
    daily = pd.concat(results, ignore_index=True)
    detail = paired(daily)
    summary = detail.groupby(['group','metric','arm']).agg(n_old=('n_old','sum'), n=('n','sum'),
              old=('old','mean'),same_days=('same_days','mean'),new=('new','mean')).reset_index()
    daily.to_parquet(OUT/'daily.parquet', index=False)
    pd.DataFrame(counts).fillna(0).to_csv(OUT/'coverage.csv',index=False)
    detail.to_csv(OUT/'detail.csv',index=False)
    summary.to_csv(OUT/'summary.csv',index=False)
    write_json(OUT/'complete.json',dict(complete=True,inputs=inputs,outputs={p.name:file_sha(p)
               for p in OUT.iterdir() if p.suffix in ('.parquet','.csv')}))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(rep.f.ref.LOCK):
        main()
