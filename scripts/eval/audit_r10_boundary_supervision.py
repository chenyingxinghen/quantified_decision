"""Paired full-pool evaluation for the R10 boundary-supervision comparison."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from core.eval.fold_archive import exclusive_run, file_sha, read_json, write_json
from core.models.norm import NormStats
from scripts.experiments import train_r10_settled as train
from scripts.experiments import train_market_interaction as ref
from scripts.eval.evaluate_temporal_joint import correlation
from scripts.eval.audit_r10_k20h import bootstrap

rep, f = train.rep, train.f
ROOT = train.OUT.parent
NEW = ROOT / 'r10_boundary_supervision_v1'
BASE = train.OUT / 'A_C_D_K20_K20H5'
OUT = ROOT / 'r10_boundary_supervision_audit_v1'
TAIL = ROOT / 'r10_learnability_v1' / 'predictions.parquet'
TAIL_META = ROOT / 'r10_learnability_v1' / 'complete.json'
ARMS = ('K20H5', 'K20H5_SYM', 'K20H5_R10H')
YEARS = (2020, 2022)
SEEDS = (7, 27)


def validate_fold(year):
    base, new = BASE / str(year), NEW / str(year)
    rep.coverage.verify(base)
    rep.coverage.verify(new)
    binding = read_json(new/'binding.json')
    if binding['arms'] != list(ARMS[1:]) or binding['year'] != year or binding['seeds'] != list(SEEDS):
        raise ValueError('training grid')
    for name in ('norms.json', 'validation_universe.parquet', 'label_audit.json'):
        if file_sha(base / name) != file_sha(new / name):
            raise ValueError((year, name, 'baseline/input mismatch'))
    old_labels = pd.read_parquet(base / 'labels.parquet')
    new_labels = pd.read_parquet(new / 'labels.parquet')
    pd.testing.assert_frame_equal(old_labels, new_labels, check_exact=True, check_index_type=False)
    for arm in ARMS[1:]:
        for seed in SEEDS:
            for epoch in range(rep.EPOCHS + 1):
                c = rep.restore(rep.checkpoint(new, arm, seed, epoch), file_sha(new / 'binding.json'))
                b = rep.restore(rep.checkpoint(base, train.combo.ARM, seed, epoch), file_sha(base / 'binding.json'))
                if c['rng'] != b['rng'] or c['pair_rng'] != b['pair_rng'] or c['counts'][:4] != b['counts']:
                    raise ValueError((year, arm, seed, epoch, 'draw mismatch'))
                if epoch == 0 and any(not torch.equal(v, b['state_dict'][k]) for k, v in c['state_dict'].items()):
                    raise ValueError((year, arm, seed, 'initial weights mismatch'))
    return base, new, new_labels


@torch.inference_mode()
def replay_year(year, base, new, labels):
    norms = {k: NormStats.from_dict(v) for k, v in read_json(new / 'norms.json').items()}
    calendar = pd.Index(ref.trading_calendar())
    annual = ref.load_annual_panel(calendar[calendar <= f'{year}-12-31'], year, ref.feature_columns())
    panel = ref.TrainingPanel(annual, norms['rank'].transform(annual.raw.rank), len(annual.raw.parts))
    bank = ref.HistoryBank(panel, norms, torch.device('cuda'))
    raw = annual.raw
    keys = raw.keys[['date', 'code']].reset_index(drop=True)
    if not keys.equals(labels[['date', 'code']].reset_index(drop=True)):
        raise ValueError((year, 'validation keys misaligned'))
    y = labels.r_10.to_numpy(float)
    gone = labels.r10_reason.eq('delisted').to_numpy()
    np.testing.assert_array_equal(y[gone], -.5)
    codes = keys.code.to_numpy(str)
    dates = keys.date.to_numpy(str)
    signal_dates = keys.date.drop_duplicates().tolist()
    tail_source = pd.read_parquet(TAIL)
    tail_source = tail_source.loc[tail_source.year.eq(year), ['date', 'code', 'vol', 'r_10', 'r10_reason']].copy()
    if tail_source.empty:
        raise ValueError((year, 'missing audited volatility tail'))
    truth = labels[['date', 'code', 'r_10', 'r10_reason']]
    tail_check = tail_source.merge(truth, on=['date', 'code'], how='left', validate='1:1', suffixes=('_cached', '_current'))
    if tail_check.r_10_current.isna().ne(tail_check.r_10_cached.isna()).any():
        raise ValueError((year, 'tail labels missing'))
    np.testing.assert_allclose(tail_check.r_10_cached, tail_check.r_10_current, equal_nan=True)
    if not tail_check.r10_reason_cached.equals(tail_check.r10_reason_current):
        raise ValueError((year, 'tail settlement mismatch'))
    tail_idx = pd.MultiIndex.from_frame(keys).get_indexer(pd.MultiIndex.from_frame(tail_source[['date', 'code']]))
    if (tail_idx < 0).any() or len(np.unique(tail_idx)) != len(tail_idx):
        raise ValueError((year, 'tail key alignment'))
    tail_vol = np.full(len(y), np.nan)
    tail_vol[tail_idx] = tail_source.vol.to_numpy(float)
    tail_mask = np.isfinite(tail_vol)
    if int(tail_mask.sum()) != len(tail_source):
        raise ValueError((year, 'tail volatility coverage'))

    rows, delist_rows, pair_rows = [], [], []
    digest = {str(BASE / str(year) / 'complete.json'): file_sha(base / 'complete.json'),
              str(NEW / str(year) / 'complete.json'): file_sha(new / 'complete.json')}
    for arm in ARMS:
        folder = base if arm == ARMS[0] else new
        for seed in SEEDS:
            daily_path = folder / (f'{train.combo.ARM}_s{seed}_live.parquet' if arm == ARMS[0]
                                   else f'{arm}_s{seed}_live.parquet')
            daily = pd.read_parquet(daily_path).sort_values('date', ignore_index=True)
            if daily.date.tolist() != signal_dates or not (daily.arm.eq(arm) & daily.seed.eq(seed) & daily.year.eq(year)).all():
                raise ValueError((year, arm, seed, 'daily dates'))
            ckpt = rep.checkpoint(folder, train.combo.ARM if arm == ARMS[0] else arm, seed, rep.EPOCHS)
            digest[str(ckpt)] = file_sha(ckpt)
            model = f.ref.trial.Context('live').cuda()
            model.load_state_dict(rep.restore(ckpt, file_sha(folder / 'binding.json'))['state_dict'])
            model.eval()
            scores = np.full(len(y), np.nan, dtype=np.float32)
            for day, item in enumerate(daily.itertuples()):
                s = panel.rows(slice(day, day + 1))
                if item.date != dates[s.start]:
                    raise ValueError((year, arm, seed, item.date, 'panel date'))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = model.block_outputs(torch.as_tensor(panel.rank[s], device='cuda'),
                                              *bank.inputs(slice(day, day + 1), s))
                score = out['score'].float().cpu().numpy()
                if not np.isfinite(score).all():
                    raise ValueError((year, arm, seed, item.date, 'nonfinite score'))
                scores[s] = score
                order = np.lexsort((codes[s], -score))
                top5 = '|'.join(codes[s][order[:5]])
                if top5 != item.top5:
                    raise ValueError((year, arm, seed, item.date, 'Top5 replay mismatch'))
                sealed = pd.Index(codes[s]).get_indexer(item.top200.split('|'))
                if len(sealed) != 200 or len(set(sealed)) != 200 or sealed.min() < 0 or not np.array_equal(sealed[:5], order[:5]):
                    raise ValueError((year, arm, seed, item.date, 'sealed picks'))
                replay_ic = correlation(score, (y[s] / .05).astype(np.float32), True)
                if np.isfinite(replay_ic) != np.isfinite(item.r10_ic):
                    raise ValueError((year, arm, seed, item.date, 'IC availability'))
                market = np.nanmean(y[s]) if np.isfinite(y[s]).any() else np.nan
                row = dict(year=year, seed=seed, date=item.date, arm=arm, r10_ic=item.r10_ic,
                           daily_excess=item.excess, market_r10=market, top5=top5, replay_ic=replay_ic,
                           ic_abs_diff=abs(replay_ic - item.r10_ic),
                           top200_moved=int((order[:200] != sealed).sum()),
                           top200_replaced=len(set(sealed) - set(order[:200])))
                observed_top5 = y[s][order[:5]]
                replay_excess = np.nanmean(observed_top5) - market if np.isfinite(observed_top5).all() else np.nan
                if not (np.isnan(replay_excess) and np.isnan(item.excess)):
                    np.testing.assert_allclose(replay_excess, item.excess, rtol=0, atol=1e-7)
                for k in (5, 20, 50, 100):
                    ix = sealed[:k]
                    row[f'top{k}_replay_match'] = np.array_equal(order[:k], ix)
                    finite = np.isfinite(y[s][ix])
                    v = y[s][ix][finite]
                    row.update({f'top{k}_n': len(ix), f'top{k}_observed': len(v),
                                f'top{k}_mean_r10': float(v.mean()) if len(v) == k else np.nan,
                                f'top{k}_excess': float(v.mean() - market) if len(v) == k else np.nan,
                                f'top{k}_delisted': int(gone[s][ix].sum()),
                                f'top{k}_loss10': int(((y[s][ix] <= -.1) & ~gone[s][ix]).sum()),
                                f'top{k}_gain10': int((y[s][ix] >= .1).sum()),
                                f'top{k}_unknown': int((~np.isfinite(y[s][ix])).sum())})
                rank = np.empty(len(order), dtype=np.int32)
                rank[order] = np.arange(1, len(order) + 1)
                for q in np.flatnonzero(gone[s]):
                    pos = int(rank[q])
                    delist_rows.append(dict(year=year, seed=seed, date=item.date, arm=arm,
                                            code=codes[s][q], extreme=tail_mask[s][q], rank=pos, pool=len(order),
                                            percentile=100 * (1 - (pos - 1) / max(len(order) - 1, 1))))
                rows.append(row)

                ids = np.flatnonzero(tail_mask[s]) + s.start
                up = ids[y[ids] >= .1]
                for outcome, down in (('delist', ids[gone[ids]]),
                                      ('loss', ids[(y[ids] <= -.1) & ~gone[ids]])):
                    if len(up) and len(down):
                        uvol, dvol = tail_vol[up, None], tail_vol[down]
                        same = (np.minimum(uvol, dvol) > 0) & (np.maximum(uvol, dvol) <= 1.1 * np.minimum(uvol, dvol))
                        hit = (scores[up, None] > scores[down]).astype(float) + .5 * (scores[up, None] == scores[down])
                        for name, mask in (('all', np.ones_like(same, bool)), ('vol10', same)):
                            values = hit[mask]
                            pair_rows.append(dict(year=year, seed=seed, date=item.date, arm=arm,
                                                  downside=outcome, match=name, pairs=int(mask.sum()),
                                                  hit=float(values.mean()) if len(values) else np.nan))
            if not np.isfinite(scores).all():
                raise ValueError((year, arm, seed, 'incomplete validation score coverage'))
            del model
            torch.cuda.empty_cache()
    return pd.DataFrame(rows), pd.DataFrame(delist_rows), pd.DataFrame(pair_rows), digest


def paired(daily):
    metrics = ['r10_ic','daily_excess','top5_delisted','top5_loss10','top5_gain10','top5_unknown']
    w = daily.pivot(index=['year','seed','date'], columns='arm', values=metrics).sort_index()
    base = w.xs(ARMS[0],axis=1,level='arm')
    details, comparisons = [], {}
    for arm in ARMS[1:]:
        test = w.xs(arm,axis=1,level='arm')
        diff = test-base
        diff['delist_effect'] = (-.1*diff.top5_delisted).where(diff.daily_excess.notna())
        diff['other_effect'] = diff.daily_excess-diff.delist_effect
        comparisons[arm] = diff
        for (year,seed), part in diff.groupby(level=['year','seed']):
            row = dict(year=year,seed=seed,arm=arm,days=len(part))
            for field in metrics:
                idx = part.index[part[field].notna()]
                row[field+'_days'] = len(idx)
                for name, data in [('base',base),('new',test),('delta',diff)]:
                    values = data.loc[idx,field]
                    row[field+'_'+name] = values.sum() if field.startswith('top5_') else values.mean()
            details.append(row)
    effects = pd.concat(comparisons,axis=1)
    intervals = []
    for label, frame in [('both',effects), *effects.groupby(level='year')]:
        ci = bootstrap(frame, repeats=10000)
        ci.index.names = ['arm','metric']
        ci['delta'] = frame.groupby(level=['year','seed']).mean().mean()
        intervals.append(ci.reset_index().assign(year=label))
    return pd.DataFrame(details), pd.concat(intervals,ignore_index=True)


def main():
    if (OUT/'complete.json').exists():
        for name, digest in rep.coverage.verify(OUT)['inputs'].items():
            if file_sha(Path(name)) != digest:
                raise ValueError(name)
        print('verified', OUT, flush=True)
        return
    inputs = {str(p): file_sha(p) for p in (Path(__file__), TAIL, TAIL_META,
              Path(ref.__file__), rep.cfg.ROOT/'scripts/eval/audit_r10_k20h.py')}
    for folder in (TAIL.parent, ROOT/'r10_boundary_energy_audit_v1', ROOT/'r10_boundary_exposure_v1'):
        meta = rep.coverage.verify(folder)
        inputs[str(folder/'complete.json')] = file_sha(folder/'complete.json')
        for name, digest in meta['inputs'].items():
            if inputs.setdefault(name,digest) != digest:
                raise ValueError(name)
    for year in YEARS:
        for parent in (BASE,NEW):
            for name, digest in read_json(parent/str(year)/'binding.json')['hashes'].items():
                if inputs.setdefault(name,digest) != digest:
                    raise ValueError(name)
    for name, digest in inputs.items():
        if file_sha(Path(name)) != digest:
            raise ValueError(name)
    frames, rankings, pairs = [], [], []
    for year in YEARS:
        base, new, labels = validate_fold(year)
        d, r, p, used = replay_year(year, base, new, labels)
        frames.append(d); rankings.append(r); pairs.append(p); inputs.update(used)
        print('replayed', year, 'daily', len(d), 'delist ranks', len(r), flush=True)
    daily = pd.concat(frames, ignore_index=True)
    print(daily.groupby(['year','arm','seed']).agg({'ic_abs_diff':['max','mean'],'top200_moved':['max','sum'],'top200_replaced':'sum','top20_replay_match':'mean'}).to_string(), flush=True)
    # Price archived lists and report archived IC. Full-pool replay is used for tail diagnostics.
    # Integrity checks chosen after measuring replay differences, not tests of treatment effects.
    ic_errors = daily.groupby(['year', 'arm', 'seed']).ic_abs_diff.agg(['max', 'mean'])
    if (not daily.top20_replay_match.all() or ic_errors.isna().any().any()
            or ic_errors['max'].max() > 5e-5 or ic_errors['mean'].max() > 1e-6):
        raise ValueError('review replay discrepancies before sealing')
    ranked = pd.concat(rankings, ignore_index=True)
    pair_daily = pd.concat(pairs, ignore_index=True)
    detail = []
    for (year, seed, arm), frame in daily.groupby(['year', 'seed', 'arm']):
        rec = dict(year=year, seed=seed, arm=arm, days=len(frame))
        for metric in ('r10_ic', 'daily_excess'):
            rec[metric] = frame[metric].mean()
        for k in (5, 20, 50, 100):
            for metric in ('excess', 'delisted', 'loss10', 'gain10', 'unknown'):
                col = f'top{k}_{metric}' if metric != 'excess' else f'top{k}_excess'
                rec[f'top{k}_{metric}'] = frame[col].mean() if metric == 'excess' else int(frame[col].sum())
        detail.append(rec)
    detail = pd.DataFrame(detail)
    paired_detail, intervals = paired(daily)
    rank_summary = ranked.groupby(['year','seed','arm','extreme']).agg(
        n=('rank','size'), codes=('code','nunique'), percentile=('percentile','mean'),
        top5=('rank',lambda v:v.le(5).sum()),top20=('rank',lambda v:v.le(20).sum())).reset_index()
    def summarize_pairs(x):
        used = x.loc[x.pairs.gt(0)]
        return pd.Series(dict(days=used.date.nunique(), pairs=int(used.pairs.sum()),
                              day_mean_hit=used.hit.mean(),
                              pair_weighted_hit=np.average(used.hit, weights=used.pairs) if len(used) else np.nan))
    pair_summary = pair_daily.groupby(['year', 'seed', 'arm', 'downside', 'match']).apply(summarize_pairs).reset_index()
    summary = detail.drop(columns='seed').groupby(['year', 'arm']).mean(numeric_only=True).reset_index()
    summary['seed_groups'] = detail.groupby(['year', 'arm']).seed.nunique().to_numpy()
    OUT.mkdir(exist_ok=True)
    outputs = {}
    for name, frame in [('daily.csv', daily), ('seed_summary.csv', detail), ('summary.csv', summary),
                        ('delist_ranks.csv', ranked), ('pair_daily.csv', pair_daily),
                        ('pair_summary.csv', pair_summary), ('block_ci.csv', intervals),
                        ('paired.csv', paired_detail), ('rank_summary.csv', rank_summary)]:
        path = OUT / name
        frame.to_csv(path, index=False)
        outputs[path.name] = file_sha(path)
    write_json(OUT / 'complete.json', dict(complete=True, years=list(YEARS), seeds=list(SEEDS), arms=list(ARMS),
               bootstrap={'kind': 'circular date blocks', 'block_days': 20, 'repeats': 10000},
               inputs=inputs, outputs=outputs))
    print(paired_detail[['year','seed','arm','r10_ic_delta','daily_excess_delta','top5_delisted_delta']].to_string(index=False), flush=True)

    print(intervals[intervals.year.eq('both')].round(6).to_string(index=False), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('high')
    with exclusive_run(train.f.ref.LOCK):
        main()
