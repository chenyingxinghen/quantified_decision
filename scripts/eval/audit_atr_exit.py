"""两折冻结候选和前五名单，复核 ATR 条件退出与十日持有的差异。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from config import pipeline as cfg
from core.eval.fold_archive import file_sha, read_json, write_json
from core.labels.atr_exit import atr_labels, KEY, FIELDS
from core.labels.return_path import build_return_paths, BAR_COLUMNS
from core.models.joint_loss import mature_energy, EV

ROOT = cfg.DATA_DIR / 'experiments/dual_alpha/input_value_v1'
SOURCES = {'mixed': ROOT / 'mixed_loss10', 'mse': ROOT / 'market_context10_replay'}
OUT = ROOT / 'atr_exit_screen_v1'


def archived(source, year, name):
    folder = SOURCES[source]
    manifest = read_json(folder / 'complete.json')
    path = folder / str(year) / name
    if not manifest['complete'] or file_sha(path) != manifest['outputs'][str(path.relative_to(folder))]:
        raise ValueError(path)
    return path


def labels(year):
    k = pd.read_parquet(archived('mixed', year, 'validation_universe.parquet'))
    audit = read_json(archived('mixed', year, 'label_audit.json'))[-1]
    cut = audit['path']['quote_cap']
    quotes = [cfg.CLEAN_DIR / f'daily_{y}.parquet' for y in (year-1, year)]
    b = pd.concat([pd.read_parquet(p, columns=sorted(set(FIELDS).union(BAR_COLUMNS)),
                                   filters=[('date', '<=', cut)]) for p in quotes], ignore_index=True)
    days = pd.Index(sorted(b.date.unique()))
    if days[-1] != cut:
        raise ValueError('incomplete calendar')
    d = atr_labels(k, b, days, cutoff=cut)
    r = build_return_paths(b, days, start=k.date.min(), end=k.date.max(), label_end=cut,
                           horizon=10, terminal_only=True)
    d = d.merge(r[KEY+['r_10']], how='left', on=KEY, validate='1:1')
    energy_file = cfg.LABELS_CAUSAL_DIR / f'labels_causal_{year}.parquet'
    lab = pd.read_parquet(energy_file, columns=[*EV, 'exit_date'])
    d['energy'], audit_e = mature_energy(k, lab, cut)
    if audit_e != audit['energy'] or d.r_10.count() != audit['path']['finite_by_horizon'][-1]:
        raise ValueError('label coverage changed')
    if not d[KEY].equals(k.reset_index(drop=True)) or d.reason.isin(['invalid_atr', 'missing_open']).any():
        raise ValueError('check input quotes')
    d['research_net'] = (1+d.gross)*(1-cfg.SELL_COST)/(1+cfg.BUY_COST)-1
    return d, {str(p): file_sha(p) for p in [*quotes, energy_file]}


def summary(d, year):
    closed = d.dropna(subset=['gross'])
    joint = closed.dropna(subset=['r_10'])
    positive = joint.loc[joint.r_10.gt(0)]
    three = joint.dropna(subset=['energy'])
    ranks = three.groupby('date')[['energy', 'r_10', 'gross']].rank()
    ic = ranks.groupby(three.date).corr().xs('gross', level=1).mean()
    return dict(year=year, candidates=len(d), closed=len(closed), censored=d.reason.eq('censored').sum(),
                no_fill=(~d.filled).sum(), extended=d.extended.sum(), blocked=d.blocked_days.gt(0).sum(),
                matched=len(joint), positive_r10=len(positive), positive_r10_stopped=positive.reason.eq('stop_loss').sum(),
                opposite=(joint.gross*joint.r_10 < 0).mean(), three_labels=len(three),
                energy_exit_rank=ic.energy, r10_exit_rank=ic.r_10, avg_hold=closed.hold.mean(),
                **closed.reason.value_counts().to_dict())


def top5(d, year, seed):
    # 先取封存名单，再查标签。两种口径用相同日期、相同五只，日内池均在双有效集上算。
    metrics = ['r_10', 'gross', 'net', 'research_net']
    pool = d.dropna(subset=metrics).groupby('date')[metrics].mean()
    indexed = d.set_index(KEY)
    scores = {}
    for source in SOURCES:
        for tag, mode in [('on', 'live'), ('off', 'infer_off')]:
            archive = pd.read_parquet(archived(source, year, f'{mode}_s{seed}.parquet'))
            chosen = archive[['date', 'top5']].assign(code=archive.top5.str.split('|')).explode('code')
            if chosen.duplicated(KEY).any() or not chosen.groupby('date').size().eq(5).all():
                raise ValueError('invalid top5')
            rows = indexed.loc[pd.MultiIndex.from_frame(chosen[KEY])].reset_index()
            sums = rows.groupby('date')[metrics].sum(min_count=5) / 5
            original = sums.r_10 - d.groupby('date').r_10.mean()
            np.testing.assert_allclose(original, archive.set_index('date').excess, equal_nan=True, atol=1e-6)
            scores[f'{source}_{tag}'] = sums - pool
    table = pd.concat(scores, axis=1).dropna()
    diffs = {'mixed_on-off': table.mixed_on-table.mixed_off,
             'mse_on-off': table.mse_on-table.mse_off,
             'mixed-mse_on': table.mixed_on-table.mse_on,
             'mixed-mse_off': table.mixed_off-table.mse_off}
    daily = pd.concat(diffs, axis=1)
    daily.columns = ['_'.join(pair) for pair in daily.columns]
    daily.reset_index().to_csv(OUT / f'paired_{year}_s{seed}.csv', index=False)
    return [dict(year=year, seed=seed, days=len(table), comparison=name, **diff.mean().to_dict())
            for name, diff in diffs.items()]


def main():
    OUT.mkdir(exist_ok=False)
    inputs = {str(p): file_sha(p) for p in [Path(__file__), cfg.ROOT/'core/labels/atr_exit.py',
              cfg.ROOT/'core/labels/return_path.py', cfg.ROOT/'core/models/joint_loss.py',
              *(s/'complete.json' for s in SOURCES.values())]}
    summaries, paired = [], []
    for year in (2014, 2018):
        d, files = labels(year)
        inputs.update(files)
        d.to_parquet(OUT/f'labels_{year}.parquet', index=False)
        summaries.append(summary(d, year))
        for seed in (7, 27):
            paired.extend(top5(d, year, seed))
    for name, rows in [('summary', summaries), ('paired', paired)]:
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT/f'{name}.csv', index=False)
        print(frame.to_string(index=False))
    write_json(OUT/'complete.json', dict(complete=True, inputs=inputs,
               outputs={p.name:file_sha(p) for p in OUT.iterdir()}))


if __name__ == '__main__':
    main()
