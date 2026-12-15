from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, t

from config import pipeline as cfg
from config.research import (DIAGNOSTIC_ARMS as ARMS, DIAGNOSTIC_COMPARISONS as COMPARISONS,
                             DIAGNOSTIC_COST as COST, DIAGNOSTIC_ID, DIAGNOSTIC_REUSED_YEARS as REUSED,
                             DIAGNOSTIC_SEEDS as SEEDS, DIAGNOSTIC_WIDTHS as WIDTHS,
                             DIAGNOSTIC_YEARS as YEARS, KEY)
from core.eval.fixed_holding import fixed_slot_returns
from core.eval.fold_archive import archive_path, arm_names, checked_files, file_sha, read_arm, read_json
from core.eval.tilt import _block_boot
from core.eval.weighted_ic import alpha_for_width, weighted_rank_ic

BLOCK_DAYS, REPS, BOOT_SEED = 10, 2000, 42
PRIMARY = 'top5_net'
DIAGNOSTICS = ('top20_net', 'top50_net', 'top100_net', 'rank_ic', 'weighted_ic5')


def benjamini_hochberg(pvalues: dict[str, float | None]) -> dict[str, float | None]:
    valid = sorted((p, key) for key, p in pvalues.items() if p is not None and np.isfinite(p))
    out = dict.fromkeys(pvalues)
    running = 1.
    for i in range(len(valid), 0, -1):
        p, key = valid[i - 1]
        running = min(running, p * len(valid) / i)
        out[key] = float(running)
    return out


def _annual_interval(year_means: pd.Series) -> dict:
    x = year_means.dropna().to_numpy(dtype=float)
    mean = float(x.mean()) if len(x) else None
    stats = {'years': len(x), 'mean': mean, 'positive_years': int((x > 0).sum()),
             'negative_years': int((x < 0).sum()), 'ci95': None, 'p': None, 'mde80': None}
    if len(x) > 1:
        se = float(x.std(ddof=1) / np.sqrt(len(x)))
        critical = t.ppf(.975, len(x) - 1)
        half = float(critical * se)
        stats.update(ci95=[mean - half, mean + half],
                     p=float(2 * t.sf(abs(mean / se), len(x) - 1)) if se else float(mean == 0),
                     mde80=float((critical + norm.ppf(.8)) * se))
    return stats


def evaluate_scores(universe: pd.DataFrame, predictions: dict[str, np.ndarray], year: int):
    if universe.empty or universe.duplicated(KEY).any() or universe[KEY].isna().any().any():
        raise ValueError('候选表为空或日期/证券键重复、缺失')
    if list(universe[KEY].sort_values(KEY).index) != list(universe.index):
        raise ValueError('归档候选未按日期及六位代码排序')
    keys = arm_names()
    if set(predictions) != set(keys) or any(p.shape != (len(universe),) or not np.isfinite(p).all()
                                          for p in predictions.values()):
        raise ValueError('模型分数未覆盖相同候选行')
    days, sizes = np.unique(universe['date'].to_numpy(), return_counts=True)
    ends = sizes.cumsum()
    truth = universe['r1'].to_numpy(dtype=float)
    rows, overlaps = [], []
    width_alpha = alpha_for_width(min(5, int(np.median(sizes))), int(np.median(sizes)))
    for dt, start, end in zip(days, ends - sizes, ends, strict=True):
        sl = slice(start, end)
        y = truth[sl]
        known = np.isfinite(y)
        yr = rankdata(y[known])
        pool = float(y[known].mean()) if known.any() else np.nan
        ensemble = {}
        for arm in ARMS:
            scores = np.column_stack([predictions[f'{arm}_s{seed}'][sl] for seed in SEEDS])
            ids = np.argsort(-scores, axis=0, kind='stable')
            overlap = {'year': year, 'date': dt, 'family': arm}
            for k in WIDTHS:
                overlap[f'top{k}'] = len(np.intersect1d(ids[:k, 0], ids[:k, 1], assume_unique=True)) / min(k, len(y))
            overlaps.append(overlap)
            ensemble[f'{arm}_ensemble'] = rankdata(scores, axis=0).mean(axis=1) / len(y)
        daily_scores = {k: predictions[k][sl] for k in keys} | ensemble
        for name, score in daily_scores.items():
            order = np.argsort(-score, kind='stable')
            gross, net, coverage, n = fixed_slot_returns(y[order], WIDTHS, *COST)
            record = {'year': year, 'date': dt, 'model': name, 'pool_n': len(y), 'pool_gross': pool,
                      'pool_observable': int(known.sum()), 'rank_ic': np.nan, 'weighted_ic5': np.nan}
            sr = rankdata(score[known])
            if (len(yr) >= 20 and sr.min() < sr.max() and yr.min() < yr.max()):
                record['rank_ic'] = float(np.corrcoef(sr, yr)[0, 1])
                order_known = order[known[order]]
                record['weighted_ic5'] = weighted_rank_ic(np.arange(1, len(yr) + 1), y[order_known], width_alpha)
            for i, k in enumerate(WIDTHS):
                record.update({f'top{k}_gross': gross[i], f'top{k}_net': net[i], f'top{k}_coverage': coverage[i],
                               f'top{k}_observable': n[i], f'top{k}_excess': gross[i] - pool,
                               f'top{k}_low_fee_net': gross[i] - coverage[i] * (cfg.BUY_COST + cfg.SELL_COST)})
            rows.append(record)
    return pd.DataFrame(rows), pd.DataFrame(overlaps)


def _daily_intervals(deltas: pd.Series) -> dict:
    year_blocks = {}
    for year, part in deltas.groupby(level='year'):
        x = part.dropna().to_numpy(dtype=float)
        if len(x):
            boots = _block_boot(x, BLOCK_DAYS, REPS, BOOT_SEED + int(year))
            year_blocks[int(year)] = (len(x), float(x.mean()), boots - boots.mean())
    n = sum(b[0] for b in year_blocks.values())
    avg = sum(size * mean for size, mean, _ in year_blocks.values()) / n
    boot = sum(size * dev for size, _, dev in year_blocks.values()) / n
    se = float(boot.std(ddof=1))
    mde = (norm.ppf(.975) + norm.ppf(.8)) * se
    return {'days': n, 'mean': float(avg), 'se': se, 'mde80': float(mde),
            'ci95': (avg + np.quantile(boot, [.025, .975])).tolist(),
            'years': {year: {'days': size, 'mean': mean, 'ci95': (mean + np.quantile(dev, [.025, .975])).tolist()}
                      for year, (size, mean, dev) in year_blocks.items()}}


def analyze_daily(daily: pd.DataFrame, *, complete: bool) -> dict:
    actual = daily.loc[daily['model'].isin(arm_names())].copy()
    actual[['family', 'seed']] = actual['model'].str.rsplit('_s', n=1, expand=True)
    wide = actual.pivot(index=['year', 'date'], columns=['family', 'seed'], values=[PRIMARY, *DIAGNOSTICS])
    effects = {PRIMARY: {}, 'diagnostics': {}}
    for metric in (PRIMARY, *DIAGNOSTICS):
        target = effects[PRIMARY] if metric == PRIMARY else effects['diagnostics']
        for left, right in COMPARISONS:
            pairs = wide[metric][left] - wide[metric][right]
            delta = pairs.mean(axis=1, skipna=False)
            annual = delta.groupby(level='year').mean()
            name = f'{left}_minus_{right}' if metric == PRIMARY else f'{metric}:{left}_minus_{right}'
            record = {'by_year': annual.to_dict(), 'annual': _annual_interval(annual),
                      'without_reused': _annual_interval(annual.loc[~annual.index.isin(REUSED)])}
            if metric == PRIMARY:
                record['seed_by_year'] = pairs.groupby(level='year').mean().to_dict()
                record['daily'] = _daily_intervals(delta)
            target[name] = record
    for group in effects.values():
        qs = benjamini_hochberg({k: v['annual']['p'] for k, v in group.items()})
        for name, record in group.items():
            record['q'] = qs[name]
    effects['decision'] = decide(effects[PRIMARY], complete=complete)
    return effects


def decide(primary: dict, *, complete: bool) -> dict:
    if not complete:
        return {'verdict': 'INCOMPLETE', 'direction': '年度折未齐；只作描述，不推断胜负。'}
    stable = {}
    for name, r in primary.items():
        a, clean = r['annual'], r['without_reused']
        sign = 'positive' if a['mean'] > 0 else 'negative'
        if a['years'] == 13 and clean['years'] == 11 and a['ci95'][0] * a['ci95'][1] > 0 and r['q'] < .05:
            if a[f'{sign}_years'] >= 10 and clean[f'{sign}_years'] >= 9:
                stable[name] = sign
    if all(stable.get(f'gbdt_minus_{arm}') == 'positive' for arm in ('mlp', 'joint_static', 'joint')):
        verdict, direction = 'GBDT_WINS_NEURAL', '树在同特征及完整四路都占优；优先定位 NN 训练拟合与时间泛化的差距。'
    elif stable.get('mlp_minus_joint') == 'positive':
        verdict, direction = 'MLP_WINS_FULL_JOINT', '以静态 MLP 为锚，先核对完整/静态差，定位四支路读出与融合是否损害泛化。'
    elif stable.get('joint_minus_joint_static') == 'positive' and not stable.get('gbdt_minus_joint') == 'positive':
        verdict, direction = 'CONTEXT_NET_INCREMENT', '至少本配方的上下文有跨年净增量；下一步定位增量来自哪个点时输入，不改执行规则。'
    elif stable:
        verdict, direction = 'MIXED', '只复核通过跨年门的对照；不从单项诊断挑赢家。'
    else:
        verdict, direction = 'NO_STABLE_WINNER', '没有检出稳定赢家，不等于模型等价；先看费前超额、宽度与头部稳定，再区分 R1 信息和成本约束。'
    return {'verdict': verdict, 'direction': direction, 'stable': stable}


def _load_fold(root: Path, year: int, run_binding: dict):
    folder = archive_path(root / str(year))
    manifest = read_json(archive_path(folder / 'complete.json'))
    panel = archive_path(folder / 'panel.json')
    panel_manifest = read_json(panel)
    if manifest != panel_manifest['dates'] | run_binding | {'panel_sha256': file_sha(panel)}:
        raise ValueError(f'{year} 折归档与运行协议或候选不一致')
    if (manifest['year'] != year or not manifest['train_cut'] <= manifest['train_label_max_date'] < manifest['test_first']
            or not manifest['test_first'] <= manifest['test_last_signal'] < manifest['test_quote_end'] <= f'{year}-12-31'):
        raise ValueError(f'{year} 折界不合法')
    checked_files(folder, panel_manifest['files'])
    universe = pd.read_parquet(archive_path(folder / 'universe.parquet'), columns=[*KEY, 'r1'])
    if (len(universe) != manifest['test_rows'] or universe['date'].nunique() != manifest['test_days']
            or universe['date'].min() != manifest['test_first'] or universe['date'].max() != manifest['test_last_signal']
            or not universe['date'].str.startswith(f'{year}-').all()):
        raise ValueError(f'{year} 候选表越界或覆盖不符')
    prediction = {name: read_arm(folder, name, manifest, with_scores=True)[1] for name in arm_names()}
    return manifest, *evaluate_scores(universe, prediction, year)


def summarize_stage12(root: Path, *, partial: bool = False, log=print):
    root = archive_path(root)
    years = [y for y in YEARS if archive_path(root / str(y) / 'complete.json').is_file()]
    if not years or (years != list(YEARS) and not partial):
        raise ValueError(f'阶段2尚未完成，未封存年度折：{sorted(set(YEARS) - set(years))}')
    protocol = archive_path(root / 'protocol.json')
    spec = read_json(protocol)
    if spec['id'] != DIAGNOSTIC_ID or spec['years'] != list(YEARS) or spec['oos_access'] is not False:
        raise ValueError('不是本轮开发期年度协议')
    run_binding = {'protocol_sha256': file_sha(protocol), 'sources_sha256': file_sha(archive_path(root / 'sources.json'))}
    manifests, frames, overlaps = [], [], []
    for year in years:
        log(f'读取和校验 {year} 封存分数')
        m, d, o = _load_fold(root, year, run_binding)
        manifests.append(m)
        frames.append(d)
        overlaps.append(o)
    daily = pd.concat(frames, ignore_index=True)
    overlap = pd.concat(overlaps, ignore_index=True)
    results = analyze_daily(daily, complete=years == list(YEARS))
    summary = {'protocol': DIAGNOSTIC_ID, **run_binding, 'years': years, 'years_reused_for_selection': list(REUSED),
               'return_unit': 'fraction', 'primary_cost': dict(zip(('buy', 'sell'), COST, strict=True)),
               'sensitivity_cost': {'buy': cfg.BUY_COST, 'sell': cfg.SELL_COST},
               'block_days': BLOCK_DAYS, 'bootstrap_reps': REPS, 'days': int(daily['date'].nunique()),
               'folds': manifests, **results,
               'models': daily.drop(columns='date').groupby('model').mean(numeric_only=True).drop(columns='year').to_dict('index'),
               'models_by_year': daily.drop(columns='date').groupby(['year', 'model']).mean(numeric_only=True).reset_index().to_dict('records'),
               'topk_seed_overlap': overlap.drop(columns='date').groupby(['year', 'family']).mean(numeric_only=True).reset_index().to_dict('records')}
    return summary, daily, overlap
