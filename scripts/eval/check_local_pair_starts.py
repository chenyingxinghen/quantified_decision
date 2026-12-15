"""冻结选股分数，只移动现金账户的首次信号日；不用于重选模型。"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

from config import pipeline as cfg
from config.research import DIAGNOSTIC_SEEDS, KEY, TOP_K
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.trend_alignment import replay_proxy
from scripts.experiments.fit_four_target_fusion import FIT_END, ROOT, read_bars
from scripts.experiments.fit_local_pair import ARMS, OUT as SOURCE, archive_file, checked

OUT = ROOT/'local_pair_starts_v1'


def top_picks(frame, arm):
    ranked = frame[[*KEY, arm]].sort_values(['date', arm, 'code'], ascending=[True, False, True],
        key=lambda col: col.astype(object) if isinstance(col.dtype, pd.CategoricalDtype) else col)
    return ranked.groupby('date', sort=False, observed=True).head(TOP_K)[KEY]


def offset_accounts(bars, days, picks, execution):
    horizon = execution['hold_market_days']
    if len(days) < horizon or sorted(picks.date.unique()) != days:
        raise ValueError('incomplete account calendar')
    # 只缩窄报价表，不从缩窄后的报价反推市场日历或选股顺序。
    quotes = bars.loc[bars.code.isin(picks.code.unique())]
    for offset in range(horizon):
        axis = days[offset:]
        daily, trades, stats = replay_proxy(quotes.loc[quotes.date.ge(axis[0])], axis,
            picks.loc[picks.date.ge(axis[0])], slots=execution['slots'], hold=horizon,
            buy_cost=execution['buy_cost'], sell_cost=execution['sell_cost'])
        yield offset, daily, trades, stats


def summarize(accounts):
    net = accounts.pivot(index=['window', 'offset', 'seed'], columns='arm', values='net_return')
    delta = net.drop(columns='rank_only').sub(net.rank_only, axis=0)
    if delta.isna().any().any() or not delta.groupby(['window', 'offset']).size().eq(len(DIAGNOSTIC_SEEDS)).all():
        raise ValueError('unpaired sensitivity accounts')
    means = delta.groupby(['window', 'offset']).mean()
    summary = {}
    for window, rows in means.groupby(level='window'):
        summary[window] = {arm: {'offsets': len(rows), 'wins': int(values.gt(0).sum()),
            'median_delta': float(values.median()), 'min_delta': float(values.min()), 'max_delta': float(values.max())}
            for arm, values in rows.items()}
    return means.reset_index(), summary


def main():
    if (OUT/'summary.json').is_file():
        result = read_json(OUT/'summary.json')
        for name, digest in result['files'].items():
            checked(OUT/name, digest)
        checked(SOURCE/'summary.json', result['source_sha256'])
        print('Verified', OUT/'summary.json', flush=True)
        return
    src = read_json(SOURCE/'summary.json')
    spec = read_json(archive_file(SOURCE, src, 'protocol.json'))
    proxy = 'core/eval/trend_alignment.py'
    checked(cfg.ROOT/proxy, spec['source_sha256'][proxy])
    source_sha = file_sha(SOURCE/'summary.json')
    OUT.mkdir(exist_ok=False)
    write_json(OUT/'protocol.json', {'source_sha256': source_sha, 'code_sha256': file_sha(Path(__file__)),
        'offsets': list(range(spec['execution']['hold_market_days'])), 'seeds': list(DIAGNOSTIC_SEEDS),
        'arms': list(ARMS), 'execution': spec['execution'], 'scope': 'descriptive paired sensitivity only, no selection'})
    accounts, paths, deals = [], [], []
    for year, window in [(2023, 'tune_2023H2'), (2024, 'replay_2024')]:
        checked(cfg.CLEAN_DIR/f'daily_{year}.parquet', src['quote_sha256'][f'data/clean/daily_{year}.parquet'])
        bars = read_bars(year)
        if year == 2023:
            bars = bars.loc[bars.date.gt(FIT_END)]
        days = sorted(bars.date.unique())
        for seed in DIAGNOSTIC_SEEDS:
            prefix = f's{seed}/{window}/'
            scores = pd.read_parquet(archive_file(SOURCE, src, prefix+'scores.parquet'), columns=[*KEY, *ARMS])
            for arm in ARMS:
                picks = top_picks(scores, arm)
                for offset, daily, trades, stats in offset_accounts(bars, days, picks, spec['execution']):
                    if offset == 0:
                        reference = pd.read_parquet(archive_file(SOURCE, src, prefix+arm+'_daily.parquet'))
                        pd.testing.assert_frame_equal(daily, reference[daily.columns], check_exact=True)
                        reference = pd.read_parquet(archive_file(SOURCE, src, prefix+arm+'_trades.parquet'))
                        pd.testing.assert_frame_equal(trades, reference, check_exact=True)
                    ident = dict(window=window, seed=seed, arm=arm, offset=offset)
                    eq = np.r_[1., daily.equity.to_numpy()]
                    accounts.append({**ident, 'start': days[offset], 'end': days[-1], 'net_return': float(eq[-1]-1),
                        'max_drawdown': float((1-eq/np.maximum.accumulate(eq)).max()), 'closed_trades': len(trades), **stats})
                    paths.append(daily.assign(**ident))
                    deals.append(trades.assign(**ident))
            print(window, seed, 'complete', flush=True)
    accounts = pd.DataFrame(accounts)
    paired, summary = summarize(accounts)
    for name, frame in [('accounts', accounts), ('paired_offsets', paired), ('daily', pd.concat(paths)), ('trades', pd.concat(deals))]:
        frame.to_parquet(OUT/f'{name}.parquet', index=False)
    files = {p.name: file_sha(p) for p in OUT.iterdir() if p.is_file()}
    write_json(OUT/'summary.json', {'results': summary, 'source_sha256': source_sha, 'files': files})
    print(summary, flush=True)


if __name__ == '__main__':
    main()
