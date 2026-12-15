"""E：复用 D 的封存日表与成交，诊断跨年迁移及执行缺口。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd

from config import pipeline as cfg
from config.research import DIAGNOSTIC_REUSED_YEARS, DIAGNOSTIC_SEEDS, DIAGNOSTIC_YEARS
from core.data.research import dev_file
from core.eval.fold_archive import file_sha, read_json, write_json
from core.eval.model_diagnostics import _annual_interval
from scripts.eval.evaluate_technical_ablation import EVAL_FILES, paired_table
from scripts.experiments.train_technical_ablation import COMPARISONS, OUT as D, ROOT, verify_files

OUT = ROOT/'stage_e_diagnosis_v1'
AXES = {'market_sign': ('down', 'nonnegative'), 'volatility': ('low', 'high'),
        'industry_dispersion': ('low', 'high')}


def market_states(market, industry):
    m = market.set_index('date').sort_index()['mkt_ret_ew']
    spread = industry.groupby('date').industry_return.std(ddof=0)
    spread = spread.where(industry.groupby('date').industry_return.count().ge(2)).reindex(m.index)
    vol = m.rolling(20, min_periods=16).std()
    states = pd.DataFrame({'market_sign': m.ge(0).map({True: 'nonnegative', False: 'down'}).where(m.notna())})
    for label, series in (('volatility', vol), ('industry_dispersion', spread)):
        past = series.shift(1).rolling(252, min_periods=126).median()
        states[label] = series.ge(past).map({True: 'high', False: 'low'}).where(series.notna() & past.notna())
    return states


def year_profile(yearly):
    sub = yearly.loc[~yearly.index.isin(DIAGNOSTIC_REUSED_YEARS)]
    return {'full': _annual_interval(yearly), 'without_reused': _annual_interval(sub),
            'by_year': {int(y): float(x) for y, x in yearly.dropna().items()}}


def profile(daily):
    grouped = daily.groupby(level='year')
    return year_profile(grouped.mean()) | {'days_by_year': grouped.count().to_dict()}


def assess(daily, execution, states, slots):
    table = paired_table(daily.loc[daily.horizon.eq(10)], 'top5_excess')
    occupancy = paired_table(execution, 'positions').reindex(table.index)
    states = states.reindex(table.index.get_level_values('date')).set_axis(table.index)
    if not occupancy.notna().all().all() or (occupancy > slots).any().any():
        raise ValueError('missing or invalid archived slot counts')
    cols = {arm: table[arm].mean(axis=1, skipna=False) for arm in ('D0', 'D1', 'D2')}
    pair = {f'{a}_minus_{b}': table[a] - table[b] for a, b in COMPARISONS}
    cols |= {name: seeds.mean(axis=1, skipna=False) for name, seeds in pair.items()}
    measured = {}
    for label, arms in AXES.items():
        masked = {state: {name: profile(series.where(states[label].eq(state))) for name, series in cols.items()}
                  for state in arms}
        before, after = (pd.DataFrame({name: r['by_year'] for name, r in masked[state].items()}) for state in arms)
        masked['second_minus_first'] = {name: year_profile(after[name]-before[name]) for name in cols}
        measured[label] = masked
    vacancies = {}
    for a, b in COMPARISONS:
        name = f'{a}_minus_{b}'
        seeds = pair[name]
        available = seeds.where(occupancy[b].lt(slots))
        annual = available.groupby(level='year').mean().mean(axis=1, skipna=False)
        n = available.groupby(level='year').count()
        vacancies[name] = year_profile(annual) | {'days_by_seed_year': n.to_dict(),
            'all_days': profile(cols[name]), 'n_paired_seed_days': int(n.to_numpy().sum())}
    return measured, vacancies


def trade_profiles(trades, annual, costs, hold):
    buy, sell = costs
    net = trades['net_return']
    marks = trades.assign(gross_return=(1 + net)*(1 + buy)/(1 - sell) - 1, delayed=trades.hold.gt(hold))
    yearly = (marks.groupby(['year', 'model']).agg(trades=('hold', 'size'), gross=('gross_return', 'mean'),
              net=('net_return', 'mean'), delayed_share=('delayed', 'mean'), closed_cost_cash=('cost_cash', 'sum'))
              .join(annual.set_index(['year', 'model'])))
    return yearly.reset_index().assign(arm=lambda x: x.model.str.split('_s').str[0]).groupby('arm').mean(
        numeric_only=True).drop(columns='year').to_dict('index')


def main():
    product = dev_file(OUT/'diagnosis.json')
    if product.exists():
        raise FileExistsError(product)
    summary = read_json(dev_file(D/'summary.json'))
    if tuple(summary['years']) != DIAGNOSTIC_YEARS or any(
            file_sha(D/f'{n}.json') != summary[f'{n}_sha256'] for n in ('protocol', 'sources')):
        raise ValueError('D must be fully evaluated under its sealed protocol')
    contract_file = dev_file(ROOT/'stage_ab_v1/protocol.json')
    contract = read_json(contract_file)['execution']
    market_file = dev_file(cfg.CLEAN_DIR/'market_daily.parquet')
    industry_file = dev_file(cfg.INDUSTRY_FEATURE_PANEL)
    registered = read_json(D/'sources.json')
    if any(file_sha(p) != registered[p.relative_to(cfg.ROOT).as_posix()] for p in (market_file, contract_file)):
        raise ValueError('market calendar or execution contract changed')
    manifest_files = [dev_file(D/str(y)/'evaluation.json') for y in DIAGNOSTIC_YEARS]
    src_paths = (Path(__file__).resolve(), D/'summary.json', contract_file, market_file, industry_file, *manifest_files)
    metadata = {
        'id': OUT.name, 'years': list(DIAGNOSTIC_YEARS), 'seeds': list(DIAGNOSTIC_SEEDS),
        'axes': {k: list(v) for k, v in AXES.items()}, 'vol': 'trailing 20 market days, min16, including T',
        'industry_dispersion': 'population std of at least two observed industry returns on T',
        'cutpoints': '252-day prior median, min126, excluding T; ties in high, zero in nonnegative',
        'vacancy': 'per seed, compare on days when reference account has <slots at T; seed means equal per year',
        'execution': contract, 'selection': 'diagnostic only, no filter, model refit or promotion',
        'sources': {p.relative_to(cfg.ROOT).as_posix(): file_sha(p) for p in src_paths},
    }
    OUT.mkdir(exist_ok=True)
    protocol = OUT/'protocol.json'
    if protocol.exists():
        if read_json(protocol) != metadata:
            raise ValueError('diagnosis protocol changed, use a new version')
    else:
        write_json(protocol, metadata)
    dates = [('date', '<=', cfg.SPLIT['val_end'])]
    market = pd.read_parquet(market_file, columns=['date', 'mkt_ret_ew'], filters=dates)
    industry = pd.read_parquet(industry_file, columns=['date', 'industry_return'], filters=dates)
    daily, execution, trades, accounts = [], [], [], []
    for path in manifest_files:
        m = read_json(path)
        if m['binding']['fold_sha256'] != file_sha(path.parent/'complete.json'):
            raise ValueError('evaluation not bound to verified D fold')
        verify_files(path.parent, m, EVAL_FILES)
        daily.append(pd.read_parquet(path.parent/'daily.parquet'))
        execution.append(pd.read_parquet(path.parent/'execution_daily.parquet'))
        trades.append(pd.read_parquet(path.parent/'trades.parquet'))
        accounts.extend({'year': int(path.parent.name), 'model': model, **stats}
                        for model, stats in read_json(path.parent/'execution.json').items())
    states, vacancies = assess(pd.concat(daily), pd.concat(execution), market_states(market, industry), contract['slots'])
    fills = trade_profiles(pd.concat(trades), pd.DataFrame(accounts),
                           (contract['buy_cost'], contract['sell_cost']), contract['hold_market_days'])
    write_json(product, {'protocol_sha256': file_sha(protocol), 'states': states,
                         'vacancy_opportunities': vacancies, 'closed_trades_and_account': fills})
    print(product, flush=True)


if __name__ == '__main__':
    main()
