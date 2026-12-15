"""§34：仅读取 §33 已冻结 JSON 的收益桥接；不推理、不重放、不选模。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/experiments/archive/261210/nn_diagnostics/full33/attempt04'
DEST = ROOT / 'data/experiments/nn_diagnostics/bridge34'
WINDOWS = {'2023-Q3': ('2023-07-01', '2023-09-30', 64),
           '2024-Q4': ('2024-10-01', '2024-12-31', 61)}
MODELS = tuple(f'{arch}_s{seed}' for arch in ('joint', 'rank', 'gbdt') for seed in (7, 27))
MAX_SECONDS = 180
ENGINE_SHA256 = {
    'core/backtest/engine.py': '8d0bff02137e5450b2979c2625bc82e9a1d513dfc043f8d199649f9f1301914b',
    'core/backtest/portfolio.py': '359d5a34df62b6e629863534f49efb16df08ab6f5af1f1864500e0dc4b630ceb',
    'core/backtest/strategies/precomputed_score_strategy.py':
        '828581ef8aa8ade74d3836154b88eb2f6a38cf741466fdb3f4c01cf0a635519f',
}
EXECUTION_SPEC = {'initial_capital': 1., 'max_positions': 5, 'buy_cost': .005, 'sell_cost': .005,
                  'atr_stop': 1, 'atr_target': 3, 'time_stop_days': 7, 'time_stop_min_loss_pct': .15,
                  'account_return_unit': 'percent', 'trade_pnl_pct_unit': 'fraction'}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'非有限数值: {value!r}')
    return float(value)


def equal(actual, expected, label):
    if not math.isclose(number(actual), number(expected), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f'{label}: {actual} != {expected}')


def date_in_window(date, bounds):
    import datetime
    if not isinstance(date, str) or datetime.date.fromisoformat(date).isoformat() != date:
        raise ValueError('日期必须为 ISO 日')
    if not bounds[0] <= date <= bounds[1] <= '2024-12-31':
        raise ValueError(f'日期越过冻结开发窗: {date}')


def account_bridge(model, spec, bounds):
    initial = number(spec['initial_capital'])
    buy, sell = number(spec['buy_cost']), number(spec['sell_cost'])
    if initial != 1 or (buy, sell, spec['max_positions']) != (.005, .005, 5):
        raise ValueError('账户资金、成本或槽位协议漂移')
    curve = model['equity_curve']
    dates = [row[0] for row in curve]
    if len(dates) != bounds[2] or dates != sorted(set(dates)):
        raise ValueError('账户日轴不完整或重复')
    for date, equity in curve:
        date_in_window(date, bounds)
        if number(equity) <= 0:
            raise ValueError('账户权益非正')
    if (dates[0], dates[-1]) != (spec['actual_start'], spec['actual_end']):
        raise ValueError('账户实际日期与曲线不一致')
    equity = dict(curve)
    trades, state, metrics = model['trades'], model['portfolio_state'], model['metrics']
    positions = state['positions']
    if state['position_count'] != len(positions) or len(positions) > spec['max_positions']:
        raise ValueError('末仓槽位或数量异常')
    if metrics['total_trades'] != len(trades):
        raise ValueError('交易计数与明细不一致')
    totals = defaultdict(float)
    reasons = defaultdict(lambda: defaultdict(float))
    holding_days = []
    closed_slot_days = 0
    for trade in trades:
        for field in ('buy_date', 'sell_date'):
            date_in_window(trade[field], bounds)
            if trade[field] not in equity:
                raise ValueError('成交日期不在账户日轴')
        if trade['buy_date'] > trade['sell_date'] or trade['direction'] != 'long':
            raise ValueError('非登记多头交易或买卖日期倒置')
        shares = number(trade['shares'])
        entry, exit_ = number(trade['buy_price']), number(trade['sell_price'])
        if min(shares, entry, exit_) <= 0:
            raise ValueError('交易股数或价格非正')
        buy_value, sell_value = shares * entry, shares * exit_
        gross = sell_value - buy_value
        fee = number(trade['commission'])
        equal(fee, buy * buy_value + sell * sell_value, '单笔报告 commission')
        equal(trade['pnl'], gross - fee, '单笔报告 pnl')
        days = number(trade['holding_days'])
        if days < 0 or days != int(days):
            raise ValueError('持有日数必须为非负整数')
        holding_days.append(days)
        closed_slot_days += dates.index(trade['sell_date']) - dates.index(trade['buy_date'])
        cash_fee = buy_value * buy / (1 - buy) + sell_value * sell
        for key, value in [('closed_buy_notional', buy_value), ('closed_sell_notional', sell_value),
                           ('closed_gross', gross), ('reported_closed_commission', fee),
                           ('reported_closed_pnl', number(trade['pnl'])), ('closed_cash_fee', cash_fee)]:
            totals[key] += value
        reason = reasons[trade['exit_reason']]
        for key, value in [('count', 1), ('holding_days_sum', days), ('gross_pnl', gross),
                           ('cash_fee', cash_fee), ('cash_net_pnl', gross - cash_fee)]:
            reason[key] += value
    end_value = 0.
    for position in positions.values():
        shares = number(position['shares'])
        entry, mark = number(position['entry_price']), number(position['current_price'])
        if min(shares, entry, mark) <= 0:
            raise ValueError('末仓股数或价格非正')
        gross = shares * (mark - entry)
        equal(position['unrealized_pnl'], gross, '末仓未实现损益')
        totals['open_buy_notional'] += shares * entry
        totals['open_gross'] += gross
        end_value += shares * mark
    terminal = number(state['total_value'])
    equal(terminal, number(state['cash']) + end_value, '末仓市值守恒')
    equal(terminal, curve[-1][1], '末权益与净值曲线')
    totals['open_cash_buy_fee'] = totals['open_buy_notional'] * buy / (1 - buy)
    gross = totals['closed_gross'] + totals['open_gross']
    cash_fee = totals['closed_cash_fee'] + totals['open_cash_buy_fee']
    net = terminal - initial
    equal(net, gross - cash_fee, '初始本金到末权益现金损益守恒')
    equal(metrics['total_return'], net / initial, '账户 fraction 收益')
    equal(metrics['total_return_pct'], net / initial * 100, '账户 percent 收益')
    if holding_days:
        equal(metrics['avg_holding_days'], math.fsum(holding_days) / len(holding_days), '平均持有日数')
    expected_reasons = dict(Counter(t['exit_reason'] for t in trades))
    if metrics['exit_reasons'] != expected_reasons:
        raise ValueError('出场原因计数不一致')
    increments = [curve[0][1] - initial, *(b[1] - a[1] for a, b in zip(curve, curve[1:]))]
    equal(math.fsum(increments), net, '逐日权益增量守恒（含首日）')
    first = number(curve[0][1])
    benchmarks = {}
    for name, item in model['benchmark'].items():
        if not item['available']:
            benchmarks[name] = {'available': False}
            continue
        equal(item['strategy']['total_return_pct'], (terminal / first - 1) * 100,
              '基准分析中的策略收益以首笔净值为起点')
        benchmarks[name] = {key: item[key] for key in
                            ('available', 'n_days', 'date_range', 'strategy', 'benchmark',
                             'beta', 'excess_total_pct', 'relative_total_pct')}
    discrepancy = cash_fee - (totals['reported_closed_commission'] + buy * totals['open_buy_notional'])
    return {'initial_capital': initial, 'terminal_equity': terminal,
            'net_pnl_pp_initial': net / initial * 100,
            'same_path_gross_pnl_pp_initial': gross / initial * 100,
            'cash_fee_pp_initial': cash_fee / initial * 100,
            'cash_fee_flips_nonnegative_gross_to_negative_net': gross >= 0 and net < 0,
            'bridge_residual': net - (gross - cash_fee),
            'accounting': {**dict(totals), 'cash_fee_minus_naive_commission_pp_initial': discrepancy * 100 / initial,
                           'buy_fee_formula': 'buy_notional * buy_cost / (1 - buy_cost)',
                           'sell_fee_formula': 'sell_notional * sell_cost',
                           'reported_commission_formula': 'buy_notional * buy_cost + sell_notional * sell_cost'},
            'first_mark': {'equity': first, 'initial_to_first_mark_pp': (first / initial - 1) * 100,
                           'first_to_last_return_pct': (terminal / first - 1) * 100},
            'closed_trades': len(trades), 'closed_avg_holding_days': metrics['avg_holding_days'],
            'closed_trade_slot_utilization_lower_bound': closed_slot_days / (len(dates) * spec['max_positions']),
            'terminal': {'cash': state['cash'], 'position_count': len(positions),
                         'cash_fraction': state['cash'] / terminal},
            'exit_reasons': {name: dict(values) for name, values in reasons.items()},
            'blocked_open_limit_up': model['blocked_open_limit_up'], 'blocked_exits': model['blocked_exits'],
            'benchmark_scope': '首笔净值到末笔；不含初始本金到首笔净值的成本变化',
            'benchmarks': benchmarks}


def run(source=SOURCE):
    started = time.perf_counter()
    hashes = {}

    def read(name):
        if time.perf_counter() - started > MAX_SECONDS:
            raise TimeoutError('冻结桥接超过180秒，不发布完整报告')
        path = source / name
        if path.is_symlink() or path.stat().st_size > 10 * 2**20:
            raise ValueError('不接受链接或超预算 JSON')
        data = path.read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    complete, report = read('complete.json'), read('report.json')
    if complete['report_sha256'] != hashes['report.json']:
        raise ValueError('完成清单与报告 SHA256 不一致')
    selection = read('selection.json')
    if (report['protocol'] != 'section33_full_training' or set(report['windows']) != set(WINDOWS)
            or report['selection_sha256'] != hashes['selection.json']
            or (selection['recipe'], selection['passes']) != ('constant', 4.0)
            or report['tilt_costs'] != [.0008, .0013] or report['account_costs'] != [.005, .005]):
        raise ValueError('§33 窗口、选模或成本协议不一致')
    windows = {}
    engine_hashes = None
    for window, bounds in WINDOWS.items():
        account, tilt = read(f'account_{window}.json'), read(f'tilt_{window}.json')['tilt']
        frozen = report['windows'][window]
        if frozen['account'] != account or frozen['tilt'] != tilt:
            raise ValueError('独立账户/倾斜 JSON 与冻结报告不一致')
        spec = account['spec']
        current_hashes = spec['engine_sha256']
        if (any(spec.get(key) != value for key, value in EXECUTION_SPEC.items())
                or any(current_hashes.get(key) != value for key, value in ENGINE_SHA256.items())
                or (engine_hashes is not None and current_hashes != engine_hashes)):
            raise ValueError('跨窗引擎 SHA 或冻结账户执行协议漂移')
        engine_hashes = current_hashes
        if (account['protocol'] != 'production_account' or (spec['start'], spec['end'], spec['trading_days']) != bounds
                or set(account['models']) != set(MODELS) or set(tilt) != set(MODELS)):
            raise ValueError('双窗六模型矩阵或日数不完整')
        cells = {}
        reference_dates = None
        for name in MODELS:
            model = account['models'][name]
            dates = [row[0] for row in model['equity_curve']]
            if reference_dates is not None and dates != reference_dates:
                raise ValueError('同窗六模型账户日轴不一致')
            reference_dates = dates
            if (model['coverage'] != 'full' or model['score_days'] != bounds[2]
                    or model['sessions_without_scores'] or model['source']['seed'] != int(name.split('_s')[1])):
                raise ValueError('完整候选覆盖、seed 或分数日数不一致')
            top = tilt[name]['widths']['top5']
            ic = tilt[name]['rank_ic']['widths']['top5']
            if top['days'] != bounds[2] - 2 or ic['days'] != bounds[2] - 2:
                raise ValueError('tilt/IC 成熟收益日数与冻结窗口不符')
            for value in [ic['mean'], *ic['ci95'], top['active']['mean_pp'], top['net_active']['mean_pp']]:
                number(value)
            same_cost = 100 * (spec['buy_cost'] * number(top['turnover_buy'])
                               + spec['sell_cost'] * number(top['turnover_sell']))
            cells[name] = {'tilt_same_path_account_cost_approx': {
                               'cost_pp_per_day': same_cost,
                               'net_pp_per_day': number(top['gross']['mean_pp']) - same_cost,
                               'net_active_pp_per_day': number(top['active']['mean_pp']) - same_cost,
                               'caveat': '仅将冻结 tilt 权重的买卖换手按账户费率重标；原字段已四舍五入。'
                                         '不是严格现金费公式，不是账户回放，也不能用于选型或区间检验。'},
                           'tilt_top5': {'weighted_ic': ic, 'gross_active': top['active'],
                                        'net_active': top['net_active'], 'gross': top['gross'],
                                        'net': top['net'], 'cost_pp_per_day': top['cost_pp_per_day'],
                                        'effective_n': top['effective_n'], 'days': top['days']},
                           'account': account_bridge(model, spec, bounds)}
        windows[window] = cells
    cells = [cell['account'] for values in windows.values() for cell in values.values()]
    elapsed = time.perf_counter() - started
    if elapsed > MAX_SECONDS:
        raise TimeoutError('冻结桥接超过180秒，不发布完整报告')
    return {'protocol': 'section34_frozen_json_bridge', 'source': source.relative_to(ROOT).as_posix(),
            'source_sha256': hashes, 'code_sha256': digest(Path(__file__)),
            'budget_seconds': MAX_SECONDS, 'elapsed_seconds': elapsed, 'windows': windows,
            'audit': {'cells': len(cells), 'all_cash_bridges_pass': True,
                      'max_abs_bridge_residual': max(abs(c['bridge_residual']) for c in cells),
                      'negative_accounts': sum(c['net_pnl_pp_initial'] < 0 for c in cells),
                      'nonnegative_same_path_gross_accounts': sum(c['same_path_gross_pnl_pp_initial'] >= 0 for c in cells),
                      'blocked_open_limit_up_total': sum(c['blocked_open_limit_up'] for c in cells),
                      'blocked_exits_total': sum(c['blocked_exits'] for c in cells)},
            'limitations': [
                'same_path_gross 是已实际发生的数量/成交路径加回现金费用，不是零成本反事实回放。',
                'tilt 为单日开盘收益的梯队权重估计量；账户为槽位、ATR/时间退出与现金路径，不能直接相减。',
                '报告 commission 与实际现金买费口径有差异，仅取证，不修改原引擎或旧报告。',
                '缺少逐日仓位/现金和末仓入场日期，完整资金利用率、未成交机会及执行滑点不可识别。',
                '退出原因分组是事后描述，不能识别改变退出规则的因果收益。',
                '不按账户结果选择结构、seed、成本、宽度、训练步数或退出规则；不产生生产晋级结论。']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='尚不存在的 JSON；缺省仅输出，不落盘')
    args = parser.parse_args()
    if args.out and (args.out.suffix != '.json' or args.out.exists() or args.out.is_symlink()):
        raise ValueError('--out 必须是尚不存在的 JSON 文件')
    if args.out and (args.out.resolve().parent != DEST.resolve()):
        raise ValueError('--out 只能在本项目 bridge34 下，不写归档或外部项目')
    result = run()
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.out:
        DEST.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf-8') as stream:
            stream.write(text)
        print(f'{args.out}: {json.dumps(result["audit"], ensure_ascii=False)}')
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
