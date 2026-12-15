"""冻结 JSON 桥接的无行情、无 Torch 合成审计。"""
import copy
import datetime as dt
import hashlib
import json

import pytest

from scripts.experiments import return_path_frozen_bridge as bridge


def synthetic(bounds=bridge.WINDOWS['2023-Q3'], *, closed=True, opened=True):
    start = dt.date.fromisoformat(bounds[0])
    dates = []
    while len(dates) < bounds[2]:
        if start.weekday() < 5:
            dates.append(start.isoformat())
        start += dt.timedelta(days=1)
    buy, sell = .005, .005
    trades = []
    if closed:
        entry, exit_ = .199, .22
        commission = buy * entry + sell * exit_
        trades.append({'stock_code': '000001', 'direction': 'long', 'buy_date': dates[1],
                       'sell_date': dates[3], 'buy_price': entry, 'sell_price': exit_, 'shares': 1.,
                       'commission': commission, 'pnl': exit_ - entry - commission,
                       'holding_days': 2, 'exit_reason': 'take_profit'})
    positions = {}
    if opened:
        positions['000002'] = {'shares': 1., 'entry_price': .0995, 'current_price': .09,
                               'unrealized_pnl': .09 - .0995, 'holding_days': 1}
    gross = (.22 - .199 if closed else 0.) + (.09 - .0995 if opened else 0.)
    fees = ((.199 * buy / (1 - buy) + .22 * sell) if closed else 0.)
    fees += .0995 * buy / (1 - buy) if opened else 0.
    terminal = 1 + gross - fees
    first = 1 - (.001 if closed else 0.) - (.0005 if opened else 0.)
    curve = [[date, first + (terminal - first) * i / (len(dates) - 1)] for i, date in enumerate(dates)]
    state = {'cash': terminal - (.09 if opened else 0.), 'total_value': terminal,
             'position_count': len(positions), 'positions': positions}
    model = {'source': {'seed': 7}, 'coverage': 'full', 'score_days': bounds[2],
             'sessions_without_scores': [], 'trades': trades, 'portfolio_state': state,
             'equity_curve': curve, 'blocked_open_limit_up': 0, 'blocked_exits': 0,
             'metrics': {'total_trades': len(trades), 'total_return': terminal - 1,
                         'total_return_pct': (terminal - 1) * 100, 'avg_holding_days': 2 if closed else 0,
                         'exit_reasons': {'take_profit': 1} if closed else {}},
             'benchmark': {'equal_weight': {'available': True, 'n_days': len(dates) - 1,
                           'date_range': [dates[1], dates[-1]],
                           'strategy': {'total_return_pct': (terminal / first - 1) * 100},
                           'benchmark': {'total_return_pct': 1.}, 'beta': .5,
                           'excess_total_pct': 0., 'relative_total_pct': 0.}}}
    spec = {**bridge.EXECUTION_SPEC, 'engine_sha256': dict(bridge.ENGINE_SHA256),
            'start': bounds[0], 'end': bounds[1], 'trading_days': bounds[2],
            'actual_start': dates[0], 'actual_end': dates[-1], 'initial_capital': 1.,
            'max_positions': 5, 'buy_cost': buy, 'sell_cost': sell}
    return model, spec


@pytest.mark.parametrize('closed,opened', [(True, True), (True, False), (False, True), (False, False)])
def test_cash_bridge_covers_closed_and_terminal_positions(closed, opened):
    model, spec = synthetic(closed=closed, opened=opened)
    result = bridge.account_bridge(model, spec, bridge.WINDOWS['2023-Q3'])
    assert abs(result['bridge_residual']) < 1e-14
    assert result['same_path_gross_pnl_pp_initial'] - result['cash_fee_pp_initial'] == pytest.approx(
        result['net_pnl_pp_initial'])
    assert result['terminal']['position_count'] == int(opened)


def test_reported_commission_is_not_cash_buy_fee():
    model, spec = synthetic()
    result = bridge.account_bridge(model, spec, bridge.WINDOWS['2023-Q3'])
    accounting = result['accounting']
    assert accounting['closed_cash_fee'] == pytest.approx(.001 + .0011)
    assert accounting['reported_closed_commission'] == pytest.approx(.000995 + .0011)
    assert accounting['open_cash_buy_fee'] == pytest.approx(.0005)
    assert accounting['cash_fee_minus_naive_commission_pp_initial'] == pytest.approx(.00075)
    assert result['first_mark']['initial_to_first_mark_pp'] == pytest.approx(-.15)
    assert result['first_mark']['first_to_last_return_pct'] != pytest.approx(result['net_pnl_pp_initial'])


@pytest.mark.parametrize('change', [
    lambda m: m['metrics'].__setitem__('total_return_pct', m['metrics']['total_return']),
    lambda m: m['trades'][0].__setitem__('commission', 0.),
    lambda m: m['trades'][0].__setitem__('pnl', float('nan')),
    lambda m: m['trades'][0].__setitem__('buy_date', '2025-01-01'),
    lambda m: m['portfolio_state'].__setitem__('cash', 0.),
    lambda m: m['portfolio_state'].__setitem__('position_count', 2),
    lambda m: m['portfolio_state']['positions']['000002'].__setitem__('unrealized_pnl', 0.),
    lambda m: m['equity_curve'].__setitem__(1, m['equity_curve'][0]),
    lambda m: m['metrics'].__setitem__('exit_reasons', {}),
    lambda m: m['benchmark']['equal_weight']['strategy'].__setitem__('total_return_pct', 0.),
])
def test_rejects_inconsistent_or_out_of_window_account(change):
    model, spec = synthetic()
    change(model)
    with pytest.raises(ValueError):
        bridge.account_bridge(model, spec, bridge.WINDOWS['2023-Q3'])


def write_bundle(directory):
    directory.mkdir()
    selection = {'recipe': 'constant', 'passes': 4.}
    report = {'protocol': 'section33_full_training', 'tilt_costs': [.0008, .0013],
              'account_costs': [.005, .005], 'windows': {}}
    payload = {'selection.json': selection}
    for window, bounds in bridge.WINDOWS.items():
        model, spec = synthetic(bounds)
        models = {name: copy.deepcopy(model) for name in bridge.MODELS}
        for name, item in models.items():
            item['source']['seed'] = int(name.split('_s')[1])
        top = {'active': {'mean_pp': .1}, 'net_active': {'mean_pp': .05},
               'gross': {'mean_pp': .15}, 'net': {}, 'cost_pp_per_day': .05,
               'turnover_buy': .2, 'turnover_sell': .18, 'effective_n': 9., 'days': bounds[2] - 2}
        tilt = {name: {'widths': {'top5': copy.deepcopy(top)},
                       'rank_ic': {'widths': {'top5': {'mean': .02, 'ci95': [.01, .03], 'days': bounds[2] - 2}}}}
                for name in bridge.MODELS}
        account = {'protocol': 'production_account', 'spec': spec, 'models': models}
        payload[f'account_{window}.json'] = account
        payload[f'tilt_{window}.json'] = {'tilt': tilt}
        report['windows'][window] = {'account': account, 'tilt': tilt}
    for name, value in payload.items():
        (directory / name).write_text(json.dumps(value), encoding='utf-8')
    report['selection_sha256'] = bridge.digest(directory / 'selection.json')
    (directory / 'report.json').write_text(json.dumps(report), encoding='utf-8')
    (directory / 'complete.json').write_text(json.dumps({'report_sha256': bridge.digest(directory / 'report.json')}))


def test_complete_matrix_and_input_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge, 'ROOT', tmp_path)
    source = tmp_path / 'frozen'
    write_bundle(source)
    result = bridge.run(source)
    assert result['audit']['cells'] == 12
    assert result['audit']['all_cash_bridges_pass']
    assert len(result['source_sha256']) == 7
    assert result['source_sha256']['report.json'] == hashlib.sha256((source / 'report.json').read_bytes()).hexdigest()
    assert result['elapsed_seconds'] < bridge.MAX_SECONDS
    same_cost = result['windows']['2024-Q4']['joint_s7']['tilt_same_path_account_cost_approx']
    assert same_cost['cost_pp_per_day'] == pytest.approx(.19)
    assert same_cost['net_pp_per_day'] == pytest.approx(-.04)
    assert same_cost['net_active_pp_per_day'] == pytest.approx(-.09)


@pytest.mark.parametrize('name', ['report.json', 'selection.json', 'account_2023-Q3.json', 'tilt_2024-Q4.json'])
def test_rejects_mutated_frozen_inputs(tmp_path, monkeypatch, name):
    monkeypatch.setattr(bridge, 'ROOT', tmp_path)
    source = tmp_path / 'frozen'
    write_bundle(source)
    (source / name).write_text('{}', encoding='utf-8')
    with pytest.raises((ValueError, KeyError)):
        bridge.run(source)


def mutate_bundle(source, change):
    report = json.loads((source / 'report.json').read_text(encoding='utf-8'))
    change(report)
    for window, value in report['windows'].items():
        (source / f'account_{window}.json').write_text(json.dumps(value['account']), encoding='utf-8')
        (source / f'tilt_{window}.json').write_text(json.dumps({'tilt': value['tilt']}), encoding='utf-8')
    (source / 'report.json').write_text(json.dumps(report), encoding='utf-8')
    (source / 'complete.json').write_text(json.dumps({'report_sha256': bridge.digest(source / 'report.json')}))


def move_one_model_date(report):
    curve = report['windows']['2023-Q3']['account']['models']['joint_s7']['equity_curve']
    curve[9][0] = '2023-07-15'


@pytest.mark.parametrize('change', [
    move_one_model_date,
    lambda r: r['windows']['2023-Q3']['account']['models'].pop('joint_s7'),
    lambda r: r['windows']['2023-Q3']['account']['models']['joint_s7']['source'].__setitem__('seed', 27),
    lambda r: r['windows']['2023-Q3']['tilt']['joint_s7']['widths']['top5'].__setitem__('days', 63),
    lambda r: r['windows']['2023-Q3']['tilt']['joint_s7']['rank_ic']['widths']['top5'].__setitem__('days', 63),
    lambda r: r['windows']['2024-Q4']['account']['spec'].__setitem__('time_stop_days', 8),
    lambda r: r['windows']['2024-Q4']['account']['spec']['engine_sha256'].__setitem__(
        'core/backtest/portfolio.py', '0' * 64),
    lambda r: r['windows']['2024-Q4']['account']['spec']['engine_sha256'].__setitem__(
        'other.py', '0' * 64),
])
def test_rejects_semantic_drift_even_with_consistent_hashes(tmp_path, monkeypatch, change):
    monkeypatch.setattr(bridge, 'ROOT', tmp_path)
    source = tmp_path / 'frozen'
    write_bundle(source)
    mutate_bundle(source, change)
    with pytest.raises(ValueError):
        bridge.run(source)


def test_rejects_overwrite_and_external_output_before_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge, 'DEST', tmp_path / 'bridge34')
    called = []
    monkeypatch.setattr(bridge, 'run', lambda: called.append(True))
    existing = tmp_path / 'existing.json'
    existing.write_text('do not replace')
    for path in (existing, tmp_path / 'external.json'):
        monkeypatch.setattr('sys.argv', ['bridge', '--out', str(path)])
        with pytest.raises(ValueError):
            bridge.main()
    assert existing.read_text() == 'do not replace'
    assert called == []
