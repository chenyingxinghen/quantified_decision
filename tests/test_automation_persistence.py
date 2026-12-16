import ast
import contextlib
import importlib.util
import json
import logging
import sqlite3
import sys
import tempfile
import types
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AutomationPersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        trader_module = types.ModuleType('core.automation.trader_interface')
        trader_module.AutoTrader = Mock
        trader_module.is_disconnect_error = Mock(return_value=False)
        with patch.dict(sys.modules, {trader_module.__name__: trader_module}), \
                patch('logging.FileHandler', return_value=logging.NullHandler()), \
                patch('logging.basicConfig'), \
                patch.object(sys, 'path', sys.path.copy()):
            cls.execution = load_module(
                PROJECT_ROOT / 'core' / 'automation' / 'execution_controller.py'
            )
            with patch.dict(sys.modules, {
                'core.automation.execution_controller': cls.execution,
            }):
                cls.app = load_module(PROJECT_ROOT / 'scripts' / 'main_auto_trade.py')

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)
        self.signals_dir = self.root / 'signals'
        self.today = datetime(2026, 11, 2, 8, 0)
        self.required = '2026-10-30'
        self.db_path = self.root / 'daily.db'
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute('CREATE TABLE daily_data(code TEXT, date TEXT, open REAL, high REAL, '
                         'low REAL, close REAL, preclose REAL, volume REAL, amount REAL, '
                         'turnover_rate REAL, is_st INTEGER, PRIMARY KEY(code, date))')
            for code in ('000001', '000002'):
                conn.executemany('INSERT INTO daily_data VALUES (?,?,?,?,?,?,?,?,?,?,?)', [
                    (code, day.strftime('%Y-%m-%d'), 10.0, 11.0, 9.0, 10.5, 10.5,
                     1000, 10000, 1.0, 0)
                    for day in pd.bdate_range(end=self.required, periods=40)
                ])
            conn.execute('CREATE TABLE index_daily(code TEXT, date TEXT, PRIMARY KEY(code, date))')
            conn.executemany('INSERT INTO index_daily VALUES (?,?)', [
                (code, self.required)
                for code in ('sh.000300', 'sh.000001', 'sz.399001', 'sz.399006')
            ])
            conn.commit()
        frozen_datetime = type('FrozenDateTime', (datetime,), {
            'now': classmethod(lambda cls, tz=None: self.today),
        })
        self.calendar_loader = self.execution._load_trade_calendar
        patches = [
            patch.object(self.app, 'SIGNALS_DIR', str(self.signals_dir)),
            patch.object(self.app, 'DATABASE_PATH', str(self.db_path)),
            patch.object(self.execution, 'DATABASE_PATH', str(self.db_path)),
            patch.object(self.execution, 'SYSTEM_DATA_DIR', str(self.root)),
            patch.object(self.app, 'datetime', frozen_datetime),
            patch.object(self.execution, 'datetime', frozen_datetime),
            patch.object(self.execution, '_load_trade_calendar', return_value=(
                '2026-09-30', '2026-10-09', '2026-10-29', '2026-10-30',
                '2026-11-02', '2026-11-03', '2026-11-04', '2026-11-05', '2026-11-06',
            )),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.trader = Mock()
        self.controller = self.execution.ExecutionController(self.trader)
        self.signal = {
            'stock_code': '000001',
            'signal_date': '2026-11-02',
            'data_date': self.required,
            'factor_date': self.required,
            'confidence': np.float32(83.5),
            'current_price': np.float32(10.5),
            'stop_loss': np.float32(9.25),
            'take_profit': np.float64(12.5),
            'is_st': np.bool_(False),
            'volume': np.int64(100),
        }

    def test_signals_round_trip_in_daily_archive_and_unified_indexes(self):
        self.app.save_signals_to_file([self.signal])

        daily = self.app.load_signals_from_file()
        self.assertEqual(daily, [{
            'stock_code': '000001',
            'signal_date': '2026-11-02',
            'data_date': self.required,
            'factor_date': self.required,
            'confidence': 83.5,
            'current_price': 10.5,
            'stop_loss': 9.25,
            'take_profit': 12.5,
            'is_st': False,
            'volume': 100,
        }])
        self.assertIs(type(daily[0]['confidence']), float)
        self.assertIs(type(daily[0]['is_st']), bool)
        self.assertIs(type(daily[0]['volume']), int)
        self.assertIsInstance(self.signal['confidence'], np.float32)
        unified = json.loads((self.signals_dir / 'signals.json').read_text(encoding='utf-8'))
        expected = {
            'signal_date': '2026-11-02',
            'data_date': self.required,
            'factor_date': self.required,
            'confidence': 83.5,
            'current_price': 10.5,
            'stop_loss': 9.25,
            'take_profit': 12.5,
        }
        self.assertEqual(unified['signals'], [{'stock_code': '000001', **expected}])
        self.assertEqual(unified['by_stock_code']['000001'], {
            'latest_signal_date': '2026-11-02',
            'signals': [expected],
        })

    def test_saving_new_signals_preserves_unified_history_and_null_prices(self):
        self.app.save_signals_to_file([self.signal])
        second = {
            'stock_code': '000002',
            'signal_date': '2026-11-02',
            'data_date': self.required,
            'factor_date': self.required,
            'confidence': 75.0,
            'current_price': 20.0,
            'stop_loss': None,
            'take_profit': None,
            'stock_name': '测试股票',
        }
        self.app.save_signals_to_file([second])

        self.assertEqual(self.app.load_signals_from_file(), [second])
        unified = json.loads((self.signals_dir / 'signals.json').read_text(encoding='utf-8'))
        self.assertEqual([s['stock_code'] for s in unified['signals']], ['000001', '000002'])
        self.assertEqual(set(unified['by_stock_code']), {'000001', '000002'})
        self.assertIsNone(unified['signals'][1]['stop_loss'])
        self.assertIsNone(unified['by_stock_code']['000002']['signals'][0]['take_profit'])

    def test_tracking_round_trip_preserves_nested_position_values(self):
        self.controller.tracking_data.update({
            'current_day': '2026-11-02',
            'pending_buys': ['000001'],
            'processed_today': {'000001': 'SUCCESS'},
            'positions': {
                '000001': {
                    'entry_date': '2026-11-02',
                    'entry_price': self.signal['current_price'],
                    'stop_loss': self.signal['stop_loss'],
                    'take_profit': self.signal['take_profit'],
                    'confidence': self.signal['confidence'],
                    'is_st': self.signal['is_st'],
                    'volume': self.signal['volume'],
                },
            },
        })
        self.controller._save_tracking()

        restored = self.execution.ExecutionController(self.trader)
        self.assertEqual(restored.tracking_data, {
            'current_day': '2026-11-02',
            'pending_buys': ['000001'],
            'processed_today': {'000001': 'SUCCESS'},
            'positions': {
                '000001': {
                    'entry_date': '2026-11-02',
                    'entry_price': 10.5,
                    'stop_loss': 9.25,
                    'take_profit': 12.5,
                    'confidence': 83.5,
                    'is_st': False,
                    'volume': 100,
                },
            },
        })
        self.assertIs(type(restored.tracking_data['positions']['000001']['is_st']), bool)
        self.trader.assert_not_called()
        self.assertEqual(self.trader.method_calls, [])

    def test_rebuilding_position_from_numpy_signal_saves_tracking(self):
        self.controller.signals_cache = [self.signal]
        self.controller._rebuild_meta_from_position('000001', {'成本价': '10.75'})

        restored = self.execution.ExecutionController(self.trader)
        position = restored.tracking_data['positions']['000001']
        self.assertEqual(position['entry_price'], 10.75)
        self.assertEqual(position['stop_loss'], 9.5)
        self.assertEqual(position['take_profit'], 12.75)
        self.assertEqual(position['confidence'], 83.5)
        self.assertIs(position['is_st'], False)
        self.assertIs(position['rebuilt'], True)

    def test_numpy_scalars_keep_numeric_and_boolean_json_types(self):
        cases = [
            (np.float32(0.1), float),
            (np.float64(0.1), float),
            (np.int32(100), int),
            (np.int64(2 ** 53 + 1), int),
            (np.uint64(2 ** 63 + 1), int),
            (np.bool_(False), bool),
            (np.bool_(True), bool),
        ]
        for value, expected_type in cases:
            with self.subTest(dtype=type(value).__name__, value=value):
                restored = json.loads(json.dumps({'value': value},
                                                default=self.execution.numpy_json_default))
                self.assertIs(type(restored['value']), expected_type)
                self.assertEqual(restored['value'], value.item())

    def test_signal_serialization_failure_does_not_truncate_existing_archives(self):
        self.app.save_signals_to_file([self.signal])
        paths = [self.signals_dir / 'signals_20261102.json', self.signals_dir / 'signals.json']
        original = [path.read_bytes() for path in paths]

        with self.assertLogs(self.app.logger, level='ERROR') as logs:
            self.app.save_signals_to_file([{**self.signal, 'unsupported': object()}])

        self.assertIn('Object of type object is not JSON serializable', logs.output[0])
        self.assertEqual([path.read_bytes() for path in paths], original)

    def _write_db(self, sql, params=()):
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(sql, params)
            conn.commit()

    def _prime_buy(self):
        self.trader.get_balance.return_value = {'可用': 10000.0, '总资产': 10000.0}
        self.trader.buy.return_value = {'entrust_no': 'test-buy-receipt'}
        self.controller.sync_positions = Mock(return_value=[])
        self.controller.signals_cache = [self.signal.copy()]
        self.controller.tracking_data['current_day'] = '2026-11-02'
        self.controller._save_tracking = Mock()
        self.today = datetime(2026, 11, 2, 9, 15)
        for patcher in (
            patch.object(self.execution, '_calc_limit_up_price', return_value=10.0),
            patch.object(self.execution.time, 'sleep'),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_previous_trading_day_accepts_weekend_and_long_holiday_gaps(self):
        self.assertEqual(self.execution.required_daily_data_date(self.today), '2026-10-30')
        self.assertEqual(self.execution.required_daily_data_date(datetime(2026, 10, 9, 8)), '2026-09-30')
        self.assertEqual(self.execution.required_daily_data_date(datetime(2026, 11, 2, 17, 29)), '2026-10-30')
        self.assertEqual(self.execution.required_daily_data_date(datetime(2026, 11, 2, 17, 30)), '2026-11-02')

    def test_nontrading_day_and_expired_calendar_fail_closed(self):
        for now in (datetime(2026, 11, 1, 9), datetime(2026, 10, 1, 9), datetime(2027, 1, 4, 9)):
            with self.subTest(now=now), self.assertRaises(self.execution.DataFreshnessError):
                self.execution.required_daily_data_date(now)

    def test_missing_or_malformed_offline_calendar_fails_closed(self):
        # 日历源为独立静态文件：缺失 / 空数组 / 非 JSON 均须 fail-closed。
        # self.calendar_loader 是 setUp patch 之前保存的真实函数引用。
        with self.assertRaisesRegex(self.execution.DataFreshnessError, '无法读取本地交易日历'):
            self.calendar_loader(str(self.root / 'nonexistent_calendar.json'))
        empty_file = self.root / 'empty_calendar.json'
        empty_file.write_text('[]', encoding='utf-8')
        with self.assertRaisesRegex(self.execution.DataFreshnessError, '本地交易日历为空'):
            self.calendar_loader(str(empty_file))
        bad_file = self.root / 'bad_calendar.json'
        bad_file.write_text('not json', encoding='utf-8')
        with self.assertRaisesRegex(self.execution.DataFreshnessError, '无法读取本地交易日历'):
            self.calendar_loader(str(bad_file))

    def test_static_calendar_covers_future_and_loader_reads_dict_format(self):
        # 回归 2026-12-09 事故：日历必须含今天且有未来覆盖，
        # 否则早上 08:00 的 today <= days[-1] 检查必然失败。
        calendar_file = self.root / 'trade_calendar.json'
        calendar_file.write_text(json.dumps({
            'exact_through': '2026-12-08',
            'dates': ['2026-12-07', '2026-12-08', '2026-12-09'],
        }), encoding='utf-8')
        self.assertEqual(
            self.calendar_loader(str(calendar_file)),
            ('2026-12-07', '2026-12-08', '2026-12-09'))

        production = PROJECT_ROOT / 'database' / 'system_data' / 'trade_calendar.json'
        days = self.calendar_loader(str(production))
        today = datetime.now().strftime('%Y-%m-%d')
        self.assertIn(today, days)
        self.assertGreater(days[-1], today)

    def test_complete_daily_and_index_data_passes(self):
        self.assertEqual(self.execution.check_market_data_freshness(self.db_path, self.today), self.required)
        self.assertEqual(self.execution.check_buy_signal_freshness([self.signal], self.db_path, self.today), self.required)

    def test_stale_data_and_one_stock_update_do_not_mask_outage(self):
        self._write_db('DELETE FROM daily_data WHERE date = ?', (self.required,))
        with self.assertRaisesRegex(self.execution.DataFreshnessError, '行情日期不符'):
            self.execution.check_market_data_freshness(self.db_path, self.today)
        self._write_db('INSERT INTO daily_data(code,date,close) VALUES (?,?,?)',
                       ('000001', self.required, 10.5))
        with self.assertRaisesRegex(self.execution.DataFreshnessError, '覆盖 1/2'):
            self.execution.check_market_data_freshness(self.db_path, self.today)

    def test_index_outage_is_rejected_even_when_stocks_are_current(self):
        for code in ('sh.000300', 'sh.000001', 'sz.399001', 'sz.399006'):
            with self.subTest(code=code):
                self._write_db('UPDATE index_daily SET date=? WHERE code=?', ('2026-10-29', code))
                with self.assertRaisesRegex(self.execution.DataFreshnessError, '指数数据未到'):
                    self.execution.check_market_data_freshness(self.db_path, self.today)
                self._write_db('UPDATE index_daily SET date=? WHERE code=?', (self.required, code))

    def test_missing_database_is_not_created_and_unknown_state_cannot_buy(self):
        missing = self.root / 'missing.db'
        with self.assertRaises(self.execution.DataFreshnessError):
            self.execution.check_market_data_freshness(missing, self.today)
        self.assertFalse(missing.exists())
        self._write_db('DROP TABLE index_daily')
        with self.assertRaises(self.execution.DataFreshnessError):
            self.execution.check_market_data_freshness(self.db_path, self.today)

    def test_partial_suspension_tolerance_never_allows_stale_candidate(self):
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            conn.executemany('INSERT INTO daily_data(code,date,close) VALUES (?,?,?)', [
                (f'{code:06d}', self.required, 10.5) for code in range(3, 103)
            ])
            conn.execute('DELETE FROM daily_data WHERE code=? AND date=?', ('000001', self.required))
            conn.commit()
        self.assertEqual(self.execution.check_market_data_freshness(self.db_path, self.today), self.required)
        with self.assertRaisesRegex(self.execution.DataFreshnessError, '000001 行情未到'):
            self.execution.check_buy_signal_freshness([self.signal], self.db_path, self.today)

    def test_old_or_missing_signal_provenance_is_rejected(self):
        cases = [
            {k: v for k, v in self.signal.items() if k != name}
            for name in ('signal_date', 'data_date', 'factor_date')
        ] + [
            {**self.signal, 'signal_date': '2026-10-30'},
            {**self.signal, 'data_date': '2026-10-29'},
            {**self.signal, 'factor_date': '2026-10-29'},
        ]
        for signal in cases:
            with self.subTest(signal=signal), self.assertRaises(self.execution.DataFreshnessError):
                self.execution.check_buy_signal_freshness([signal], self.db_path, self.today)
        for signals in ({}, 'signals', [None], [{'stock_code': 'not-a-code'}]):
            with self.subTest(signals=signals), self.assertRaises(self.execution.DataFreshnessError):
                self.execution.check_buy_signal_freshness(signals, self.db_path, self.today)

    def test_archive_and_pending_restore_reject_old_signals(self):
        old = {k: v for k, v in self.signal.items() if k not in ('signal_date', 'data_date', 'factor_date')}
        self.app.save_signals_to_file([old])
        with self.assertLogs(self.app.logger, level='ERROR'):
            self.assertIsNone(self.app.load_signals_from_file())
        self.controller.tracking_data['current_day'] = '2026-11-02'
        self.controller.tracking_data['pending_buys'] = ['000001']
        with self.assertLogs(self.execution.logger, level='ERROR'):
            self.assertEqual(self.controller.restore_signals_from_tracking([old]), [])
        self.assertEqual(self.controller.signals_cache, [])
        self.assertEqual(self.controller.restore_signals_from_tracking([self.signal]), [self.signal])

    def test_failed_signal_refresh_clears_pending_without_losing_positions(self):
        self.controller.set_buy_signals([self.signal])
        self.controller.tracking_data['positions']['held'] = {'entry_price': 10.0}
        self.controller.tracking_data['processed_today']['held'] = 'SUCCESS'
        self._write_db('DELETE FROM daily_data WHERE date=?', (self.required,))
        with self.assertLogs(self.execution.logger, level='ERROR'):
            self.controller.set_buy_signals([self.signal])
        self.assertEqual(self.controller.signals_cache, [])
        self.assertEqual(self.controller.tracking_data['pending_buys'], [])
        self.assertIn('held', self.controller.tracking_data['positions'])
        self.assertEqual(self.controller.tracking_data['processed_today']['held'], 'SUCCESS')

    def test_stale_data_blocks_buy_before_any_broker_interaction(self):
        self._prime_buy()
        self._write_db('DELETE FROM daily_data WHERE date=?', (self.required,))
        with self.assertLogs(self.execution.logger, level='ERROR'):
            self.controller.execute_buys()
        self.trader.get_balance.assert_not_called()
        self.trader.buy.assert_not_called()
        self.controller.sync_positions.assert_not_called()
        self.assertEqual(self.controller.tracking_data['processed_today'], {})

    def test_disconnected_balance_reconnects_once_then_retries(self):
        """买入读资金遇断连：软重连一次后重试成功→继续买入（不重复重连）。"""
        self._prime_buy()
        guard = Mock()
        guard.soft_reconnect_now.return_value = True
        self.controller.guard = guard
        self.trader.is_connected = False
        self.trader.get_balance.side_effect = [
            None, {'可用': 10000.0, '总资产': 10000.0},  # 首次失败，重连后成功
            {'可用': 10000.0, '总资产': 10000.0},        # 买入循环内再读资金
        ]
        self.controller.execute_buys()
        guard.soft_reconnect_now.assert_called_once()
        # 首次失败 + 重连后重试 + 买入循环内再读 = 3 次
        self.assertEqual(self.trader.get_balance.call_count, 3)
        self.trader.buy.assert_called_once_with('000001', amount=100, price=10.0)

    def test_disconnected_balance_reconnect_failure_cancels_buy(self):
        """软重连仍失败且不重连：取消买入，不调用 wait_for_desktop 空等。"""
        self._prime_buy()
        guard = Mock()
        guard.soft_reconnect_now.return_value = False
        self.controller.guard = guard
        self.trader.is_connected = False
        self.trader.get_balance.return_value = None
        self.trader.wait_for_desktop = Mock(return_value=False)
        self.controller.execute_buys()
        guard.soft_reconnect_now.assert_called_once()
        self.trader.buy.assert_not_called()

    def test_fresh_data_executes_once_and_then_is_idempotent(self):
        self._prime_buy()
        self.controller.execute_buys()
        self.controller.execute_buys()
        self.trader.buy.assert_called_once_with('000001', amount=100, price=10.0)
        self.assertEqual(self.controller.tracking_data['processed_today']['000001'], 'SUCCESS')

    def test_recheck_after_gui_wait_blocks_buy_when_day_rolls_over(self):
        self._prime_buy()

        def balance():
            self.today = datetime(2026, 11, 3, 9, 15)
            return {'可用': 10000.0, '总资产': 10000.0}

        self.trader.get_balance.side_effect = balance
        with self.assertLogs(self.execution.logger, level='ERROR'):
            self.controller.execute_buys()
        self.trader.buy.assert_not_called()
        self.assertEqual(self.controller.tracking_data['processed_today']['000001'], 'SKIPPED')

    def test_buy_retry_rechecks_freshness_before_resubmit(self):
        self._prime_buy()

        def reject_and_age_data(*args, **kwargs):
            self.today = datetime(2026, 11, 3, 9, 15)
            return {'status': 'error', 'message': '超过涨跌限制。9.21-7.53。'}

        self.trader.buy.side_effect = reject_and_age_data
        with self.assertLogs(self.execution.logger, level='ERROR'):
            self.controller.execute_buys()
        self.assertEqual(self.trader.buy.call_count, 1)
        self.assertEqual(self.controller.tracking_data['processed_today']['000001'], 'SKIPPED')

    def test_signal_generation_rejects_stale_data_before_loading_model(self):
        self._write_db('DELETE FROM daily_data WHERE date=?', (self.required,))
        model_module = types.ModuleType('core.backtest.strategies.ml_factor_strategy')
        model_module.MLFactorBacktestStrategy = Mock()
        with patch.dict(sys.modules, {model_module.__name__: model_module}):
            with self.assertLogs(self.app.logger, level='ERROR'):
                self.assertEqual(self.app.get_latest_signals(), [])
        model_module.MLFactorBacktestStrategy.assert_not_called()

    def test_cache_update_failure_does_not_fall_back_to_old_factors(self):
        model_module = types.ModuleType('core.backtest.strategies.ml_factor_strategy')
        model_module.MLFactorBacktestStrategy = Mock()
        select_module = types.ModuleType('scripts.select_stocks')
        select_module.resolve_production_cache_dir = Mock(return_value='unused-cache')
        select_module.load_model_feature_names = Mock(return_value=['factor'])
        select_module.get_all_stock_codes = Mock(return_value=['000001', '000002'])
        select_module._update_factor_cache_incremental = Mock(side_effect=RuntimeError('cache failed'))
        with patch.dict(sys.modules, {model_module.__name__: model_module, select_module.__name__: select_module}):
            with self.assertLogs(self.app.logger, level='ERROR'):
                self.assertEqual(self.app.get_latest_signals(), [])
        model_module.MLFactorBacktestStrategy.assert_not_called()
        select_module._update_factor_cache_incremental.assert_called_once()

    def _live_strategy(self):
        path = PROJECT_ROOT / 'core' / 'backtest' / 'strategies' / 'ml_factor_strategy.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        strategy_class = next(node for node in tree.body
                              if isinstance(node, ast.ClassDef) and node.name == 'MLFactorBacktestStrategy')
        method = next(node for node in strategy_class.body
                      if isinstance(node, ast.FunctionDef) and node.name == 'select_for_live')
        test_class = ast.ClassDef(name='LiveStrategy', bases=[], keywords=[], body=[method], decorator_list=[])
        module = types.ModuleType('live_strategy_freshness_test')
        module.__dict__.update(pd=pd, np=np, List=List, Dict=Dict, Optional=Optional)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[test_class], type_ignores=[])),
                     str(path), 'exec'), module.__dict__)
        strategy = module.LiveStrategy()
        strategy._factor_dates_cache = {code: np.array([self.required]) for code in ('000001', '000002')}
        strategy._load_factors_from_cache = Mock(return_value=None)
        strategy._get_factors = Mock(return_value=pd.DataFrame({'date': [self.required]}))
        strategy.generate_signals = Mock(return_value=[])
        return strategy

    def _select_live(self, strategy, **kwargs):
        trainer = types.ModuleType('core.factors.train_ml_model')
        trainer.apply_forward_adjust = lambda df: df
        with patch.dict(sys.modules, {
            'core.automation.execution_controller': self.execution,
            'core.factors.train_ml_model': trainer,
        }), patch('datetime.datetime', self.app.datetime):
            return strategy.select_for_live(str(self.db_path), **kwargs)

    def test_live_factor_outage_and_partial_update_block_before_scoring(self):
        for dates in (
            {'000001': np.array(['2026-10-29']), '000002': np.array(['2026-10-29'])},
            {'000001': np.array([self.required]), '000002': np.array(['2026-10-29'])},
            {'000001': np.array(['2026-11-02']), '000002': np.array(['2026-11-02'])},
        ):
            with self.subTest(dates=dates):
                strategy = self._live_strategy()
                strategy._factor_dates_cache = dates
                with self.assertRaisesRegex(self.execution.DataFreshnessError, '因子缓存过期'):
                    self._select_live(strategy, data_date=self.required)
                strategy.generate_signals.assert_not_called()

    def test_live_fallback_cache_date_is_verified_instead_of_assumed(self):
        strategy = self._live_strategy()
        strategy._factor_dates_cache = {}
        strategy._load_factors_from_cache.return_value = pd.DataFrame({'date': ['2026-10-29']})
        with self.assertRaises(self.execution.DataFreshnessError):
            self._select_live(strategy, data_date=self.required)
        strategy.generate_signals.assert_not_called()

    def test_live_snapshot_uses_source_day_and_records_actual_data_dates(self):
        strategy = self._live_strategy()
        signal = types.SimpleNamespace(stock_code='000001', confidence=85.0, price=10.5,
                                       stop_loss=9.5, take_profit=12.5)

        def generate(current_date, market_data, portfolio_state, criteria=None):
            self.assertEqual(current_date, self.required)
            self.assertEqual(set(market_data.keys()), {'000001', '000002'})
            self.assertEqual(market_data.get_bar('000001')['date'], self.required)
            return [signal]

        strategy.generate_signals.side_effect = generate
        results = self._select_live(strategy, data_date=self.required)
        self.assertEqual(results, [{
            'stock_code': '000001', 'signal_date': '2026-11-02', 'data_date': self.required,
            'factor_date': self.required, 'confidence': 85.0, 'current_price': 10.5,
            'stop_loss': 9.5, 'take_profit': 12.5,
        }])
        self.execution.check_buy_signal_freshness(results, self.db_path, self.today)

    def test_live_candidate_stale_bar_is_rejected_even_with_fresh_factors(self):
        strategy = self._live_strategy()
        self._write_db('DELETE FROM daily_data WHERE code=? AND date=?', ('000001', self.required))
        strategy.generate_signals.return_value = [types.SimpleNamespace(
            stock_code='000001', confidence=85.0, price=10.5, stop_loss=9.5, take_profit=12.5,
        )]
        with self.assertRaisesRegex(self.execution.DataFreshnessError, '行情=2026-10-29'):
            self._select_live(strategy, data_date=self.required)

    def test_stale_selected_factor_cannot_hide_within_coverage_tolerance(self):
        strategy = self._live_strategy()
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            conn.executemany('INSERT INTO daily_data(code,date,close) VALUES (?,?,?)', [
                (f'{code:06d}', self.required, 10.5) for code in range(3, 103)
            ])
            conn.commit()
        strategy._factor_dates_cache.update({f'{code:06d}': np.array([self.required]) for code in range(3, 103)})
        strategy._factor_dates_cache['000001'] = np.array(['2026-10-29'])
        strategy.generate_signals.return_value = [types.SimpleNamespace(
            stock_code='000001', confidence=85.0, price=10.5, stop_loss=9.5, take_profit=12.5,
        )]
        with self.assertRaisesRegex(self.execution.DataFreshnessError, '因子=2026-10-29'):
            self._select_live(strategy, data_date=self.required)

    def test_signal_generation_records_verified_dates_and_cleans_strategy(self):
        model_module = types.ModuleType('core.backtest.strategies.ml_factor_strategy')
        model_module.MLFactorBacktestStrategy = Mock()
        strategy = model_module.MLFactorBacktestStrategy.return_value
        strategy.select_for_live.return_value = [self.signal.copy()]
        select_module = types.ModuleType('scripts.select_stocks')
        select_module.resolve_production_cache_dir = Mock(return_value='unused-cache')
        select_module.load_model_feature_names = Mock(return_value=['factor'])
        select_module.get_all_stock_codes = Mock(return_value=['000001', '000002'])
        select_module._update_factor_cache_incremental = Mock()
        with patch.dict(sys.modules, {model_module.__name__: model_module, select_module.__name__: select_module}):
            results = self.app.get_latest_signals()
        self.assertEqual(results, [self.signal])
        self.assertEqual(select_module._update_factor_cache_incremental.call_args.kwargs['end_date'], self.required)
        self.assertEqual(strategy.select_for_live.call_args.kwargs['data_date'], self.required)
        strategy.cleanup.assert_called_once()
        self.assertEqual(self.app.load_signals_from_file(), results)

    def test_live_candidate_failure_cleans_strategy_without_archiving(self):
        model_module = types.ModuleType('core.backtest.strategies.ml_factor_strategy')
        model_module.MLFactorBacktestStrategy = Mock()
        strategy = model_module.MLFactorBacktestStrategy.return_value
        strategy.select_for_live.side_effect = self.execution.DataFreshnessError('stale selected factors')
        select_module = types.ModuleType('scripts.select_stocks')
        select_module.resolve_production_cache_dir = Mock(return_value='unused-cache')
        select_module.load_model_feature_names = Mock(return_value=['factor'])
        select_module.get_all_stock_codes = Mock(return_value=['000001', '000002'])
        select_module._update_factor_cache_incremental = Mock()
        with patch.dict(sys.modules, {model_module.__name__: model_module, select_module.__name__: select_module}):
            with self.assertLogs(self.app.logger, level='ERROR'):
                self.assertEqual(self.app.get_latest_signals(), [])
        strategy.cleanup.assert_called_once()
        self.assertFalse(self.signals_dir.exists())

    def test_empty_scheduled_signal_refresh_clears_previous_buy_list(self):
        tree = ast.parse((PROJECT_ROOT / 'scripts' / 'main_auto_trade.py').read_text(encoding='utf-8'))
        job = next(node for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef) and node.name == 'job_get_signals')
        controller = Mock()
        module = types.ModuleType('signal_refresh_test')
        module.__dict__.update(
            logger=Mock(),
            controller=controller,
            should_trade=Mock(return_value=True),
            load_signals_from_file=Mock(return_value=None),
            get_latest_signals=Mock(return_value=[]),
        )
        exec(compile(ast.Module(body=[job], type_ignores=[]), 'main_auto_trade.py', 'exec'), module.__dict__)
        module.job_get_signals()
        controller.set_buy_signals.assert_called_once_with([])

    def test_scheduled_signal_refresh_restores_archived_signals_without_rescoring(self):
        """窗口外启动不读存档；08:00 任务须把已有存档装回控制器。"""
        tree = ast.parse((PROJECT_ROOT / 'scripts' / 'main_auto_trade.py').read_text(encoding='utf-8'))
        job = next(node for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef) and node.name == 'job_get_signals')
        controller = Mock()
        module = types.ModuleType('signal_archive_restore_test')
        module.__dict__.update(
            logger=Mock(),
            controller=controller,
            should_trade=Mock(return_value=True),
            load_signals_from_file=Mock(return_value=[self.signal]),
            get_latest_signals=Mock(return_value=[]),
        )
        exec(compile(ast.Module(body=[job], type_ignores=[]), 'main_auto_trade.py', 'exec'), module.__dict__)
        module.job_get_signals()
        controller.set_buy_signals.assert_called_once_with([self.signal])
        module.get_latest_signals.assert_not_called()

    def test_startup_recovers_signals_before_open_when_0800_job_was_missed(self):
        """08:28 启动这类场景必须补跑，不能等到第二天 08:00。"""
        late_start = type('FrozenDateTime', (datetime,), {
            'now': classmethod(lambda cls, tz=None: datetime(2026, 11, 2, 8, 28, 13)),
        })
        controller = Mock()
        with patch.object(self.app, 'datetime', late_start), \
                patch.object(self.app, 'load_signals_from_file', return_value=None), \
                patch.object(self.app, 'get_latest_signals', return_value=[self.signal]) as get_signals:
            signals = self.app.recover_signals_on_startup(controller)

        self.assertEqual(signals, [self.signal])
        controller.sync_positions.assert_called_once_with(cleanup=False)
        get_signals.assert_called_once_with()

    def test_startup_skips_signal_recovery_after_close(self):
        close_time = type('FrozenDateTime', (datetime,), {
            'now': classmethod(lambda cls, tz=None: datetime(2026, 11, 2, 15, 1)),
        })
        controller = Mock()
        with patch.object(self.app, 'datetime', close_time), \
                patch.object(self.app, 'load_signals_from_file', return_value=None), \
                patch.object(self.app, 'get_latest_signals', Mock()) as get_signals:
            signals = self.app.recover_signals_on_startup(controller)

        self.assertEqual(signals, [])
        controller.sync_positions.assert_not_called()
        get_signals.assert_not_called()

    def test_startup_reuses_existing_signal_archive_without_rescoring(self):
        in_window = type('FrozenDateTime', (datetime,), {
            'now': classmethod(lambda cls, tz=None: datetime(2026, 11, 2, 8, 30)),
        })
        controller = Mock()
        with patch.object(self.app, 'datetime', in_window), \
                patch.object(self.app, 'load_signals_from_file', return_value=[self.signal]), \
                patch.object(self.app, 'get_latest_signals', Mock()) as get_signals:
            signals = self.app.recover_signals_on_startup(controller)

        self.assertEqual(signals, [self.signal])
        controller.sync_positions.assert_not_called()
        get_signals.assert_not_called()

    def test_startup_outside_recovery_window_does_not_check_or_score(self):
        for hour, minute in ((7, 59), (9, 31), (12, 0)):
            with self.subTest(hour=hour, minute=minute):
                outside = type('FrozenDateTime', (datetime,), {
                    'now': classmethod(lambda cls, tz=None: datetime(2026, 11, 2, hour, minute)),
                })
                controller = Mock()
                with patch.object(self.app, 'datetime', outside), \
                        patch.object(self.app, 'load_signals_from_file', Mock()) as load_archive, \
                        patch.object(self.app, 'get_latest_signals', Mock()) as get_signals:
                    signals = self.app.recover_signals_on_startup(controller)

                self.assertEqual(signals, [])
                load_archive.assert_not_called()
                get_signals.assert_not_called()
                controller.sync_positions.assert_not_called()

    def test_main_loop_registers_0800_and_0845_signal_jobs(self):
        cron_trigger = Mock(name='CronTrigger')
        scheduler = Mock()

        blocking_module = types.ModuleType('apscheduler.schedulers.blocking')
        blocking_module.BlockingScheduler = Mock(return_value=scheduler)
        schedulers_module = types.ModuleType('apscheduler.schedulers')
        schedulers_module.blocking = blocking_module
        apscheduler_module = types.ModuleType('apscheduler')
        apscheduler_module.schedulers = schedulers_module
        cron_module = types.ModuleType('apscheduler.triggers.cron')
        cron_module.CronTrigger = cron_trigger

        pre_open = type('FrozenDateTime', (datetime,), {
            'now': classmethod(lambda cls, tz=None: datetime(2026, 11, 2, 7, 30)),
        })
        trader = Mock()
        trader.connect.return_value = True
        controller = Mock()
        with patch.dict(sys.modules, {
            'apscheduler': apscheduler_module,
            'apscheduler.schedulers': schedulers_module,
            'apscheduler.schedulers.blocking': blocking_module,
            'apscheduler.triggers.cron': cron_module,
        }), \
                patch.object(sys, 'platform', 'linux'), \
                patch.object(self.app, 'AutoTrader', Mock(return_value=trader)), \
                patch.object(self.app, 'ExecutionController', Mock(return_value=controller)), \
                patch.object(self.app, 'datetime', pre_open), \
                patch.object(self.app, 'load_signals_from_file', return_value=[self.signal]), \
                patch.object(self.app, 'get_latest_signals', Mock()), \
                patch.object(self.app, 'logger', Mock()):
            self.app.main_loop()

        triggers = [call.kwargs for call in cron_trigger.call_args_list]
        self.assertIn({'day_of_week': 'mon-fri', 'hour': 8, 'minute': 0}, triggers)
        self.assertIn({'day_of_week': 'mon-fri', 'hour': 8, 'minute': 45}, triggers)
        self.assertIn({'day_of_week': 'mon-fri', 'hour': 9, 'minute': 32}, triggers)
        self.assertIn({'day_of_week': 'mon-fri', 'hour': 14, 'minute': 59}, triggers)

    def test_health_check_jobs_only_around_trade_windows(self):
        """连接健康检查只生成买卖窗口附近的 cron（含缓冲），非窗口时段不生成。"""
        crons = self.app.health_window_crons(15, 5)
        hours = {h for h, _ in crons}
        # 买入 09:15-09:30 → 09:00-09:35（hour=9）
        # 卖出 14:50-14:57 → 14:35-15:02（hour=14,15）
        self.assertLessEqual(hours, {9, 14, 15})
        self.assertEqual(hours, {9, 14, 15})
        # 买入窗 minute 含 0（前置缓冲）与 35（后置缓冲）
        buy_minutes = set(m for h, expr in crons if h == 9 for m in expr.split(','))
        self.assertIn('0', buy_minutes)
        self.assertIn('35', buy_minutes)
        # 卖出窗跨到 15 点 0-2 分
        tail = [expr for h, expr in crons if h == 15]
        self.assertEqual(tail, ['0,1,2'])

    def test_tracking_serialization_failure_does_not_truncate_existing_file(self):
        self.controller._save_tracking()
        path = Path(self.controller.tracking_file)
        original = path.read_bytes()
        self.controller.tracking_data['positions']['000001'] = {'unsupported': object()}

        with self.assertLogs(self.execution.logger, level='ERROR') as logs:
            self.controller._save_tracking()

        self.assertIn('Object of type object is not JSON serializable', logs.output[0])
        self.assertEqual(path.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
