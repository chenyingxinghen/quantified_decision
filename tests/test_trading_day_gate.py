"""交易日历统一判定的单测：日历精确判定 + 降级 weekday + 主流程门禁。"""
import ast
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_execution():
    """加载 execution_controller，mock 掉 trader 依赖（沿用持久化测试的口径）。"""
    trader_module = types.ModuleType('core.automation.trader_interface')
    trader_module.AutoTrader = Mock
    trader_module.is_disconnect_error = Mock(return_value=False)
    with patch.dict(sys.modules, {trader_module.__name__: trader_module}), \
            patch('logging.FileHandler', return_value=__import__('logging').NullHandler()), \
            patch('logging.basicConfig'):
        spec = importlib.util.spec_from_file_location(
            'trading_day_gate_exec', PROJECT_ROOT / 'core' / 'automation' / 'execution_controller.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class IsTradingDayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # execution_controller 依赖 numpy，重复 exec 同一文件会触发 numpy
        # "cannot load module more than once" —— 整个测试类只加载一次。
        cls.execution = load_execution()

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / 'trade_calendar.json'

    def _write(self, dates, exact_through='2026-12-31'):
        self.path.write_text(json.dumps({
            'exact_through': exact_through, 'dates': sorted(set(dates)),
        }), encoding='utf-8')

    def test_calendar_identifies_holiday_on_weekday(self):
        """周一法定节假日：weekday()<5 会放行，但日历必须判非交易日。"""
        self._write(['2026-09-30', '2026-10-08', '2026-10-09', '2026-10-12'])
        holiday = datetime(2026, 10, 1, 9, 0)  # 周四，国庆
        with patch.object(self.execution, '_load_trade_calendar',
                          return_value=('2026-09-30', '2026-10-08', '2026-10-09', '2026-10-12')):
            trading, source = self.execution.is_trading_day(holiday)
        self.assertFalse(trading)
        self.assertEqual(source, 'calendar')

    def test_calendar_accepts_normal_weekday(self):
        tuesday = datetime(2026, 10, 13, 9, 0)
        with patch.object(self.execution, '_load_trade_calendar',
                          return_value=('2026-10-12', '2026-10-13', '2026-10-14')):
            trading, source = self.execution.is_trading_day(tuesday)
        self.assertTrue(trading)
        self.assertEqual(source, 'calendar')

    def test_calendar_rejects_weekend(self):
        saturday = datetime(2026, 10, 10, 9, 0)
        with patch.object(self.execution, '_load_trade_calendar',
                          return_value=('2026-10-09', '2026-10-12')):
            trading, source = self.execution.is_trading_day(saturday)
        self.assertFalse(trading)
        self.assertEqual(source, 'calendar')

    def test_missing_calendar_degrades_to_weekday(self):
        weekday = datetime(2026, 10, 13, 9, 0)   # 周二
        weekend = datetime(2026, 10, 10, 9, 0)   # 周六
        with patch.object(self.execution, '_load_trade_calendar',
                          side_effect=self.execution.DataFreshnessError('文件不存在')), \
                self.assertLogs(self.execution.logger, level='WARNING'):
            ok_wd, source_wd = self.execution.is_trading_day(weekday)
            trading_wd, src_wd = self.execution.is_trading_day(weekend)
        self.assertTrue(ok_wd)
        self.assertEqual(source_wd, 'weekday-fallback')
        self.assertFalse(trading_wd)
        self.assertEqual(src_wd, 'weekday-fallback')

    def test_out_of_range_date_degrades_to_weekday(self):
        future = datetime(2040, 1, 2, 9, 0)  # 周一，但超出日历覆盖
        with patch.object(self.execution, '_load_trade_calendar',
                          return_value=('2026-01-05', '2030-12-31')), \
                self.assertLogs(self.execution.logger, level='WARNING'):
            trading, source = self.execution.is_trading_day(future)
        self.assertTrue(trading)
        self.assertEqual(source, 'weekday-fallback')


class MainLoopGateTests(unittest.TestCase):
    """验证 5 个交易 job 走日历门禁；健康检查/心跳不受影响。"""

    @classmethod
    def setUpClass(cls):
        tree = ast.parse((PROJECT_ROOT / 'scripts' / 'main_auto_trade.py').read_text(encoding='utf-8'))
        fn = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == 'main_loop')
        # 抽出 main_loop 内的所有嵌套 job 定义 + should_trade
        body = [node for node in fn.body
                if isinstance(node, ast.FunctionDef)
                and (node.name.startswith('job_') or node.name == 'should_trade')]
        module = types.ModuleType('main_loop_gate_test')
        module.__dict__.update(
            datetime=types.SimpleNamespace(
                now=lambda: datetime(2026, 10, 1, 9, 20),
                strptime=datetime.strptime,
            ),
            timedelta=__import__('datetime').timedelta,
            logger=Mock(),
            is_trading_day=Mock(return_value=(False, 'calendar')),
            BUY_WINDOW_START='09:15:00', BUY_WINDOW_END='09:30:00',
            SELL_WINDOW_START='14:50:00', SELL_WINDOW_END='14:57:00',
            controller=Mock(), guard=Mock(), trader=Mock(), os=os,
        )
        exec(compile(ast.fix_missing_locations(ast.Module(
            body=body, type_ignores=[])), 'main_auto_trade.py', 'exec'), module.__dict__)
        module.guard.trade_action.return_value = contextlib.nullcontext()
        cls.module = module

    def setUp(self):
        self.module.controller.reset_mock()
        self.module.guard.reset_mock()
        self.module.guard.trade_action.return_value = contextlib.nullcontext()
        self.module.is_trading_day.reset_mock(return_value=True)
        self.module.is_trading_day.return_value = (False, 'calendar')

    def test_all_five_trading_jobs_skip_on_non_trading_day(self):
        for name in ('job_get_signals', 'job_execute_buys', 'job_execute_sells',
                     'job_update_entry_prices', 'job_reconcile_unknown'):
            with self.subTest(job=name):
                getattr(self.module, name)()
        self.module.controller.assert_not_called()
        self.module.guard.trade_action.assert_not_called()

    def test_health_check_and_heartbeat_still_run_on_non_trading_day(self):
        self.module.job_connection_health()
        self.module.job_heartbeat()
        self.module.guard.ensure_connected.assert_called_once()

    def test_trading_day_allows_buy_with_lock(self):
        self.module.is_trading_day.return_value = (True, 'calendar')
        self.module.job_execute_buys()
        self.module.controller.execute_buys.assert_called_once()
        self.module.guard.trade_action.assert_called_once()


if __name__ == '__main__':
    unittest.main()
