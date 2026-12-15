"""交易日历年频刷新的单测：门禁分支 + 会话复用 + 日更末尾失败不中断。

不访问 baostock，不写生产日历文件（临时目录 + mock 会话）。
"""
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
from datetime import date, datetime
from pathlib import Path
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_calendar_module():
    """加载 generate_trade_calendar，屏蔽 config 依赖。"""
    path = PROJECT_ROOT / 'scripts' / 'generate_trade_calendar.py'
    spec = importlib.util.spec_from_file_location('trade_calendar_refresh_test', path)
    module = importlib.util.module_from_spec(spec)
    baostock_config = types.ModuleType('config.baostock_config')
    baostock_config.SYSTEM_DATA_DIR = str(PROJECT_ROOT / 'database' / 'system_data')
    with patch.dict(sys.modules, {'config.baostock_config': baostock_config}):
        spec.loader.exec_module(module)
    return module


class NeedsRefreshTests(unittest.TestCase):
    def setUp(self):
        self.module = load_calendar_module()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / 'trade_calendar.json'
        self.now = datetime(2026, 12, 15, 9, 0)

    def _write(self, exact_through, generated_at='2026-01-05T09:00:00',
               projected_through='2030-12-31'):
        payload = {'exact_through': exact_through, 'generated_at': generated_at,
                   'projected_through': projected_through, 'dates': ['2026-12-15']}
        self.path.write_text(json.dumps(payload), encoding='utf-8')

    def test_missing_file_triggers_refresh(self):
        self.assertTrue(self.module.needs_refresh(now=self.now, path=self.path))

    def test_corrupt_file_triggers_refresh(self):
        self.path.write_text('not json', encoding='utf-8')
        self.assertTrue(self.module.needs_refresh(now=self.now, path=self.path))

    def test_wrong_shape_triggers_refresh(self):
        self.path.write_text(json.dumps(['2026-12-15']), encoding='utf-8')
        self.assertTrue(self.module.needs_refresh(now=self.now, path=self.path))

    def test_missing_exact_through_triggers_refresh(self):
        self.path.write_text(json.dumps({'dates': ['2026-12-15']}), encoding='utf-8')
        self.assertTrue(self.module.needs_refresh(now=self.now, path=self.path))

    def test_current_year_exact_skips_even_if_projected_future(self):
        self._write('2026-12-31', generated_at='2026-01-05T09:00:00')
        self.assertFalse(self.module.needs_refresh(now=self.now, path=self.path))

    def test_stale_year_triggers(self):
        # 权威末日在去年，且上次生成已久 -> 年初刷新
        self._write('2025-12-31', generated_at='2026-01-05T09:00:00')
        self.assertTrue(self.module.needs_refresh(
            now=datetime(2027, 1, 6, 9, 0), path=self.path))

    def test_stale_year_with_recent_attempt_defers(self):
        # 刚试过但权威数据未扩展 -> 退避，不退化为日频
        self._write('2026-12-31', generated_at='2027-01-04T09:00:00')
        self.assertFalse(self.module.needs_refresh(
            now=datetime(2027, 1, 6, 9, 0), path=self.path))

    def test_stale_year_after_retry_interval_triggers_again(self):
        self._write('2026-12-31', generated_at='2027-01-04T09:00:00')
        self.assertTrue(self.module.needs_refresh(
            now=datetime(2027, 2, 10, 9, 0), path=self.path))

    def test_bad_generated_at_still_triggers(self):
        self._write('2026-12-31', generated_at='bad-timestamp')
        self.assertTrue(self.module.needs_refresh(
            now=datetime(2027, 1, 6, 9, 0), path=self.path))


class SessionAndFlowTests(unittest.TestCase):
    def setUp(self):
        self.module = load_calendar_module()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / 'trade_calendar.json'

    def test_fetch_exact_days_uses_baostock_query(self):
        rs = Mock()
        rs.data = [['2026-01-05', '1'], ['2026-01-06', '0'], ['2026-01-07', '1']]
        with patch.object(self.module, '_session_login'), \
                patch.object(self.module, '_session_logout'), \
                patch('core.data.baostock_fetcher_methods._bs_query', return_value=rs) as query:
            days = self.module.fetch_exact_days(date(2026, 12, 15))
        self.assertEqual(days, ['2026-01-05', '2026-01-07'])
        query.assert_called_once_with('query_trade_dates',
                                      start_date='1990-01-01', end_date='2026-12-31')

    def test_refresh_if_needed_skips_without_login(self):
        payload = {'exact_through': '2026-12-31', 'generated_at': '2026-01-05T09:00:00',
                   'dates': ['2026-12-15']}
        self.path.write_text(json.dumps(payload), encoding='utf-8')
        with patch.object(self.module, '_session_login') as login, \
                patch.object(self.module, '_session_logout') as logout:
            self.assertFalse(self.module.refresh_if_needed(
                now=datetime(2026, 12, 15, 9, 0), output_path=self.path))
        login.assert_not_called()
        logout.assert_not_called()

    def test_refresh_if_needed_logs_in_out_and_generates(self):
        payload = {'exact_through': '2025-12-31', 'generated_at': '2026-01-05T09:00:00',
                   'dates': ['2026-12-15']}
        self.path.write_text(json.dumps(payload), encoding='utf-8')
        with patch.object(self.module, '_session_login', return_value=True) as login, \
                patch.object(self.module, '_session_logout') as logout, \
                patch.object(self.module, 'generate') as generate:
            self.assertTrue(self.module.refresh_if_needed(
                now=datetime(2027, 1, 6, 9, 0), output_path=self.path))
        login.assert_called_once()
        logout.assert_called_once()
        generate.assert_called_once()

    def test_refresh_if_needed_logout_even_on_generate_failure(self):
        payload = {'exact_through': '2025-12-31', 'generated_at': '2026-01-05T09:00:00',
                   'dates': ['2026-12-15']}
        self.path.write_text(json.dumps(payload), encoding='utf-8')
        with patch.object(self.module, '_session_login', return_value=True), \
                patch.object(self.module, '_session_logout') as logout, \
                patch.object(self.module, 'generate', side_effect=RuntimeError('boom')):
            with self.assertRaises(RuntimeError):
                self.module.refresh_if_needed(
                    now=datetime(2027, 1, 6, 9, 0), output_path=self.path)
        logout.assert_called_once()

    def test_refresh_if_needed_aborts_when_login_fails(self):
        with patch.object(self.module, '_session_login', return_value=False), \
                patch.object(self.module, 'generate') as generate:
            with self.assertRaises(RuntimeError):
                self.module.refresh_if_needed(
                    now=datetime(2027, 1, 6, 9, 0), output_path=self.path)
        generate.assert_not_called()


class DailyUpdateIntegrationTests(unittest.TestCase):
    """验证日更流程末尾挂接：日历刷新失败不中断已同步数据。"""

    def _load_impl(self):
        path = PROJECT_ROOT / 'scripts' / 'update_daily_data.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        func = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == '_update_all_stocks_impl')
        module = types.ModuleType('daily_impl_test')
        module.__dict__.update(
            os=os, datetime=datetime, print=print, PROJECT_ROOT=str(PROJECT_ROOT),
            config=types.SimpleNamespace(
                WORKERS_NUM=4,
                TrainingConfig=types.SimpleNamespace(CURRENT_CACHE_DIR='cache'),
            ),
            BaostockDataManager=Mock(), DATABASE_PATH=':memory:',
            _socket_timeout=contextlib.nullcontext,
            _stdout_to_log=lambda: contextlib.nullcontext('unused.log'),
        )
        exec(compile(ast.fix_missing_locations(ast.Module(
            body=[func], type_ignores=[])), str(path), 'exec'), module.__dict__)
        return module

    def test_calendar_step_failure_does_not_propagate(self):
        module = self._load_impl()
        module.BaostockDataManager.return_value.init_all_stocks = Mock()
        module.BaostockDataManager.return_value.close = Mock()
        module._latest_stock_date = Mock(return_value='2026-12-15')
        module._run_index_and_macro_step = Mock(return_value=True)
        refresh = Mock(side_effect=RuntimeError('calendar boom'))
        calendar_module = types.ModuleType('scripts.generate_trade_calendar')
        calendar_module.refresh_if_needed = refresh
        with patch.dict(sys.modules, {'scripts.generate_trade_calendar': calendar_module}), \
                contextlib.redirect_stdout(io.StringIO()):
            module._update_all_stocks_impl(do_index=False, do_money=False, do_industry=False)
        refresh.assert_called_once()

    def test_calendar_step_invoked_after_other_steps(self):
        module = self._load_impl()
        order = []
        manager = module.BaostockDataManager.return_value
        manager.init_all_stocks = Mock(side_effect=lambda *a, **k: order.append('stocks'))
        manager.close = Mock()
        module._latest_stock_date = Mock(return_value='2026-12-15')
        module._run_index_and_macro_step = Mock(side_effect=lambda *a, **k: order.append('index'))
        refresh = Mock(side_effect=lambda: order.append('calendar'))
        calendar_module = types.ModuleType('scripts.generate_trade_calendar')
        calendar_module.refresh_if_needed = refresh
        select_module = types.ModuleType('scripts.select_stocks')
        select_module._update_factor_cache_incremental = Mock(
            side_effect=lambda *a, **k: order.append('factors'))
        select_module.get_all_stock_codes = Mock(return_value=[])
        with patch.dict(sys.modules, {
                'scripts.generate_trade_calendar': calendar_module,
                'scripts.select_stocks': select_module,
        }), contextlib.redirect_stdout(io.StringIO()):
            module._update_all_stocks_impl(do_index=False, do_money=False, do_industry=False)
        self.assertEqual(order[-1], 'calendar')
        self.assertIn('factors', order)


if __name__ == '__main__':
    unittest.main()
