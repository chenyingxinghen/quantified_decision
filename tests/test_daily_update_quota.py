"""配额 / 季度护栏的回归测试。不访问行情 API、不碰生产数据库。

背景（2026-10-05~07 连续三晚定时任务 exit 1）：
  * 财务增量每晚为全市场 5000+ 只各请求一次「2026Q4」——报告期 12-31 还没到，
    答案必然是空，纯烧配额；
  * 配额打满后每个 worker 仍会为剩下每只股票各开 8 次 SQLite 连接抛异常，
    白跑几小时把日志刷到 1MB；
  * 指数落库排在个股阶段之后，被配额饿死，`ingest_index` 抛出的
    QuotaExceededError 无人接住 → 进程 exit 1 → 调度器的覆盖校验和成交价
    回填全被跳过（而当天日线其实早就写好了）。

这里只用模拟的行情 API 和临时数据库。
"""
import ast
import concurrent.futures
import contextlib
import io
import sqlite3
import sys
import tempfile
import types
import unittest
from datetime import datetime
from pathlib import Path
from typing import Optional
from unittest.mock import Mock, patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = PROJECT_ROOT / 'core' / 'data' / 'baostock_main.py'


def load_functions(path, names, **namespace):
    """把指定顶层函数抽出来单独执行，省掉整个模块的导入副作用。"""
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    functions = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name in names]
    assert {node.name for node in functions} == set(names)
    module = types.ModuleType(path.stem)
    module.__dict__.update(namespace)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'),
         module.__dict__)
    return module


class QuarterPublishedTests(unittest.TestCase):
    """报告期没过完的季度不该发请求。"""

    def setUp(self):
        self.mod = load_functions(MAIN_PATH, ['quarter_published'],
                                  datetime=datetime, Optional=Optional,
                                  QUARTER_ENDS={1: '03-31', 2: '06-30',
                                                3: '09-30', 4: '12-31'})

    def test_current_quarter_unfinished_is_not_requested(self):
        # 2026-10-08：Q3 报告期已过（值得问），Q4 报告期 12-31 还没到（一定为空）
        self.assertTrue(self.mod.quarter_published(2026, 3, '2026-10-08'))
        self.assertFalse(self.mod.quarter_published(2026, 4, '2026-10-08'))

    def test_boundary_is_strict(self):
        # 报告期最后一天当天仍不可能有报表；次日才开始值得问
        self.assertFalse(self.mod.quarter_published(2026, 3, '2026-09-30'))
        self.assertTrue(self.mod.quarter_published(2026, 3, '2026-10-01'))

    def test_historical_quarters_are_requested(self):
        for year, quarter in [(2025, 1), (2025, 4), (2026, 1), (2026, 2)]:
            self.assertTrue(self.mod.quarter_published(year, quarter, '2026-10-08'))


class DrainFuturesQuotaTests(unittest.TestCase):
    """配额打满时立刻收手，不要为剩下几千只各抛一遍异常。"""

    def setUp(self):
        # 每次读时钟走 10s：让「距上次查额度 ≥5s」在第一次循环就成立，
        # 免得测试为了跨过节流阈值去真的 sleep。
        self.clock = [1000.0]

        def tick():
            self.clock[0] += 10.0
            return self.clock[0]

        self.pbar = Mock()
        self.mod = load_functions(
            MAIN_PATH, ['_drain_futures'],
            time=types.SimpleNamespace(time=tick),
            quota_remaining=lambda: 0,
            TASK_TIMEOUT_SECONDS=120,
            TASK_HARD_TIMEOUT_SECONDS=300,
            TASK_MAX_STALLS=5,
            _kill_executor_workers=lambda executor: None,
        )

    @staticmethod
    def _batch(n):
        """n 个真实 Future，字典值用代码串（函数只用它来打印/回传）。"""
        futures = {}
        for i in range(n):
            f = concurrent.futures.Future()
            f.set_result(None)
            futures[f] = f'code{i:03d}'
        return futures

    def test_aborts_on_first_round_once_quota_is_gone(self):
        futures = self._batch(4)
        order = list(futures)
        # 第一轮只完成 1 个，剩余 3 个仍 pending；配额已耗尽
        fake_wait = Mock(return_value=([order[0]], order[1:]))

        with patch.object(concurrent.futures, 'wait', fake_wait):
            remaining, killed, abort_reason = self.mod._drain_futures(
                futures, self.pbar, task_label='finance', executor=None)

        self.assertEqual(abort_reason, 'quota')
        self.assertFalse(killed)
        # 按提交顺序回传未处理的，交给调用方（它据此停止，不再重建进程池）
        self.assertEqual(remaining, [futures[f] for f in order[1:]])
        # 关键：只等了一轮就把剩下的取消了，没有继续 grind
        self.assertEqual(fake_wait.call_count, 1)
        # 1 次是结算已完成的那只，3 次是被取消的
        self.assertEqual(self.pbar.update.call_count, 1 + 3)

    def test_runs_to_completion_when_quota_is_available(self):
        self.mod.quota_remaining = lambda: 9999
        futures = self._batch(3)
        order = list(futures)
        fake_wait = Mock(return_value=(order, []))

        with patch.object(concurrent.futures, 'wait', fake_wait):
            remaining, killed, abort_reason = self.mod._drain_futures(
                futures, self.pbar, task_label='daily', executor=None)

        self.assertEqual(remaining, [])
        self.assertFalse(killed)
        self.assertIsNone(abort_reason)
        self.assertEqual(self.pbar.update.call_count, 3)


class IndexMacroStepTests(unittest.TestCase):
    def setUp(self):
        from core.data.baostock_fetcher_methods import QuotaExceededError
        from scripts import update_daily_data

        self.updater = update_daily_data
        self.quota_error = QuotaExceededError

    def _run(self, do_index=True, do_money=True):
        return self.updater._run_index_and_macro_step(
            do_index, do_money, '2005-01-01', index_end='2026-12-01', incremental=True,
        )

    def test_reports_quota_failure_without_raising(self):
        with patch.object(self.updater, 'update_index_and_macro',
                          side_effect=self.quota_error('Daily Baostock API quota exceeded')), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertFalse(self._run())
        self.assertIn('不撤销已同步的个股行情', output.getvalue())

    def test_reports_partial_failure_without_raising(self):
        with patch.object(self.updater, 'update_index_and_macro', return_value=False), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertFalse(self._run())
        self.assertIn('未完全成功', output.getvalue())

    def test_passes_flags_and_stock_date_through(self):
        with patch.object(self.updater, 'update_index_and_macro', return_value=True) as update:
            self.assertTrue(self._run(False, True))
        self.assertEqual(update.call_args.kwargs, {
            'index_end': '2026-12-01', 'do_index': False, 'do_money': True, 'incremental': True,
        })


class IndexIngestTests(unittest.TestCase):
    def setUp(self):
        from scripts import update_daily_data

        self.updater = update_daily_data
        self.target = '2026-12-01'
        self.previous = '2026-11-30'
        self.codes = update_daily_data.INDEX_CODES
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = str(Path(temp.name) / 'daily.db')
        db_patch = patch.object(update_daily_data, 'DATABASE_PATH', self.db)
        db_patch.start()
        self.addCleanup(db_patch.stop)
        self.connection = sqlite3.connect(self.db)
        self.addCleanup(self.connection.close)
        self.connection.execute('CREATE TABLE daily_data(code TEXT, date TEXT)')
        self.connection.executemany('INSERT INTO daily_data VALUES (?, ?)', [
            ('000001', day) for day in ('2026-11-27', self.previous, self.target)
        ])
        self.connection.execute(update_daily_data.INDEX_DDL)
        self.connection.executemany(
            'INSERT INTO index_daily(code, date, close, preclose, pctChg) VALUES (?, ?, 10, 10, 0)',
            [(code, day) for code in self.codes for day in ('2026-11-27', self.previous)],
        )
        self.connection.commit()

    @staticmethod
    def _result(code, day, change='0'):
        return types.SimpleNamespace(fields=['date', 'code', 'close', 'preclose', 'pctChg'],
                                     data=[[day, code, '10', '10', change]])

    def test_first_index_failure_does_not_stop_the_rest_and_rerun_only_queries_missing_codes(self):
        def fetch(_method, *, code, **_):
            if code == self.codes[0]:
                return None
            if code == self.codes[1]:
                return self._result(code, self.previous)
            if code == self.codes[2]:
                return self._result(code, self.target, 'nan')
            return self._result(code, self.target)

        with patch('core.data.baostock_fetcher_methods._bs_query', side_effect=fetch) as query:
            self.assertFalse(self.updater.ingest_index('2005-01-01', self.target))
        self.assertEqual([c.kwargs['code'] for c in query.call_args_list], list(self.codes))
        self.assertTrue(all(c.kwargs['start_date'] == self.target and c.kwargs['end_date'] == self.target
                            for c in query.call_args_list))
        self.assertEqual({code for code, in self.connection.execute(
            'SELECT code FROM index_daily WHERE date=?', (self.target,))}, set(self.codes[3:]))

        def recover(_method, *, code, **_):
            return self._result(code, self.target)

        with patch('core.data.baostock_fetcher_methods._bs_query', side_effect=recover) as query:
            self.assertTrue(self.updater.ingest_index('2005-01-01', self.target))
            self.assertTrue(self.updater.ingest_index('2005-01-01', self.target))
        self.assertEqual([c.kwargs['code'] for c in query.call_args_list], list(self.codes[:3]))

    def test_ingest_backfills_an_interior_gap_without_overwriting_current_bars(self):
        code = self.codes[0]
        with self.connection:
            self.connection.execute('DELETE FROM index_daily WHERE code=? AND date=?', (code, self.previous))
            self.connection.executemany(
                'INSERT INTO index_daily(code, date, close, preclose, pctChg) VALUES (?, ?, 10, 10, 0)',
                [(c, self.target) for c in self.codes],
            )
        result = self._result(code, self.previous)
        result.data += self._result(code, self.target, '2').data
        with patch('core.data.baostock_fetcher_methods._bs_query', return_value=result) as query:
            self.assertTrue(self.updater.ingest_index('2005-01-01', self.target))
        query.assert_called_once()
        self.assertEqual(query.call_args.kwargs['code'], code)
        self.assertEqual(query.call_args.kwargs['start_date'], self.previous)
        self.assertEqual(list(self.connection.execute(
            'SELECT date, pctChg FROM index_daily WHERE code=? AND date>=? ORDER BY date',
            (code, self.previous),
        )), [(self.previous, 0.0), (self.target, 0.0)])

    def test_index_only_uses_existing_stock_date_without_running_full_update(self):
        with patch.object(sys, 'argv', ['update_daily_data.py', '--only-index-macro', '--skip-money',
                                        '--end', self.target]), \
                patch.object(self.updater, 'datetime', wraps=datetime) as clock, \
                patch.object(self.updater, '_run_index_and_macro_step', return_value=False) as index_step, \
                patch.object(self.updater, 'update_all_stocks') as full_update:
            clock.now.return_value = datetime(2026, 12, 2, 8)
            self.assertEqual(self.updater.main(), 1)
        index_step.assert_called_once_with(True, False, '2005-01-01', index_end=self.target, incremental=True)
        full_update.assert_not_called()


if __name__ == '__main__':
    unittest.main()
