"""每日更新的日志/调度回归测试，不访问行情 API 或生产数据库。

只加载待测函数，避免 app.deps 的导入期数据库初始化。
"""
import ast
import asyncio
import contextlib
from datetime import datetime, timedelta
import logging
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import signal
import sys
import tempfile
import textwrap
import types
import unittest
from unittest.mock import Mock, patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPDATER_PATH = PROJECT_ROOT / 'scripts' / 'update_daily_data.py'
SCHEDULER_PATH = PROJECT_ROOT / 'quantification-system' / 'backend' / 'app' / 'scheduler.py'


def load_functions(path, names, **namespace):
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    functions = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name in names]
    assert {node.name for node in functions} == set(names)
    module = types.ModuleType(path.stem)
    module.__dict__.update(namespace)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), module.__dict__)
    return module


class DailyUpdateTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        os.environ.pop('QUANT_DAILY_UPDATE_LOG', None)
        self.addCleanup(environment.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.updater = load_functions(
            UPDATER_PATH, ['_stdout_to_log', '_socket_timeout', 'update_all_stocks'],
            contextlib=contextlib, datetime=datetime, os=os, sys=sys, socket=socket,
            PROJECT_ROOT=str(self.root), BAOSTOCK_SOCKET_TIMEOUT=30,
            _update_all_stocks_impl=Mock(),
        )
        self.scheduler = load_functions(
            SCHEDULER_PATH, ['_terminate_daily_update_process', '_run_daily_data_update', 'daily_data_update_job'],
            datetime=datetime, os=os, sys=sys, subprocess=subprocess, asyncio=asyncio,
            signal=signal, DAILY_UPDATE_TIMEOUT_SECONDS=12 * 60 * 60,
            logger=logging.getLogger('test_daily_scheduler'),
            get_project_root=lambda: str(self.root),
            verify_daily_update=Mock(), auto_fill_paper_trading_prices=Mock(),
        )

    def test_utf8_stdout_stderr_append_and_restore(self):
        original = sys.stdout, sys.stderr
        for _ in range(2):
            with self.updater._stdout_to_log() as log_path:
                print('更新完成 ✓')
                print('错误详情 ⚠', file=sys.stderr)
                # 行缓冲应立即落盘，不必等任务结束。
                self.assertIn('更新完成 ✓', Path(log_path).read_text(encoding='utf-8'))
            self.assertEqual((sys.stdout, sys.stderr), original)
        contents = Path(log_path).read_text(encoding='utf-8')
        self.assertEqual(contents.count('更新完成 ✓'), 2)
        self.assertEqual(contents.count('错误详情 ⚠'), 2)

    def test_missing_or_broken_console_is_not_touched(self):
        broken = Mock()
        broken.flush.side_effect = OSError(6, 'invalid handle')
        broken.write.side_effect = OSError(6, 'invalid handle')
        for stream in (None, broken):
            with self.subTest(stream=stream):
                with patch.object(sys, 'stdout', stream), patch.object(sys, 'stderr', stream):
                    with patch.object(os, 'dup2', side_effect=AssertionError('must not replace fd 1')):
                        with self.updater._stdout_to_log():
                            print('日志正常')
                    self.assertIs(sys.stdout, stream)
                    self.assertIs(sys.stderr, stream)
        broken.flush.assert_not_called()
        broken.write.assert_not_called()

    def test_inherited_log_reuses_child_streams_without_reopening_file(self):
        original = sys.stdout, sys.stderr
        inherited = str(self.root / 'parent.log')
        with patch.dict(os.environ, {'QUANT_DAILY_UPDATE_LOG': inherited}):
            with patch('builtins.open', side_effect=AssertionError('must reuse parent handles')):
                with self.updater._stdout_to_log() as log_path:
                    self.assertEqual(log_path, inherited)
                    self.assertEqual((sys.stdout, sys.stderr), original)

    def test_body_failure_propagates_and_restores_streams_and_timeout(self):
        original = sys.stdout, sys.stderr
        old_timeout = socket.getdefaulttimeout()
        error = RuntimeError('update failed')
        self.updater._update_all_stocks_impl.side_effect = error
        with self.assertRaises(RuntimeError) as caught:
            self.updater.update_all_stocks()
        self.assertIs(caught.exception, error)
        self.assertEqual((sys.stdout, sys.stderr), original)
        self.assertEqual(socket.getdefaulttimeout(), old_timeout)
        self.updater._update_all_stocks_impl.assert_called_once_with(
            incremental=True, workers=None, start_date=None, end_date='2030-01-01',
            do_index=True, do_money=True, do_industry=True, index_start='2005-01-01',
        )

    def test_log_open_failure_is_not_reported_as_success(self):
        with patch('builtins.open', side_effect=PermissionError('log not writable')):
            with self.assertRaises(PermissionError):
                self.updater.update_all_stocks()
        self.updater._update_all_stocks_impl.assert_not_called()

    def test_subprocess_has_explicit_handles_and_utf8_environment(self):
        original = sys.stdout, sys.stderr
        env = os.environ.copy()
        process = Mock()
        process.wait.return_value = 0
        with patch.object(subprocess, 'Popen', return_value=process) as spawn:
            log_path = self.scheduler._run_daily_data_update()
        args, kwargs = spawn.call_args
        self.assertEqual(args[0], [sys.executable, '-u', str(self.root / 'scripts' / 'update_daily_data.py')])
        self.assertEqual(kwargs['cwd'], str(self.root))
        self.assertEqual(kwargs['stdin'], subprocess.DEVNULL)
        self.assertEqual(kwargs['stdout'].name, log_path)
        self.assertEqual(kwargs['env']['QUANT_DAILY_UPDATE_LOG'], log_path)
        self.assertTrue(kwargs['stdout'].closed)
        self.assertEqual(kwargs['stderr'], subprocess.STDOUT)
        self.assertEqual(kwargs['start_new_session'], os.name != 'nt')
        process.wait.assert_called_once_with(timeout=12 * 60 * 60)
        self.assertEqual(kwargs['env']['PYTHONIOENCODING'], 'utf-8')
        self.assertEqual(kwargs['env']['PYTHONUNBUFFERED'], '1')
        self.assertEqual(dict(os.environ), env)
        self.assertEqual((sys.stdout, sys.stderr), original)

    def test_timeout_terminates_process_tree_and_reports_log_path(self):
        process = Mock(pid=123)
        timeout = subprocess.TimeoutExpired('update', 12 * 60 * 60)
        process.wait.side_effect = timeout
        with patch.object(subprocess, 'Popen', return_value=process):
            with patch.object(self.scheduler, '_terminate_daily_update_process') as terminate:
                with self.assertLogs('test_daily_scheduler', level='ERROR'):
                    with self.assertRaisesRegex(RuntimeError, '43200 秒.*已终止.*daily_update_') as caught:
                        self.scheduler._run_daily_data_update()
        self.assertIs(caught.exception.__cause__, timeout)
        terminate.assert_called_once_with(process)

    def test_windows_termination_targets_only_child_tree_and_reaps_process(self):
        process = Mock(pid=123)
        process.poll.return_value = 1
        with patch.object(os, 'name', 'nt'), patch.object(subprocess, 'run') as terminate:
            self.scheduler._terminate_daily_update_process(process)
        terminate.assert_called_once_with(
            ['taskkill', '/PID', '123', '/T', '/F'],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
            check=True, timeout=30,
        )
        process.kill.assert_not_called()
        process.wait.assert_called_once_with(timeout=30)

    def test_posix_termination_targets_new_session_process_group(self):
        process = Mock(pid=123)
        process.poll.return_value = 1
        with patch.object(os, 'name', 'posix'), patch.object(os, 'killpg', create=True) as terminate:
            with patch.object(signal, 'SIGKILL', 9, create=True):
                self.scheduler._terminate_daily_update_process(process)
        terminate.assert_called_once_with(123, 9)
        process.wait.assert_called_once_with(timeout=30)

    def test_cleanup_failure_still_reaps_parent_without_claiming_tree_cleaned(self):
        process = Mock(pid=123)
        process.poll.return_value = None
        error = subprocess.CalledProcessError(1, ['taskkill'])
        with patch.object(os, 'name', 'nt'), patch.object(subprocess, 'run', side_effect=error):
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                self.scheduler._terminate_daily_update_process(process)
        self.assertIs(caught.exception, error)
        process.kill.assert_called_once()
        process.wait.assert_called_once_with(timeout=30)

    def test_already_exited_process_is_reaped_without_cleanup_error(self):
        process = Mock(pid=123)
        process.poll.return_value = 1
        error = subprocess.CalledProcessError(128, ['taskkill'])
        with patch.object(os, 'name', 'nt'), patch.object(subprocess, 'run', side_effect=error):
            self.scheduler._terminate_daily_update_process(process)
        process.kill.assert_not_called()
        process.wait.assert_called_once_with(timeout=30)

    def write_child(self, code):
        script = self.root / 'scripts' / 'update_daily_data.py'
        script.parent.mkdir(exist_ok=True)
        script.write_text(textwrap.dedent(code), encoding='utf-8')

    def test_real_spawn_worker_stdout_and_stderr_reach_log(self):
        self.write_child('''
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing
            import sys

            def worker():
                print('worker stdout 中文 ✓', flush=True)
                print('worker stderr 中文 ⚠', file=sys.stderr, flush=True)
                return 42

            if __name__ == '__main__':
                assert sys.stdin.read() == ''
                print('parent stdout 中文 ✓', flush=True)
                print('parent stderr 中文 ⚠', file=sys.stderr, flush=True)
                with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as pool:
                    assert pool.submit(worker).result(timeout=30) == 42
        ''')
        log_path = self.scheduler._run_daily_data_update()
        contents = Path(log_path).read_text(encoding='utf-8')
        for expected in ('parent stdout 中文 ✓', 'parent stderr 中文 ⚠',
                         'worker stdout 中文 ✓', 'worker stderr 中文 ⚠'):
            self.assertIn(expected, contents)

    def test_real_child_failure_includes_exit_code_and_log_path(self):
        self.write_child('''
            import sys
            print('失败原因 ✓', file=sys.stderr, flush=True)
            sys.exit(7)
        ''')
        with self.assertRaisesRegex(RuntimeError, '退出码 7.*daily_update_') as caught:
            self.scheduler._run_daily_data_update()
        self.assertIsInstance(caught.exception.__cause__, subprocess.CalledProcessError)
        logs = list((self.root / 'diagnose_output').glob('*.log'))
        self.assertEqual(len(logs), 1)
        self.assertIn('失败原因 ✓', logs[0].read_text(encoding='utf-8'))

    def test_real_timeout_reaps_updater_and_spawned_worker(self):
        import psutil

        pid_file = self.root / 'worker.pid'
        self.write_child(f'''
            from pathlib import Path
            import os
            import subprocess
            import sys
            import time

            child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
            Path({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8')
            print('parent/worker ready for timeout', flush=True)
            time.sleep(60)
        ''')
        real_spawn = subprocess.Popen
        spawned = []

        def spawn(*args, **kwargs):
            process = real_spawn(*args, **kwargs)
            spawned.append(process)
            return process

        with patch.object(self.scheduler, 'DAILY_UPDATE_TIMEOUT_SECONDS', 3):
            with patch.object(subprocess, 'Popen', side_effect=spawn):
                with self.assertLogs('test_daily_scheduler', level='ERROR'):
                    with self.assertRaisesRegex(RuntimeError, '3 秒.*已终止'):
                        self.scheduler._run_daily_data_update()
        self.assertEqual(len(spawned), 2 if os.name == 'nt' else 1)
        self.assertIsNotNone(spawned[0].returncode)
        self.assertTrue(pid_file.exists(), 'worker did not start before timeout')
        worker_pid = int(pid_file.read_text(encoding='utf-8'))
        try:
            worker = psutil.Process(worker_pid)
        except psutil.NoSuchProcess:
            worker = None
        if worker is not None and worker.status() != psutil.STATUS_ZOMBIE:
            try:
                worker.wait(timeout=3)
            except psutil.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=3)
                self.fail('timeout cleanup left the spawned worker running')
        logs = list((self.root / 'diagnose_output').glob('*.log'))
        self.assertIn('parent/worker ready for timeout', logs[0].read_text(encoding='utf-8'))

    def test_apscheduler_releases_instance_after_update_timeout(self):
        from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED
        from apscheduler.executors.asyncio import AsyncIOExecutor
        from apscheduler.schedulers.asyncio import AsyncIOScheduler

        self.write_child('''
            import time
            print('waiting for timeout', flush=True)
            time.sleep(60)
        ''')

        async def run_jobs():
            executor = AsyncIOExecutor()
            scheduler = AsyncIOScheduler(executors={'default': executor})
            job = scheduler.add_job(
                self.scheduler.daily_data_update_job, 'interval', hours=24,
                id='daily_data_update', max_instances=1,
            )
            events = []
            finished = asyncio.Event()
            scheduler.add_listener(
                lambda event: (events.append(event), finished.set()),
                EVENT_JOB_ERROR | EVENT_JOB_EXECUTED,
            )
            scheduler.start(paused=True)
            try:
                executor.submit_job(job, [datetime.now(scheduler.timezone)])
                await asyncio.wait_for(finished.wait(), timeout=10)
                self.assertEqual(events[0].code, EVENT_JOB_ERROR)
                self.assertIsInstance(events[0].exception, RuntimeError)
                self.assertEqual(executor._instances[job.id], 0)
                self.scheduler.verify_daily_update.assert_not_called()
                self.scheduler.auto_fill_paper_trading_prices.assert_not_called()
                finished.clear()
                with patch.object(self.scheduler, '_run_daily_data_update', return_value='done.log'):
                    executor.submit_job(job, [datetime.now(scheduler.timezone)])
                    await asyncio.wait_for(finished.wait(), timeout=10)
                self.assertEqual(events[1].code, EVENT_JOB_EXECUTED)
                self.assertEqual(executor._instances[job.id], 0)
                self.scheduler.verify_daily_update.assert_called_once()
                self.scheduler.auto_fill_paper_trading_prices.assert_called_once()
            finally:
                scheduler.shutdown()
                await asyncio.sleep(0)

        with patch.object(self.scheduler, 'DAILY_UPDATE_TIMEOUT_SECONDS', 0.3):
            with self.assertLogs('test_daily_scheduler', level='ERROR'):
                asyncio.run(run_jobs())

    def test_real_updater_redirect_and_spawn_worker_share_parent_log(self):
        helpers = str(PROJECT_ROOT / 'tests' / 'test_daily_update_scheduler.py')
        self.write_child(f'''
            import contextlib
            from datetime import datetime
            import multiprocessing
            import os
            import runpy
            import sys

            def worker():
                print('worker 完整输出 ✓', flush=True)
                print('worker 完整错误 ⚠', file=sys.stderr, flush=True)

            if __name__ == '__main__':
                helpers = runpy.run_path({helpers!r}, run_name='regression_helpers')
                module = helpers['load_functions'](
                    helpers['UPDATER_PATH'], ['_stdout_to_log'],
                    contextlib=contextlib, datetime=datetime, os=os, sys=sys,
                    PROJECT_ROOT=os.getcwd(),
                )
                with module._stdout_to_log():
                    print('parent 日志起点 ✓', flush=True)
                    child = multiprocessing.get_context('spawn').Process(target=worker)
                    child.start()
                    child.join(10)
                    if child.exitcode != 0:
                        raise RuntimeError('worker failed')
                    print('parent 日志终点 ✓', flush=True)
        ''')
        log_path = self.scheduler._run_daily_data_update()
        contents = Path(log_path).read_text(encoding='utf-8')
        for expected in ('parent 日志起点 ✓', 'worker 完整输出 ✓',
                         'worker 完整错误 ⚠', 'parent 日志终点 ✓'):
            self.assertEqual(contents.count(expected), 1)

    def test_failed_job_raises_and_skips_success_hooks(self):
        error = OSError(6, 'invalid handle')
        with patch.object(self.scheduler, '_run_daily_data_update', side_effect=error):
            with self.assertLogs('test_daily_scheduler', level='ERROR') as logs:
                with self.assertRaises(OSError) as caught:
                    asyncio.run(self.scheduler.daily_data_update_job())
        self.assertIs(caught.exception, error)
        self.assertIsNotNone(logs.records[0].exc_info)
        self.scheduler.verify_daily_update.assert_not_called()
        self.scheduler.auto_fill_paper_trading_prices.assert_not_called()

    def test_apscheduler_emits_error_event_on_failure(self):
        from apscheduler.events import EVENT_JOB_ERROR
        from apscheduler.executors.base import run_coroutine_job

        job = types.SimpleNamespace(
            id='daily_data_update', func=self.scheduler.daily_data_update_job,
            args=(), kwargs={}, misfire_grace_time=None,
        )
        error = RuntimeError('child update failed')
        with patch.object(self.scheduler, '_run_daily_data_update', side_effect=error):
            with self.assertLogs('test_daily_scheduler', level='ERROR'):
                events = asyncio.run(run_coroutine_job(
                    job, 'default', [datetime.now()], 'test_daily_scheduler',
                ))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].code, EVENT_JOB_ERROR)
        self.assertIs(events[0].exception, error)

    def test_successful_job_runs_hooks_in_order(self):
        calls = []
        self.scheduler.verify_daily_update.side_effect = lambda: calls.append('verify')
        self.scheduler.auto_fill_paper_trading_prices.side_effect = lambda: calls.append('fill')
        with patch.object(self.scheduler, '_run_daily_data_update', side_effect=lambda: calls.append('update')):
            asyncio.run(self.scheduler.daily_data_update_job())
        self.assertEqual(calls, ['update', 'verify', 'fill'])

    @unittest.skipUnless(sys.platform == 'win32', 'requires WindowsConsoleIO')
    def test_windows_console_handle_survives_redirect(self):
        code = textwrap.dedent('''
            import ctypes
            import io
            import os
            import runpy
            import sys

            helpers = runpy.run_path(sys.argv[1], run_name='regression_helpers')
            module = helpers['load_functions'](
                helpers['UPDATER_PATH'], ['_stdout_to_log'],
                contextlib=helpers['contextlib'], datetime=helpers['datetime'],
                os=os, sys=sys, PROJECT_ROOT=sys.argv[2],
            )
            ctypes.WinDLL('kernel32', use_last_error=True).AllocConsole()
            try:
                fd = os.open('CONOUT$', os.O_RDWR)
            except OSError:
                sys.exit(77)
            os.dup2(fd, 1)
            os.close(fd)
            original = sys.stdout
            sys.stdout = io.TextIOWrapper(io._WindowsConsoleIO(1, 'w', closefd=False), encoding='utf-8')
            try:
                print('Before redirect', flush=True)
                with module._stdout_to_log() as path:
                    print('Inside redirect 中文 ✓', flush=True)
                print('After redirect', flush=True)
            finally:
                sys.stdout = original
        ''')
        result = subprocess.run(
            [sys.executable, '-c', code, str(Path(__file__).resolve()), str(self.root)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding='utf-8', errors='replace', timeout=30,
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode == 77:
            self.skipTest('Windows console unavailable')
        self.assertEqual(result.returncode, 0, result.stderr)
        logs = list((self.root / 'diagnose_output').glob('*.log'))
        self.assertEqual(len(logs), 1)
        self.assertIn('Inside redirect 中文 ✓', logs[0].read_text(encoding='utf-8'))


class DailyCoverageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.daily_path = root / 'daily.db'
        self.meta_path = root / 'meta.db'
        now = datetime.now()
        if now.hour < 17 or (now.hour == 17 and now.minute < 30):
            now -= timedelta(days=1)
        self.target = now.strftime('%Y-%m-%d')
        self.previous = (now - timedelta(days=1)).strftime('%Y-%m-%d')
        self.stale = (now - timedelta(days=31)).strftime('%Y-%m-%d')
        with contextlib.closing(sqlite3.connect(self.daily_path)) as connection:
            connection.execute('CREATE TABLE daily_data(code TEXT, date TEXT)')
            connection.executemany('INSERT INTO daily_data VALUES (?, ?)', [
                ('600000', self.target), ('600001', self.previous), ('600002', self.stale),
            ])
            connection.commit()
        with contextlib.closing(sqlite3.connect(self.meta_path)) as connection:
            connection.execute('CREATE TABLE sync_status(code TEXT, last_daily_sync TEXT)')
            connection.execute('INSERT INTO sync_status VALUES (?, ?)', ('600001', self.target))
            connection.execute('CREATE TABLE api_quota(date TEXT, count INTEGER)')
            connection.execute('INSERT INTO api_quota VALUES (?, 5)', (self.target,))
            connection.commit()
        config = types.ModuleType('config.baostock_config')
        config.DATABASE_PATH = str(self.daily_path)
        config.META_DB_PATH = str(self.meta_path)
        config.COVERAGE_ACTIVE_WINDOW_DAYS = 30
        patcher = patch.dict(sys.modules, {'config.baostock_config': config})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.scheduler = load_functions(
            SCHEDULER_PATH, ['verify_daily_update'],
            logger=logging.getLogger('test_daily_coverage'),
        )

    def test_warning_names_missing_codes_and_actual_dates_without_hiding_gaps(self):
        with self.assertLogs('test_daily_coverage', level='WARNING') as logs:
            self.scheduler.verify_daily_update()
        output = '\n'.join(logs.output)
        self.assertIn('已覆盖 1/2 只', output)
        self.assertIn('缺失 1 只', output)
        self.assertIn('sync_status谎言 1 只', output)
        self.assertIn(f'600001(MAX(date)={self.previous}, sync={self.target})', output)
        self.assertIn('剔除长期停牌 1 只', output)

    def test_complete_coverage_logs_success_without_missing_details(self):
        with contextlib.closing(sqlite3.connect(self.daily_path)) as connection:
            connection.execute('UPDATE daily_data SET date=? WHERE code=?',
                               (self.target, '600001'))
            connection.commit()
        with self.assertLogs('test_daily_coverage', level='INFO') as logs:
            self.scheduler.verify_daily_update()
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelname, 'INFO')
        self.assertIn('已覆盖 2/2 只', logs.output[0])
        self.assertIn('缺失 0 只', logs.output[0])


if __name__ == '__main__':
    unittest.main()
