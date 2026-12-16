"""下单客户端连接守护的单测：全程 mock psutil / startfile / trader，不碰真实进程。"""
import sys
import threading
import types
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, PropertyMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from core.automation import connection_guard as cg
from config.automation_config import TRADER_EXE_PATH


def make_psutil(procs):
    """构造最小 psutil 替身；只实现守护器用到的接口。"""
    module = types.ModuleType('psutil')
    module.NoSuchProcess = type('NoSuchProcess', (Exception,), {})
    module.AccessDenied = type('AccessDenied', (Exception,), {})
    module.TimeoutExpired = type('TimeoutExpired', (Exception,), {})
    module.process_iter = Mock(return_value=list(procs))
    return module


def make_proc(pid, exe, name='xiadan.exe'):
    proc = Mock()
    proc.pid = pid
    proc.info = {'pid': pid, 'name': name, 'exe': exe}
    return proc


def make_trader(dry_run=False, connected=True, balance=None, exe=None):
    trader = Mock()
    trader.dry_run = dry_run
    trader.is_connected = connected
    trader.client_exe_path = exe or TRADER_EXE_PATH
    trader.get_balance.return_value = balance
    trader.connect.return_value = True
    trader.user = None
    return trader


class ConnectionGuardTests(unittest.TestCase):
    def setUp(self):
        self.trader = make_trader(balance={'可用': 100000.0, '总资产': 200000.0})
        self.guard = cg.ConnectionGuard(
            self.trader, fail_threshold=1,
            cooldown_sec=300, safety_margin_sec=120,
        )

    # ── 窗口判定 ────────────────────────────────────────────
    def test_window_boundaries_and_safety_margin(self):
        buy_in = datetime(2026, 12, 15, 9, 20)
        sell_in = datetime(2026, 12, 15, 14, 55)
        self.assertTrue(self.guard.in_trade_window(buy_in))
        self.assertTrue(self.guard.in_trade_window(sell_in))
        # 买入窗口开始前 120s 内也算窗口内，只重连不杀进程。
        self.assertTrue(self.guard.in_trade_window(
            datetime(2026, 12, 15, 9, 14), margin_sec=self.guard.safety_margin_sec))
        self.assertFalse(self.guard.in_trade_window(
            datetime(2026, 12, 15, 10, 0), margin_sec=self.guard.safety_margin_sec))
        self.assertFalse(self.guard.in_trade_window(datetime(2026, 12, 15, 15, 30)))

    # ── 探测只读 ────────────────────────────────────────────
    def test_probe_is_readonly_when_disconnected(self):
        trader = make_trader(connected=False, balance={'可用': 1.0})
        guard = cg.ConnectionGuard(trader, fail_threshold=1)
        with patch.dict(sys.modules, {'psutil': make_psutil([])}):
            result = guard.probe()
        self.assertFalse(result['healthy'])
        self.assertEqual(result['detail'], 'not_connected')
        trader.connect.assert_not_called()
        trader.get_balance.assert_not_called()

    def test_probe_reads_balance_and_reports_gui_failure(self):
        trader = make_trader(balance=None)
        guard = cg.ConnectionGuard(trader, fail_threshold=1)
        proc = make_proc(123, guard.exe_path)
        with patch.dict(sys.modules, {'psutil': make_psutil([proc])}):
            result = guard.probe()
        self.assertTrue(result['process_alive'])
        self.assertFalse(result['gui_ready'])
        self.assertFalse(result['healthy'])
        trader.get_balance.assert_called_once()

    # ── 窗口内：只重连不杀进程 ───────────────────────────────
    def test_in_window_reconnects_without_killing_process(self):
        trader = make_trader(balance=None)
        guard = cg.ConnectionGuard(trader, fail_threshold=1)
        proc = make_proc(123, guard.exe_path)
        with patch.dict(sys.modules, {'psutil': make_psutil([proc])}), \
                patch.object(cg.os, 'startfile', create=True) as startfile, \
                patch.object(cg.time, 'time', return_value=1000.0):
            ok = guard.ensure_connected(now=datetime(2026, 12, 15, 9, 20))
        self.assertTrue(ok)
        trader.connect.assert_called_once()
        proc.kill.assert_not_called()
        startfile.assert_not_called()

    # ── 窗口外：kill + 重启 + 重连 ───────────────────────────
    def test_outside_window_hard_restarts(self):
        trader = make_trader(balance=None)
        guard = cg.ConnectionGuard(trader, fail_threshold=1)
        proc = make_proc(123, guard.exe_path)
        with patch.dict(sys.modules, {'psutil': make_psutil([proc])}), \
                patch.object(cg.os, 'startfile', create=True) as startfile, \
                patch.object(cg.time, 'time', return_value=1000.0), \
                patch.object(cg.time, 'sleep'):
            ok = guard.ensure_connected(now=datetime(2026, 12, 15, 10, 0))
        self.assertTrue(ok)
        proc.kill.assert_called_once()
        startfile.assert_called_once_with(guard.exe_path)
        trader.connect.assert_called_once()

    def test_exact_path_matching_does_not_touch_other_processes(self):
        guard = cg.ConnectionGuard(self.trader, fail_threshold=1)
        good = make_proc(123, guard.exe_path)
        same_name_wrong_path = make_proc(456, r'F:\other\xiadan.exe')
        market_app = make_proc(789, r'F:\同花顺\hexin.exe', name='hexin.exe')
        ps = make_psutil([good, same_name_wrong_path, market_app])
        with patch.dict(sys.modules, {'psutil': ps}):
            matched = guard._client_processes()
        self.assertEqual([p.pid for p in matched], [123])
        same_name_wrong_path.kill.assert_not_called()
        market_app.kill.assert_not_called()

    # ── 阈值 / 冷却 ──────────────────────────────────────────
    def test_consecutive_failures_threshold_defers_recovery_outside_window(self):
        """窗口外、进程存活但 GUI 不可读：需达阈值才硬重启；窗口内则立即重连。"""
        trader = make_trader(balance=None)
        guard = cg.ConnectionGuard(trader, fail_threshold=3)
        proc = make_proc(123, guard.exe_path)  # 进程存活 → 非 hard_lost
        with patch.dict(sys.modules, {'psutil': make_psutil([proc])}), \
                patch.object(cg.time, 'time', return_value=1000.0), \
                patch.object(cg.os, 'startfile', create=True):
            self.assertFalse(guard.ensure_connected(now=datetime(2026, 12, 15, 10, 0)))
            self.assertFalse(guard.ensure_connected(now=datetime(2026, 12, 15, 10, 0)))
            trader.connect.assert_not_called()
            self.assertTrue(guard.ensure_connected(now=datetime(2026, 12, 15, 10, 0)))
        trader.connect.assert_called_once()

    def test_restart_cooldown_prevents_second_restart(self):
        trader = make_trader(balance=None)
        guard = cg.ConnectionGuard(trader, fail_threshold=1)
        proc = make_proc(123, guard.exe_path)
        # 每次 ensure_connected 的 process_iter 要在 kill 前返回进程、kill 后返回空，
        # 但 fake 不模拟删除；这里用同一列表即可，冷却会拦住第二次。
        with patch.dict(sys.modules, {'psutil': make_psutil([proc])}), \
                patch.object(cg.os, 'startfile', create=True) as startfile, \
                patch.object(cg.time, 'time', return_value=1000.0), \
                patch.object(cg.time, 'sleep'):
            self.assertTrue(guard.ensure_connected(now=datetime(2026, 12, 15, 10, 0)))
            self.assertFalse(guard.ensure_connected(now=datetime(2026, 12, 15, 10, 5)))
        self.assertEqual(startfile.call_count, 1)
        self.assertEqual(proc.kill.call_count, 1)

    # ── 下单锁 ──────────────────────────────────────────────
    def test_probe_and_recovery_skip_while_trade_action_holds_lock(self):
        guard = cg.ConnectionGuard(self.trader, fail_threshold=1)
        entered = threading.Event()
        release = threading.Event()

        def hold():
            with guard.trade_action():
                entered.set()
                release.wait(5)

        thread = threading.Thread(target=hold, daemon=True)
        thread.start()
        self.assertTrue(entered.wait(3))
        try:
            result = guard.probe()
            self.assertTrue(result['skipped'])
            self.assertTrue(guard.ensure_connected(now=datetime(2026, 12, 15, 9, 20)))
            self.trader.connect.assert_not_called()
        finally:
            release.set()
            thread.join(timeout=3)

    # ── dry_run ─────────────────────────────────────────────
    def test_dry_run_never_touches_real_process(self):
        trader = make_trader(dry_run=True, balance={'可用': 1.0})
        guard = cg.ConnectionGuard(trader, fail_threshold=1)
        with patch.dict(sys.modules, {'psutil': make_psutil([])}), \
                patch.object(cg.os, 'startfile', create=True) as startfile:
            self.assertTrue(guard.ensure_connected(now=datetime(2026, 12, 15, 10, 0)))
            self.assertTrue(guard.startup_connect(now=datetime(2026, 12, 15, 10, 0)))
        startfile.assert_not_called()
        trader.connect.assert_called_once()

    # ── 启动恢复 ────────────────────────────────────────────
    def test_startup_connect_restarts_when_first_connect_fails(self):
        trader = make_trader(balance=None)
        trader.connect.side_effect = [False, True]
        guard = cg.ConnectionGuard(trader, fail_threshold=1)
        proc = make_proc(123, guard.exe_path)
        with patch.dict(sys.modules, {'psutil': make_psutil([proc])}), \
                patch.object(cg.os, 'startfile', create=True) as startfile, \
                patch.object(cg.time, 'time', return_value=1000.0), \
                patch.object(cg.time, 'sleep'):
            ok = guard.startup_connect(now=datetime(2026, 12, 15, 8, 30))
        self.assertTrue(ok)
        startfile.assert_called_once()
        self.assertEqual(trader.connect.call_count, 2)

    def test_startup_connect_regrabs_foreground_after_success(self):
        trader = make_trader(balance={'可用': 100.0})
        user = Mock()
        user._grab_foreground = Mock()
        user._main = Mock()
        trader.user = user
        guard = cg.ConnectionGuard(trader, fail_threshold=1)
        with patch.dict(sys.modules, {'psutil': make_psutil([])}):
            ok = guard.startup_connect(now=datetime(2026, 12, 15, 10, 0))
        self.assertTrue(ok)
        user._grab_foreground.assert_called_once_with(user._main.handle)
        user._main.set_focus.assert_called_once()

    def test_startup_connect_does_not_restart_in_window(self):
        trader = make_trader(balance=None)
        trader.connect.side_effect = [False, False, False]
        guard = cg.ConnectionGuard(trader, fail_threshold=1)
        with patch.dict(sys.modules, {'psutil': make_psutil([])}), \
                patch.object(cg.os, 'startfile', create=True) as startfile:
            ok = guard.startup_connect(now=datetime(2026, 12, 15, 9, 20))
        self.assertFalse(ok)
        startfile.assert_not_called()


class LivelockFixTests(unittest.TestCase):
    """2026-12-16 事故修复：句柄失效识别 + 软重连不受锁阻塞 + 窗口内即时重连。"""

    def test_disconnect_error_tokens_include_invalid_handle(self):
        from core.automation.trader_interface import is_disconnect_error
        for msg in ('Handle 10813514 is not a vaild window handle',
                    'not a valid window handle', 'no active desktop'):
            with self.subTest(msg=msg):
                self.assertTrue(is_disconnect_error(msg))
        self.assertFalse(is_disconnect_error('资金不足'))

    def test_get_balance_marks_disconnected_on_invalid_handle(self):
        """get_balance 遇句柄失效须置 is_connected=False（旧判据漏掉→买入不重连）。"""
        from core.automation.trader_interface import AutoTrader
        trader = AutoTrader.__new__(AutoTrader)  # 跳过 __init__ 的目录创建
        trader.dry_run = False
        trader.is_connected = True
        # easytrader 的 balance 是 property：用一个读取即抛异常的替身对象
        class BrokenUser:
            @property
            def balance(self):
                raise RuntimeError('Handle 10813514 is not a vaild window handle')

        trader.user = BrokenUser()
        with patch('core.automation.trader_interface.logger'):
            self.assertIsNone(trader.get_balance())
        self.assertFalse(trader.is_connected)

    def test_soft_reconnect_not_blocked_by_trade_lock(self):
        """软重连不需要 trade_action 锁：持锁期间仍能重连（旧实现被饿死）。"""
        trader = make_trader(balance=None)
        guard = cg.ConnectionGuard(trader, fail_threshold=2)
        entered = threading.Event()
        release = threading.Event()

        def hold():
            with guard.trade_action():
                entered.set()
                release.wait(5)

        thread = threading.Thread(target=hold, daemon=True)
        thread.start()
        self.assertTrue(entered.wait(3))
        try:
            # 买入持锁期间，主动软重连（买入 job 场景）仍可执行
            self.assertTrue(guard.soft_reconnect_now())
            trader.connect.assert_called_once()
        finally:
            release.set()
            thread.join(timeout=3)

    def test_window_hard_loss_reconnects_immediately_before_threshold(self):
        """窗口内进程已不在（硬失联）：第 1 次探测就重连，不等 2 次阈值。"""
        trader = make_trader(balance={'可用': 1.0})
        guard = cg.ConnectionGuard(trader, fail_threshold=2)
        with patch.dict(sys.modules, {'psutil': make_psutil([])}), \
                patch.object(cg.time, 'time', return_value=1000.0):
            ok = guard.ensure_connected(now=datetime(2026, 12, 15, 9, 20))
        self.assertTrue(ok)
        trader.connect.assert_called_once()

    def test_soft_reconnect_throttled_within_interval(self):
        """窗口内多次探测，60s 内只重连一次，避免抖动。"""
        trader = make_trader(balance={'可用': 1.0})
        guard = cg.ConnectionGuard(trader, fail_threshold=2)
        with patch.dict(sys.modules, {'psutil': make_psutil([])}), \
                patch.object(cg.time, 'time', return_value=1000.0):
            self.assertTrue(guard.ensure_connected(now=datetime(2026, 12, 15, 9, 20)))
            # 第二次探测：节流挡住，返回 False，但不再调 connect
            guard._consecutive_failures = 1
            self.assertFalse(guard.ensure_connected(now=datetime(2026, 12, 15, 9, 21)))
        trader.connect.assert_called_once()


if __name__ == '__main__':
    unittest.main()
