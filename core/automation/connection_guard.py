"""
下单客户端连接守护（失联检测 / 重连 / 重启）

背景：
  trader_interface.AutoTrader.is_connected 只在 get_balance/get_positions 抛出
  "no active desktop" 时才置 False。同花顺下单程序卡死（进程仍在、窗口句柄还在）
  时该标志会错误地保持 True，买卖窗口内所有 GUI 操作静默失败；而旧代码只有
  wait_for_desktop() 在买卖任务里被动等待，主调度心跳只打日志，没有恢复动作。

职责（单一）：
  1. probe(): 组合探测 = 下单进程存活(psutil, 路径精确匹配) + GUI 真可交互
     （实读一次 get_balance，而不是只读 is_connected 标志）。
  2. ensure_connected(): 连续失败达阈值后按窗口策略恢复——
     - 交易窗口内（含前置安全边距）：只重连（connect + 重抢前台），绝不杀进程；
     - 窗口外：先重连，仍失败则 kill 旧进程 -> 重启 -> 重连 -> 前台抢占。
  3. trade_action(): 下单动作锁。下单进行中不做 GUI 探测、不重启，避免打断在途委托。

安全护栏：
  - 只杀 exe 绝对路径与配置一致的进程，绝不误伤同花顺行情主程序；
  - 硬重启带连续失败阈值 + 冷却时间，避免抖动时反复重启；
  - 下单锁 acquire(blocking=False)：拿不到就跳过本轮恢复，不排队等待；
  - dry_run 下不操作任何真实进程。
"""

import logging
import os
import time
from datetime import datetime, timedelta
from typing import Dict, Optional

from config.automation_config import (
    BUY_WINDOW_START, BUY_WINDOW_END, SELL_WINDOW_START, SELL_WINDOW_END,
    CONNECTION_FAIL_THRESHOLD, CONNECTION_RESTART_COOLDOWN_SEC,
    CONNECTION_RESTART_SAFETY_MARGIN_SEC, CONNECTION_RESTART_TIMEOUT_SEC,
    TRADER_EXE_PATH,
)
from core.automation.trader_interface import is_disconnect_error

logger = logging.getLogger("ConnectionGuard")


def _parse_hhmmss(value: str) -> tuple:
    parts = [int(p) for p in str(value).split(':')]
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


def _to_seconds(hms: tuple) -> int:
    return hms[0] * 3600 + hms[1] * 60 + hms[2]


class ConnectionGuard:
    """下单客户端的连接健康检查与恢复。不依赖 APScheduler，便于单测注入。"""

    def __init__(self, trader, exe_path: Optional[str] = None,
                 fail_threshold: Optional[int] = None,
                 cooldown_sec: Optional[float] = None,
                 safety_margin_sec: Optional[float] = None):
        self.trader = trader
        exe = exe_path or getattr(trader, 'client_exe_path', None) or TRADER_EXE_PATH
        # 单测里 trader 常是 Mock，其属性不是 str；回退到配置路径避免 abspath 报错。
        if not isinstance(exe, (str, bytes)):
            exe = TRADER_EXE_PATH
        self.exe_path = os.path.normcase(os.path.abspath(exe))
        self.dry_run = bool(getattr(trader, 'dry_run', False))

        self.fail_threshold = max(1, int(fail_threshold or CONNECTION_FAIL_THRESHOLD))
        self.cooldown_sec = float(
            cooldown_sec if cooldown_sec is not None else CONNECTION_RESTART_COOLDOWN_SEC
        )
        self.safety_margin_sec = float(
            safety_margin_sec if safety_margin_sec is not None
            else CONNECTION_RESTART_SAFETY_MARGIN_SEC
        )

        # 下单动作锁：execute_buys/execute_sells 持锁期间禁止探测与重启。
        import threading
        self._trade_lock = threading.RLock()
        self._consecutive_failures = 0
        self._last_restart_ts = 0.0
        self._last_soft_reconnect_ts = 0.0

    # ── 锁 ──────────────────────────────────────────────────
    def trade_action(self):
        """上下文管理器：包住下单动作，期间守护线程不探测、不重启。"""
        return self._trade_lock

    def _lock_free(self) -> bool:
        """非阻塞抢锁；返回 False 表示下单进行中，本轮恢复必须跳过。"""
        return self._trade_lock.acquire(blocking=False)

    # ── 窗口判定 ────────────────────────────────────────────
    @staticmethod
    def _windows() -> tuple:
        return (
            (_parse_hhmmss(BUY_WINDOW_START), _parse_hhmmss(BUY_WINDOW_END)),
            (_parse_hhmmss(SELL_WINDOW_START), _parse_hhmmss(SELL_WINDOW_END)),
        )

    def in_trade_window(self, now: Optional[datetime] = None, margin_sec: float = 0.0) -> bool:
        now = now or datetime.now()
        cur = _to_seconds((now.hour, now.minute, now.second))
        for (start, end) in self._windows():
            lo = _to_seconds(start) - margin_sec
            hi = _to_seconds(end)
            if lo <= cur <= hi:
                return True
        return False

    # ── 探测 ────────────────────────────────────────────────
    def _client_processes(self) -> list:
        """找下单程序进程：exe 绝对路径精确匹配优先，路径不可读时退回进程名。"""
        import psutil
        name = os.path.basename(self.exe_path).lower()
        matched = []
        for proc in psutil.process_iter(['pid', 'name', 'exe']):
            try:
                info = proc.info
                pname = (info.get('name') or '').lower()
                pexe = info.get('exe') or ''
                if pexe:
                    if os.path.normcase(os.path.abspath(pexe)) != self.exe_path:
                        continue
                elif pname != name:
                    continue
                if pname == name or pexe:
                    matched.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return matched

    def _gui_ready(self, allow_reconnect: bool = True) -> tuple:
        """实读一次资金表验证 GUI 可交互。返回 (ready, detail)。

        allow_reconnect=False 用于纯探测路径：未连接直接判不就绪，
        避免 get_balance 内部隐式重连（长耗时 + 在锁内混入恢复动作）。
        """
        if not getattr(self.trader, 'is_connected', False):
            if not allow_reconnect:
                return False, 'not_connected'
            if not getattr(self.trader, 'connect', lambda: False)():
                return False, 'not_connected'
        try:
            balance = self.trader.get_balance()
        except Exception as e:
            msg = str(e)
            if is_disconnect_error(e):
                self.trader.is_connected = False
            return False, msg[:200]
        if not isinstance(balance, dict) or not balance:
            return False, 'balance_unreadable'
        return True, 'ok'

    def probe(self) -> Dict:
        """组合探测。下单进行中返回 skipped=True，绝不触碰 GUI。"""
        if not self._lock_free():
            return {'skipped': True, 'healthy': True, 'process_alive': None,
                    'gui_ready': None, 'detail': 'trade_in_progress'}
        try:
            if self.dry_run:
                return {'skipped': False, 'healthy': True, 'process_alive': True,
                        'gui_ready': True, 'detail': 'dry_run'}
            try:
                alive = bool(self._client_processes())
            except Exception as e:
                logger.warning(f"下单进程探测失败: {e}")
                alive = False
            ready, detail = self._gui_ready(allow_reconnect=False)
            healthy = alive and ready
            return {'skipped': False, 'healthy': healthy,
                    'process_alive': alive, 'gui_ready': ready, 'detail': detail}
        finally:
            self._trade_lock.release()

    # ── 恢复 ────────────────────────────────────────────────
    def _regrab_foreground(self) -> None:
        """重连后重新申请前台权限并聚焦主窗体，否则 type_keys 仍会报 no active desktop。"""
        if self.dry_run:
            return
        user = getattr(self.trader, 'user', None)
        if user is None:
            return
        try:
            grab = getattr(user, '_grab_foreground', None)
            main = getattr(user, '_main', None)
            if grab and main is not None:
                grab(main.handle)
                main.set_focus()
        except Exception as e:
            logger.warning(f"重抢前台失败: {e}")

    def _soft_reconnect(self) -> bool:
        """重连：重建 trader 连接并重抢前台。窗口内唯一允许的恢复手段。

        注意 trader.connect() 内部会 os.startfile 下单程序——对已在运行的同花顺
        只是激活窗口，不会 kill 也不会起第二个实例，因此符合「窗口内不杀进程」。
        真正的 kill + 重启只在 _hard_restart_body 里发生。
        """
        try:
            ok = self.trader.connect()
        except Exception as e:
            logger.error(f"重连抛异常: {e}")
            return False
        if not ok:
            return False
        self._regrab_foreground()
        return True

    def _kill_client(self) -> bool:
        import psutil
        procs = self._client_processes()
        if not procs:
            logger.info("未发现存活的下单进程，无需 kill。")
            return True
        killed = False
        for proc in procs:
            try:
                logger.warning(f"终止卡死的下单进程: pid={proc.pid} path={self.exe_path}")
                proc.kill()
                try:
                    proc.wait(timeout=10)
                except psutil.TimeoutExpired:
                    logger.warning(f"pid={proc.pid} 终止超时，继续后续流程。")
                killed = True
            except psutil.NoSuchProcess:
                killed = True
            except Exception as e:
                logger.error(f"终止 pid={proc.pid} 失败: {e}")
        return killed

    def _wait_process(self, timeout_sec: float = CONNECTION_RESTART_TIMEOUT_SEC) -> bool:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self._client_processes():
                return True
            time.sleep(1.0)
        return False

    def _hard_restart_body(self) -> bool:
        """硬重启主体：kill 旧进程 -> 启动 -> 重连。调用方须已持锁。"""
        now_ts = time.time()
        if (now_ts - self._last_restart_ts) < self.cooldown_sec:
            logger.info(f"重启冷却中（{self.cooldown_sec:.0f}s），跳过本轮。")
            return False
        self._last_restart_ts = now_ts

        if not self.dry_run:
            if not self._kill_client():
                logger.error("终止旧下单进程失败，放弃本轮重启。")
                return False
            try:
                os.startfile(self.exe_path)
                logger.warning(f"已重新启动下单程序: {self.exe_path}")
            except Exception as e:
                logger.error(f"启动下单程序失败: {e}")
                return False
            if not self._wait_process():
                logger.error("下单进程启动超时，放弃本轮重连。")
                return False

        return self._soft_reconnect()

    def _hard_restart(self) -> bool:
        """启动期调用：单线程阶段无需抢锁，且跳过冷却（首次启动必须能拉起）。"""
        self._last_restart_ts = 0.0
        return self._hard_restart_body()

    # 窗口内软重连的最小间隔：防止每次探测都重连造成抖动/抢占前台。
    SOFT_RECONNECT_MIN_INTERVAL_SEC = 60

    def soft_reconnect_now(self) -> bool:
        """买入 job 在锁内主动调用的即时软重连（不节流、不抢锁）。

        调用方已持 trade_action 锁（买入 job），无并发下单；软重连只重建
        pywinauto 连接，不杀进程、不提交委托，安全。
        """
        ok = self._soft_reconnect()
        if ok:
            self._last_soft_reconnect_ts = time.time()
            self._consecutive_failures = 0
        return ok

    def _soft_reconnect_throttled(self) -> Optional[bool]:
        """窗口内即时软重连（带节流）。None=节流跳过。

        软重连（trader.connect 重建 pywinauto 连接到现有窗口）不杀进程、不提交
        委托，属于安全操作，**不需要 trade_action 锁**——旧实现把它和硬重启
        一起挡在锁后，导致买入 job 每分钟拿锁时恢复被饿死（2026-12-16 事故）。
        """
        now_ts = time.time()
        if now_ts - self._last_soft_reconnect_ts < self.SOFT_RECONNECT_MIN_INTERVAL_SEC:
            logger.debug("软重连节流中，跳过本次。")
            return None
        self._last_soft_reconnect_ts = now_ts
        return self._soft_reconnect()

    def ensure_connected(self, now: Optional[datetime] = None) -> bool:
        """健康检查入口：按窗口策略恢复。返回是否已健康。

        并发口径（2026-12-16 修复）：
          - 软重连（窗口内）不需要锁，即时执行——它不碰在途委托，被锁挡住会
            造成恢复饥饿；
          - 只有硬重启（窗口外 kill 进程）才抢 trade_action 锁，且不排队等待。
        """
        result = self.probe()
        if result['skipped']:
            logger.debug("下单动作进行中，跳过本次健康检查。")
            return True
        if result['healthy']:
            self._consecutive_failures = 0
            return True

        self._consecutive_failures += 1
        logger.warning(
            f"下单客户端失联（第 {self._consecutive_failures}/{self.fail_threshold} 次）: "
            f"进程存活={result['process_alive']} GUI可交互={result['gui_ready']} "
            f"原因={result['detail']}"
        )
        now = now or datetime.now()
        in_window = self.in_trade_window(now, margin_sec=self.safety_margin_sec)

        if in_window:
            # 窗口内：不等阈值累积，进程已不在/句柄失效就立即软重连（带节流）。
            # 硬失联（进程不在）优先于阈值，避免"2 次 × 5 分钟"错过整个买入窗口。
            hard_lost = result['process_alive'] is False
            if hard_lost or self._consecutive_failures >= self.fail_threshold:
                ok = self._soft_reconnect_throttled()
                if ok is None:
                    return False
                if ok:
                    self._consecutive_failures = 0
                    logger.info("客户端恢复成功（窗口内即时重连）。")
                else:
                    logger.error("客户端恢复失败（窗口内即时重连）。")
                return ok
            return False

        # 窗口外：达阈值 + 硬重启（需抢锁，不排队）。
        if self._consecutive_failures < self.fail_threshold:
            return False
        if not self._lock_free():
            logger.warning("下单动作进行中，跳过本轮客户端重启（委托结果未确认前不碰客户端）。")
            return False

        try:
            ok = self._hard_restart_body()
        finally:
            self._trade_lock.release()

        if ok:
            self._consecutive_failures = 0
            logger.info("客户端恢复成功（窗口外重启+重连）。")
        else:
            logger.error("客户端恢复失败（窗口外重启+重连）。")
        return ok

    def startup_connect(self, now: Optional[datetime] = None) -> bool:
        """启动期连接：最多 3 次；卡死时窗口外允许强制重启。"""
        for attempt in range(1, 4):
            try:
                connected = bool(self.trader.connect())
            except Exception as e:
                logger.error(f"启动连接第 {attempt}/3 次抛异常: {e}")
                connected = False

            if not connected:
                if not self.dry_run and not self.in_trade_window(
                        now, margin_sec=self.safety_margin_sec):
                    logger.warning("启动连接失败，尝试重启下单程序后再连。")
                    if self._hard_restart():
                        self._consecutive_failures = 0
                        return True
                continue

            if self.dry_run:
                return True

            ready, detail = self._gui_ready()
            if ready:
                self._regrab_foreground()
                self._consecutive_failures = 0
                logger.info("启动连接成功，GUI 已验证可交互。")
                return True

            logger.warning(f"启动连接已建立但 GUI 不可交互（{detail}），第 {attempt}/3 次。")
            if not self.in_trade_window(now, margin_sec=self.safety_margin_sec):
                if self._hard_restart():
                    self._consecutive_failures = 0
                    return True
            else:
                self._regrab_foreground()

        logger.error("启动连接最终失败：下单程序不可用。")
        return False
