"""
主调度脚本 (Main Entry for Automation)

集成了多模块。通常设置在每天定时启动。
1. 前一晚或当日早盘: 计算选股信号 (select_stocks.py)
2. 开盘时间: 执行买入 (controller.execute_buys)  → 挂涨停价确保开盘成交
3. 尾盘时间: 执行卖出 (controller.execute_sells) → 挂跌停价确保收盘成交

信号执行逻辑完全对齐回测:
  - 开盘买入 = 回测中 next_day_open 成交
  - 尾盘止损/止盈/时间止损卖出 = 回测中以 close/stop_loss/take_profit 成交
"""

import sys
import os
import time
import logging
import json
import threading
import ctypes
from datetime import datetime, timedelta
from typing import List, Dict, Optional

# 添加项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.automation.trader_interface import AutoTrader
from core.automation.connection_guard import ConnectionGuard
from core.automation.execution_controller import (
    ExecutionController, numpy_json_default, DataFreshnessError,
    check_market_data_freshness, check_buy_signal_freshness, is_trading_day,
)
from config.automation_config import (
    AUTO_MIN_CONFIDENCE, AUTO_TOP_N, MAX_POSITIONS_AUTO,
    BUY_WINDOW_START, BUY_WINDOW_END, SELL_WINDOW_START, SELL_WINDOW_END,
    SIGNAL_PRIMARY_TIME, SIGNAL_FALLBACK_TIME,
    CONNECTION_HEALTH_LEAD_MINUTES, CONNECTION_HEALTH_TAIL_MINUTES,
    DRY_RUN
)
from config.baostock_config import SYSTEM_DATA_DIR, DATABASE_PATH

# 信号存档目录
SIGNALS_DIR = os.path.join(SYSTEM_DATA_DIR, "automation", "signals")

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(PROJECT_ROOT,'database','system_data','automation','logs', "main.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("AutoTraderApp")

def save_signals_to_file(signals: List[Dict]):
    """将每日信号持久化到 JSON 文件以供重启恢复，并同步更新统一信号库"""
    if not os.path.exists(SIGNALS_DIR):
        os.makedirs(SIGNALS_DIR, exist_ok=True)
    
    today_str = datetime.now().strftime("%Y%m%d")
    today_date_str = datetime.now().strftime("%Y-%m-%d")
    daily_file_path = os.path.join(SIGNALS_DIR, f"signals_{today_str}.json")
    unified_file_path = os.path.join(SIGNALS_DIR, "signals.json")
    
    try:
        # 1. 保存到日文件
        daily_json = json.dumps(signals, ensure_ascii=False, indent=4,
                                default=numpy_json_default)
        with open(daily_file_path, 'w', encoding='utf-8') as f:
            f.write(daily_json)
        logger.info(f"今日信号已存档至: {daily_file_path}")
        
        # 2. 更新统一信号库
        if os.path.exists(unified_file_path):
            try:
                with open(unified_file_path, 'r', encoding='utf-8') as f:
                    unified_data = json.load(f)
            except Exception as e:
                logger.warning(f"读取统一信号库失败，创建新的: {e}")
                unified_data = {"signals": [], "by_stock_code": {}}
        else:
            unified_data = {"signals": [], "by_stock_code": {}}
        
        # 添加新信号
        for signal in signals:
            stock_code = signal["stock_code"]
            # 添加到signals数组
            unified_signal = {
                "stock_code": stock_code,
                "signal_date": today_date_str,
                "data_date": signal.get('data_date'),
                "factor_date": signal.get('factor_date'),
                "confidence": signal["confidence"],
                "current_price": signal["current_price"],
                "stop_loss": signal["stop_loss"],
                "take_profit": signal["take_profit"]
            }
            unified_data["signals"].append(unified_signal)
            
            # 更新by_stock_code索引
            if stock_code not in unified_data["by_stock_code"]:
                unified_data["by_stock_code"][stock_code] = {
                    "latest_signal_date": today_date_str,
                    "signals": []
                }
            else:
                # 更新最新信号日期
                if today_date_str > unified_data["by_stock_code"][stock_code]["latest_signal_date"]:
                    unified_data["by_stock_code"][stock_code]["latest_signal_date"] = today_date_str
            
            # 添加信号记录
            unified_data["by_stock_code"][stock_code]["signals"].append({
                "signal_date": today_date_str,
                "data_date": signal.get('data_date'),
                "factor_date": signal.get('factor_date'),
                "confidence": signal["confidence"],
                "current_price": signal["current_price"],
                "stop_loss": signal["stop_loss"],
                "take_profit": signal["take_profit"]
            })
        
        # 保存更新后的统一信号库
        unified_json = json.dumps(unified_data, ensure_ascii=False, indent=4,
                                  default=numpy_json_default)
        with open(unified_file_path, 'w', encoding='utf-8') as f:
            f.write(unified_json)
        logger.info(f"统一信号库已更新: {unified_file_path}")
        
    except Exception as e:
        logger.error(f"存档信号失败: {e}")

def load_signals_from_file() -> Optional[List[Dict]]:
    """从本地存档读取今日信号 (当日系统重启恢复用)"""
    today_str = datetime.now().strftime("%Y%m%d")
    file_path = os.path.join(SIGNALS_DIR, f"signals_{today_str}.json")
    
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                signals = json.load(f)
            check_buy_signal_freshness(signals, DATABASE_PATH, datetime.now())
            logger.info(f"成功从本地存档加载今日信号 ({today_str})，共 {len(signals)} 条。")
            return signals
        except Exception as e:
            logger.error(f"读取存档信号失败: {e}")
    return None

def get_latest_signals() -> List[Dict]:
    """
    获取今日信号。直接复用 MLFactorBacktestStrategy，保证与回测逻辑完全一致。
    """
    try:
        data_date = check_market_data_freshness(DATABASE_PATH, datetime.now())
    except DataFreshnessError as e:
        logger.error(f"数据时效检查未通过，停止生成买入信号: {e}")
        return []

    from config.automation_config import (AUTO_MODEL_PATH, AUTO_NORM_STATS_PATH,
                                         AUTO_TOP_N, AUTO_ENSEMBLE_MODEL_PATHS)
    from core.backtest.strategies.ml_factor_strategy import MLFactorBacktestStrategy
    from scripts.select_stocks import (
        _update_factor_cache_incremental, get_all_stock_codes,
        load_model_feature_names, resolve_production_cache_dir,
    )

    logger.info("正在获取今日信号")
    logger.info(f"  配置: top_n={AUTO_TOP_N}, min_confidence={AUTO_MIN_CONFIDENCE}")

    # 缓存目录按模型绑定清单解析，不再写死 TrainingConfig.CACHE_DIR（那是复权
    # 修复前的旧共享缓存，也没有 T115 的 idx_* 列）。清单缺失/错版会直接抛，
    # 实盘宁可不出票也不能在错版面板上打分。
    cache_dir = resolve_production_cache_dir(AUTO_MODEL_PATH)
    model_features = load_model_feature_names(AUTO_MODEL_PATH)
    logger.info(f"  因子缓存: {cache_dir}"
                f"{f' (模型 {len(model_features)} 列)' if model_features else ''}")

    # 先刷新因子缓存，确保 select_for_live 使用最新数据
    try:
        logger.info("正在增量更新因子缓存...")
        all_codes = get_all_stock_codes(DATABASE_PATH)
        _update_factor_cache_incremental(
            db_path=DATABASE_PATH,
            codes=all_codes,
            cache_dir=cache_dir,
            target_features=model_features,
            end_date=data_date,
        )
        logger.info(f"因子缓存增量更新步骤结束（请求 {len(all_codes)} 只股票，实际覆盖待校验）。")
    except Exception as e:
        logger.error(f"因子缓存更新失败，停止生成买入信号: {e}", exc_info=True)
        return []

    try:
        if AUTO_ENSEMBLE_MODEL_PATHS:
            logger.info(f"  等权集成: {1 + len(AUTO_ENSEMBLE_MODEL_PATHS)} 个成员"
                        f"（逐日截面分位后平均）")
        strategy = MLFactorBacktestStrategy(
            model_path=AUTO_MODEL_PATH,
            min_confidence=AUTO_MIN_CONFIDENCE,
            cache_dir=cache_dir,
            norm_stats_path=AUTO_NORM_STATS_PATH,
            ensemble_model_paths=list(AUTO_ENSEMBLE_MODEL_PATHS),
            # 实盘只需要 data_date 当日的因子行。不裁窗口会把 5473 个 parquet 的
            # 全历史 × 325 列读成约 18 GB 常驻矩阵，而真正用到的只有 1 行/股。
            preload_start=data_date,
            preload_end=data_date,
        )
        strategy.initialize()

        from config import automation_config
        import config.strategy_config as sc
        
        # 设置实盘专用筛选条件（自动化优先、sc 兜底）
        criteria = {
            'min_market_cap': getattr(automation_config, 'AUTO_MIN_MARKET_CAP', None) 
                             if getattr(automation_config, 'AUTO_MIN_MARKET_CAP', None) is not None 
                             else sc.MIN_MARKET_CAP,
            'max_pe': getattr(automation_config, 'AUTO_MAX_PE', None) 
                     if getattr(automation_config, 'AUTO_MAX_PE', None) is not None 
                     else sc.MAX_PE,
            'max_zcfzl': getattr(automation_config, 'AUTO_MAX_ZCFZL', None) 
                        if getattr(automation_config, 'AUTO_MAX_ZCFZL', None) is not None 
                        else sc.MAX_ZCFZL,
            'min_price': getattr(automation_config, 'AUTO_MIN_PRICE', None) 
                        if getattr(automation_config, 'AUTO_MIN_PRICE', None) is not None 
                        else sc.MIN_PRICE,
            'max_price': getattr(automation_config, 'AUTO_MAX_PRICE', None) 
                        if getattr(automation_config, 'AUTO_MAX_PRICE', None) is not None 
                        else sc.MAX_PRICE,
            'include_st': getattr(automation_config, 'AUTO_INCLUDE_ST', None) 
                         if getattr(automation_config, 'AUTO_INCLUDE_ST', None) is not None 
                         else sc.INCLUDE_ST,
            'markets': getattr(automation_config, 'SELECTOR_MARKETS', None) 
                      if getattr(automation_config, 'SELECTOR_MARKETS', None) is not None 
                      else sc.SELECTOR_MARKETS,
            'apply_filter': getattr(automation_config, 'AUTO_APPLY_FILTER', sc.ENABLE_FUNDAMENTAL_FILTER)
        }
        
        try:
            results = strategy.select_for_live(
                db_path=DATABASE_PATH,
                top_n=AUTO_TOP_N,
                criteria=criteria,
                data_date=data_date,
            )
        finally:
            strategy.cleanup()

        logger.info(f"信号获取完成，共 {len(results)} 只。")
        if results:
            check_buy_signal_freshness(results, DATABASE_PATH, datetime.now())
            save_signals_to_file(results)
        return results
    except Exception as e:
        logger.error(f"获取信号失败: {e}", exc_info=True)
        return []


def recover_signals_on_startup(controller) -> List[Dict]:
    """启动时补跑当日信号生成，仅限 08:00:00–09:30:00。

    APScheduler 不会补跑进程启动前已经错过的 08:00 任务，所以窗口内启动且
    没有当日存档时要补跑一次；窗口外启动（盘前过早、盘中过晚、收盘后）一律
    不检查存档也不生成信号，避免用未就绪或已过期的数据打分。
    08:45 还有一次定时兜底，两处都靠当日存档去重。
    """
    now = datetime.now()
    now_str = now.strftime('%H:%M:%S')
    if not ('08:00:00' <= now_str <= '09:30:00'):
        logger.info("启动时间 %s 不在 08:00-09:30 信号补跑窗口内，跳过启动信号检查。", now_str)
        return []

    trading, source = is_trading_day(now)
    if not trading:
        logger.info("启动时间 %s 非交易日（判定来源: %s），跳过启动信号补跑。", now_str, source)
        return []

    signals = load_signals_from_file()
    if signals:
        return signals

    logger.info(
        "检测到今日尚未生成信号且当前为 %s（08:00-09:30 窗口内），正在手动触发同步与信号生成...",
        now_str,
    )
    controller.sync_positions(cleanup=False)
    return get_latest_signals()


def health_window_crons(lead_minutes: int, tail_minutes: int,
                        windows=((BUY_WINDOW_START, BUY_WINDOW_END),
                                 (SELL_WINDOW_START, SELL_WINDOW_END))):
    """生成连接健康检查的 cron 注册参数 [(hour, minute_expr), ...]。

    只围绕每个交易窗口（含前置 lead / 后置 tail 缓冲）逐分钟检查，
    跨小时自动切片。抽出为纯函数便于单测。
    """
    result = []
    for window_start, window_end in windows:
        sh, sm, _ = map(int, window_start.split(':'))
        eh, em, _ = map(int, window_end.split(':'))
        start_total = sh * 60 + sm - lead_minutes
        end_total = eh * 60 + em + tail_minutes
        cur = start_total
        while cur <= end_total:
            hour, minute = divmod(cur, 60)
            hour_end = min((hour + 1) * 60 - 1, end_total)
            minute_expr = ','.join(str(m) for m in range(minute, hour_end - hour * 60 + 1,4))
            result.append((hour, minute_expr))
            cur = hour_end + 1
    return result


def keep_display_awake():
    """
    防止系统锁屏/息屏 + 保持 SendInput 前台权限的后台线程。

    双重保活策略：
    1. SetThreadExecutionState：阻止显示器关闭和系统休眠
    2. 模拟鼠标原地微移：让 Windows 认为持续有用户输入，
       防止 ForegroundLockTimeout 策略回收 SendInput 前台权限，
       避免 pywinauto 报 'no active desktop' 错误。
    """
    ES_CONTINUOUS        = 0x80000000
    ES_SYSTEM_REQUIRED   = 0x00000001
    ES_DISPLAY_REQUIRED  = 0x00000002

    result = ctypes.windll.kernel32.SetThreadExecutionState(
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
    )
    if result:
        logger.info("已阻止系统锁屏和息屏 (SetThreadExecutionState)。")
    else:
        logger.warning("SetThreadExecutionState 调用失败，请手动设置电源计划防止锁屏。")

    # INPUT 结构体，用于 SendInput 模拟鼠标事件
    # MOUSEINPUT: dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_MOVE(0x0001), time=0, dwExtraInfo=0
    MOUSEEVENTF_MOVE = 0x0001

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", ctypes.c_long),
            ("dy", ctypes.c_long),
            ("mouseData", ctypes.c_ulong),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
        ]

    class INPUT(ctypes.Structure):
        class _INPUT(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT)]
        _anonymous_ = ("_input",)
        _fields_ = [("type", ctypes.c_ulong), ("_input", _INPUT)]

    def nudge_mouse():
        """原地微移鼠标 +1 再 -1，视觉上不可见但刷新系统活跃计时器"""
        inp = (INPUT * 2)()
        inp[0].type = 0  # INPUT_MOUSE
        inp[0].mi.dx = 1
        inp[0].mi.dy = 0
        inp[0].mi.dwFlags = MOUSEEVENTF_MOVE
        inp[1].type = 0
        inp[1].mi.dx = -1
        inp[1].mi.dy = 0
        inp[1].mi.dwFlags = MOUSEEVENTF_MOVE
        ctypes.windll.user32.SendInput(2, inp, ctypes.sizeof(INPUT))

    while True:
        time.sleep(60)  # 每分钟保活一次
        try:
            nudge_mouse()
        except Exception:
            pass
        # 同时续期 SetThreadExecutionState
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        )


def disable_foreground_lock_timeout():
    """
    将 ForegroundLockTimeout 设为 0，关闭 Windows 前台锁定超时策略。
    该策略默认值为 200000（约 200 秒），超时后后台进程无法通过 SendInput 注入输入事件。
    设为 0 表示永不超时，彻底解决 pywinauto 长时间无操作后报 'no active desktop' 的问题。
    需要管理员权限写入 HKCU，通常不需要 UAC 提权。
    """
    try:
        import winreg
        key_path = r"Control Panel\Desktop"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, "ForegroundLockTimeout", 0, winreg.REG_DWORD, 0)
        logger.info("ForegroundLockTimeout 已设为 0，前台锁定策略已关闭。")
    except Exception as e:
        logger.warning(f"无法修改 ForegroundLockTimeout: {e}，将依赖鼠标保活线程。")


def main_loop():
    """使用 APScheduler 调度的事件驱动主逻辑"""
    from apscheduler.schedulers.blocking import BlockingScheduler
    from apscheduler.triggers.cron import CronTrigger

    # 启动防锁屏线程（仅 Windows 有效）
    if sys.platform == 'win32':
        disable_foreground_lock_timeout()
        awake_thread = threading.Thread(target=keep_display_awake, daemon=True, name="KeepAwake")
        awake_thread.start()

    trader = AutoTrader()
    guard = ConnectionGuard(trader)
    # 注入守护器：买入读资金失败时可在锁内即时软重连重试一次。
    controller = ExecutionController(trader, guard=guard)

    # 初始化：交给连接守护器。启动失败不再直接退出进程，而是由守护器做
    # 有界重试 + （窗口外）重启下单程序；最终失败也保留调度器，让心跳
    # 和定时健康检查继续尝试恢复，避免一次启动抖动导致整天无人值守。
    if not guard.startup_connect():
        logger.error("启动连接失败，进入后台恢复模式（心跳/健康检查将持续尝试）。")
        if DRY_RUN:
            logger.warning("DRY_RUN 模式继续运行。")

    logger.info("-" * 60)

    # 启动时恢复或补跑今日信号（覆盖 08:00 任务已错过且尚未收盘的场景）。
    # 窗口外启动不会读存档，此时不要主动清空控制器：08:00 的定时任务会用
    # 当日存档重新装载买入列表（见 job_get_signals）。
    signals = recover_signals_on_startup(controller)
    if signals:
        controller.set_buy_signals(signals)

    scheduler = BlockingScheduler()

    def should_trade(job_name: str) -> bool:
        """主流程交易日门禁：按交易日历判定（日历不可用则降级 weekday）。

        连接健康检查/心跳不经过这里——非交易时段也要持续守护下单客户端。
        """
        trading, source = is_trading_day()
        if not trading:
            logger.info(f"[{job_name}] 今日非交易日（判定来源: {source}），跳过。")
        return trading

    def job_get_signals():
        """定时任务：盘前获取最新信号；已有当日存档则恢复买入列表，不重复打分。"""
        if not should_trade('信号生成'):
            return
        archived = load_signals_from_file()
        if archived:
            # 进程可能在窗口外启动（当时不读存档），控制器里还是空列表。
            # 存档已存在时只恢复，不重新打分，避免改变已确认的当日信号。
            controller.set_buy_signals(archived)
            logger.info("今日信号已存在，恢复买入列表并跳过重复获取。")
            return
        logger.info("=== 获取今日选股信号 ===")
        sigs = get_latest_signals()
        controller.set_buy_signals(sigs)

    def job_execute_buys():
        """定时任务：执行买入"""
        if not should_trade('买入'):
            return
        logger.info("=== 执行买入 ===")
        # 下单动作持锁：健康检查在锁内不探测、不重启，避免打断在途委托。
        with guard.trade_action():
            controller.execute_buys()

    def job_execute_sells():
        """定时任务：执行卖出（尾盘）"""
        if not should_trade('卖出'):
            return
        logger.info("=== 执行尾盘卖出 ===")
        with guard.trade_action():
            controller.execute_sells()

    def job_connection_health():
        """连接健康检查：失联时按窗口策略重连/重启。窗口内只重连不杀进程。"""
        guard.ensure_connected()

    def job_heartbeat():
        """心跳日志 + 连接健康快照（真正的恢复由 job_connection_health 负责）"""
        logger.info(f"心跳 | 客户端状态: {'已连接' if trader.is_connected else '未连接'} | {datetime.now().strftime('%H:%M:%S')}")

    def job_update_entry_prices():
        """买入窗口结束后，用实盘成本价修正 entry_price"""
        if not should_trade('成本价修正'):
            return
        logger.info("=== 修正入场价（成本价同步）===")
        controller.update_entry_prices_from_positions()

    def job_reconcile_unknown():
        """买卖窗口结束后，只读核验 UNKNOWN 委托并回写 tracking，不重发。"""
        if not should_trade('UNKNOWN 核验'):
            return
        logger.info("=== 核验 UNKNOWN 委托 ===")
        controller.reconcile_unknown_orders()

    # 配置任务调度
    # 1. 每天上午 08:00 获取今日选股信号；08:45 兜底（启动晚于 08:00 或日线未就绪）
    primary_h, primary_m, _ = map(int, SIGNAL_PRIMARY_TIME.split(':'))
    fallback_h, fallback_m, _ = map(int, SIGNAL_FALLBACK_TIME.split(':'))
    scheduler.add_job(job_get_signals, CronTrigger(day_of_week='mon-fri', hour=primary_h, minute=primary_m))
    scheduler.add_job(job_get_signals, CronTrigger(day_of_week='mon-fri', hour=fallback_h, minute=fallback_m))

    # 2. 从 BUY_WINDOW_START 到 BUY_WINDOW_END 期间，每隔一两分钟尝试买入
    start_buy_h, start_buy_m, _ = map(int, BUY_WINDOW_START.split(':'))
    end_buy_h, end_buy_m, _ = map(int, BUY_WINDOW_END.split(':'))
    # 为了简单起见，设定在指定的起始分钟运行，比如 9点 20-25 分每分钟执行一次
    scheduler.add_job(job_execute_buys, CronTrigger(day_of_week='mon-fri', hour=start_buy_h, minute=f"{start_buy_m}-{end_buy_m}"))

    # 2b. 买入窗口结束后 1 分钟，用实盘成本价修正 entry_price
    scheduler.add_job(job_update_entry_prices, CronTrigger(day_of_week='mon-fri', hour=end_buy_h, minute=end_buy_m + 1))

    # 2c. 买/卖窗口结束后 2 分钟，统一核验下单当刻落下的 UNKNOWN 委托。
    # 只查当日成交/委托并回写 tracking，绝不重发委托。
    buy_reconcile_at = datetime.strptime(BUY_WINDOW_END, '%H:%M:%S') + timedelta(minutes=2)
    sell_reconcile_at = datetime.strptime(SELL_WINDOW_END, '%H:%M:%S') + timedelta(minutes=2)
    scheduler.add_job(job_reconcile_unknown, CronTrigger(
        day_of_week='mon-fri', hour=buy_reconcile_at.hour, minute=buy_reconcile_at.minute))
    scheduler.add_job(job_reconcile_unknown, CronTrigger(
        day_of_week='mon-fri', hour=sell_reconcile_at.hour, minute=sell_reconcile_at.minute))

    # 3. 从 SELL_WINDOW_START 到 SELL_WINDOW_END 期间，执行尾盘卖出
    start_sell_h, start_sell_m, _ = map(int, SELL_WINDOW_START.split(':'))
    end_sell_h, end_sell_m, _ = map(int, SELL_WINDOW_END.split(':'))
    scheduler.add_job(job_execute_sells, CronTrigger(day_of_week='mon-fri', hour=start_sell_h, minute=f"{start_sell_m}-{end_sell_m}"))

    # 4. 盘中心跳日志 (每半小时一次)
    scheduler.add_job(job_heartbeat, CronTrigger(day_of_week='mon-fri', hour="9-15", minute="0,30"))

    # 4b. 连接健康检查：只围绕两个交易窗口运行（含前置/后置缓冲）。
    #     非交易时段不需要维持下单程序会话；窗口内守护器即时软重连。
    for hour, minute_expr in health_window_crons(
            CONNECTION_HEALTH_LEAD_MINUTES, CONNECTION_HEALTH_TAIL_MINUTES):
        scheduler.add_job(job_connection_health, CronTrigger(
            day_of_week='mon-fri', hour=hour, minute=minute_expr))

    # 5. 启动时检查：如果当前就在交易窗口内，则立即触发一次买入/卖出检查
    now_str = datetime.now().strftime("%H:%M:%S")
    if BUY_WINDOW_START <= now_str <= BUY_WINDOW_END:
        logger.info(f"启动时正处于买入窗口 ({now_str})，立即触发买入任务...")
        job_execute_buys()
    elif SELL_WINDOW_START <= now_str <= SELL_WINDOW_END:
        logger.info(f"启动时正处于卖出窗口 ({now_str})，立即触发卖出任务...")
        job_execute_sells()

    logger.info("任务调度配置完毕。调度器已启动。")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("用户手动停止调度器。")

if __name__ == "__main__":
    try:
        main_loop()
    except Exception as e:
        logger.error(f"程序异常退出: {e}", exc_info=True)
