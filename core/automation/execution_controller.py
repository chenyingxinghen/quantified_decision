"""
交易控制中心 (Execution Engine)

负责根据选股信号计算仓位，并与 trader_interface 交互以执行买卖操作。
实现：开盘买入、盘中维持、尾盘卖出的闭环流程。

执行规则（与回测严格对齐）：
  1. 买入：在开盘时间窗（09:15~09:30）挂贴近涨停的限价委托，确保以开盘价附近成交。
     对应回测：next_day_open 成交。委托价走 core.factors.price_limits 的**实测**
     限额表，基准是**昨收**（法定口径），不是当前价。
  2. 卖出：仅在尾盘时间窗（14:50~14:57）检查退出条件，触发则挂贴近跌停的限价委托，
     确保以当日收盘价附近成交。
     对应回测：以 close / stop_loss / take_profit / time_stop 价格成交（均在尾盘）
  3. T+1 规则：当日买入的股票不能当日卖出。
  4. 时间止损：语义是「持满预测周期后只要没赚够就走」——
     `holding_days >= TIME_STOP_DAYS(7)` 且 `收益率 <= TIME_STOP_MIN_LOSS_PCT(+0.15)`。
     注意 TIME_STOP_MIN_LOSS_PCT 是**收益率上限**而非亏损下限：+0.15 意味着持满 7 日
     后除非浮盈超过 15% 否则一律清仓，这是策略的主要换手来源。判定与回测共用
     core.exit_rules.evaluate_exit，此处不重复实现。
  5. 仓位：单笔预算 = 总资产 / MAX_POSITIONS_AUTO（与回测 total_value/max_positions
     同口径），再以当前可用现金封顶。
"""

import sys
import os
import time
import json
import logging
import sqlite3
from bisect import bisect_left
from functools import lru_cache
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional, Any

# 添加项目根目录
from config.baostock_config import (
    PROJECT_ROOT, DATABASE_PATH, SYSTEM_DATA_DIR, COVERAGE_ACTIVE_WINDOW_DAYS,
    REQUIRED_INDEX_CODES,
)

from core.automation.trader_interface import AutoTrader
from config.automation_config import (
    SINGLE_BUY_RATIO, CASH_BUFFER, MAX_POSITIONS_AUTO,
    BUY_WINDOW_START, BUY_WINDOW_END, SELL_WINDOW_START, SELL_WINDOW_END,
    AUTO_MIN_DATA_COVERAGE, SELL_RETRY_MAX_ATTEMPTS,
)
from config.strategy_config import TIME_STOP_DAYS, TIME_STOP_MIN_LOSS_PCT
from core.exit_rules import evaluate_exit

from enum import Enum

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(PROJECT_ROOT,'database','system_data','automation','logs', "controller.log"), encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("ExecutionController")


def numpy_json_default(value):
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class DataFreshnessError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _load_trade_calendar(calendar_path=None):
    """从独立静态日历文件读交易日，与行情库解耦。

    2026-12-09 改动：12-02 曾把日历源改成 index_daily 的 DISTINCT date，
    但该"日历"只延伸到最后一根本地 K 线；早上 08:00 时今日数据尚未入库，
    `today <= days[-1]` 的前置检查必然失败。改读 generate_trade_calendar.py
    生成的静态文件：历史日期来自 baostock 权威日历，未来年份按 weekday 外推，
    休市日的行情校验仍由 check_market_data_freshness 兜底。

    fail-closed：文件缺失/为空/格式错误一律禁止自动买入。
    缓存 key 含 calendar_path，便于测试注入临时文件。
    """
    path = Path(calendar_path or Path(SYSTEM_DATA_DIR) / 'trade_calendar.json').resolve()
    if not path.exists():
        raise DataFreshnessError(f'无法读取本地交易日历，禁止自动买入: 文件不存在 {path}')
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        values = payload['dates'] if isinstance(payload, dict) else payload
        if not isinstance(values, (list, tuple)):
            raise ValueError('dates 字段不是列表')
        days = tuple(sorted({str(v)[:10] for v in values}))
        if not days:
            raise DataFreshnessError('本地交易日历为空，禁止自动买入')
        return days
    except (OSError, ValueError, TypeError, KeyError) as e:
        raise DataFreshnessError(f'无法读取本地交易日历，禁止自动买入: {e}') from e


def is_trading_day(now=None):
    """统一交易日判定（自动交易主流程入口用）。

    优先按交易日历精确判定（能识别法定节假日）；日历缺失/损坏/未覆盖当日时
    降级为 weekday 排除周末，并记告警——避免日历运维问题直接停掉实盘流程。
    买入侧另有 check_buy_signal_freshness → required_daily_data_date 的
    fail-closed 门禁兜底，降级不会放行过期行情。

    返回 (是否交易日, 判定来源)，来源 ∈ {'calendar', 'weekday-fallback'}。
    """
    now = now or datetime.now()
    today = now.strftime('%Y-%m-%d')
    try:
        days = _load_trade_calendar()
    except DataFreshnessError as e:
        logger.warning(f"交易日历不可用，降级为 weekday 判定: {e}")
        return now.weekday() < 5, 'weekday-fallback'

    if not days[0] <= today <= days[-1]:
        logger.warning(f"日期 {today} 超出交易日历覆盖范围，降级为 weekday 判定")
        return now.weekday() < 5, 'weekday-fallback'

    index = bisect_left(days, today)
    return index < len(days) and days[index] == today, 'calendar'


def required_daily_data_date(now=None):
    now = now or datetime.now()
    today = now.strftime('%Y-%m-%d')
    days = _load_trade_calendar()
    if not days[0] <= today <= days[-1]:
        raise DataFreshnessError(f'交易日历未覆盖 {today}，禁止自动买入')
    index = bisect_left(days, today)
    if index == len(days) or days[index] != today:
        raise DataFreshnessError(f'{today} 非交易日，禁止生成买入信号或买入')
    if now.strftime('%H:%M:%S') < '17:30:00':
        index -= 1
    if index < 0:
        raise DataFreshnessError(f'无法确定 {today} 的上一交易日，禁止自动买入')
    return days[index]


def check_market_data_freshness(db_path=None, now=None):
    required = required_daily_data_date(now)
    window_start = (datetime.strptime(required, '%Y-%m-%d')
                    - timedelta(days=COVERAGE_ACTIVE_WINDOW_DAYS)).strftime('%Y-%m-%d')
    path = Path(db_path or DATABASE_PATH).resolve()
    try:
        conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=5.0)
        try:
            latest = conn.execute('SELECT MAX(date) FROM daily_data').fetchone()[0]
            if latest != required:
                raise DataFreshnessError(f'行情日期不符: 需要 {required}，实际 {latest or "无数据"}')
            active = conn.execute(
                'SELECT COUNT(DISTINCT code) FROM daily_data WHERE date >= ? AND date <= ?',
                (window_start, required),
            ).fetchone()[0]
            covered = conn.execute(
                'SELECT COUNT(DISTINCT code) FROM daily_data WHERE date = ? AND close > 0',
                (required,),
            ).fetchone()[0]
            if not active or covered / active < AUTO_MIN_DATA_COVERAGE:
                raise DataFreshnessError(
                    f'行情更新不完整: {required} 已覆盖 {covered}/{active}，'
                    f'要求至少 {AUTO_MIN_DATA_COVERAGE:.0%}'
                )
            index_dates = dict(conn.execute(
                'SELECT code, MAX(date) FROM index_daily GROUP BY code',
            ).fetchall())
            missing = [f'{code}={index_dates.get(code, "无数据")}' for code in REQUIRED_INDEX_CODES
                       if index_dates.get(code) != required]
            if missing:
                raise DataFreshnessError(f'指数数据未到 {required}: {", ".join(missing)}')
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as e:
        raise DataFreshnessError(f'无法核验行情数据库，禁止自动买入: {e}') from e
    return required


def check_buy_signal_freshness(signals, db_path=None, now=None):
    if not isinstance(signals, list):
        raise DataFreshnessError('买入信号必须是列表，禁止自动买入')
    now = now or datetime.now()
    required = check_market_data_freshness(db_path, now)
    today = now.strftime('%Y-%m-%d')
    path = Path(db_path or DATABASE_PATH).resolve()
    try:
        conn = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=5.0)
        try:
            for signal in signals:
                if not isinstance(signal, dict):
                    raise DataFreshnessError('买入信号格式无效，禁止自动买入')
                code = signal.get('stock_code', '')
                if not isinstance(code, str) or not code[:6].isdigit() or len(code[:6]) != 6:
                    raise DataFreshnessError('买入信号缺少有效股票代码，禁止自动买入')
                if signal.get('signal_date') != today:
                    raise DataFreshnessError(f'{code} 信号非当日或缺少 signal_date')
                if signal.get('data_date') != required or signal.get('factor_date') != required:
                    raise DataFreshnessError(
                        f'{code} 信号数据过期或缺少日期: 需要 {required}，'
                        f'行情={signal.get("data_date")}，因子={signal.get("factor_date")}'
                    )
                latest = conn.execute(
                    'SELECT MAX(date) FROM daily_data WHERE code = ? AND close > 0',
                    (code[:6],),
                ).fetchone()[0]
                if latest != required:
                    raise DataFreshnessError(f'{code} 行情未到 {required}: 实际 {latest or "无数据"}')
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as e:
        raise DataFreshnessError(f'无法核验买入信号数据，禁止自动买入: {e}') from e
    return required


class OperationStatus(Enum):
    SUCCESS = "SUCCESS"          # 明确委托成功
    FAILED = "FAILED"            # 明确执行失败
    RETRY = "RETRY"              # 可重试的失败（如OCR错误、超时）
    SKIPPED = "SKIPPED"          # 无需执行（如已持仓、资金不足）
    UNKNOWN = "UNKNOWN"          # 状态不明（如连接成功但未见明确回执）


# 仅「委托确定未发出」的状态允许在尾盘窗口内重试。
# SUCCESS=已成交/已报，UNKNOWN=结果未确认，两者一律阻断重发。
_SELL_RETRYABLE_STATUSES = frozenset({
    OperationStatus.FAILED.value,
    OperationStatus.SKIPPED.value,
})


def _sell_retryable(status) -> bool:
    return status in _SELL_RETRYABLE_STATUSES


import re as _re


def _read_balance_number(balance: Dict, keys: List[str]) -> Optional[float]:
    """从券商资金表里按候选字段名读一个数（不同客户端/版本字段名不一致）。"""
    for k in keys:
        v = balance.get(k)
        if v is None:
            continue
        try:
            return float(str(v).replace(',', '').strip())
        except (ValueError, TypeError):
            continue
    return None


def _get_prev_close(code: str, db_path: str = None) -> Optional[float]:
    """取该股最近一个交易日的**未复权**收盘价，作为涨跌停基准。

    涨跌停价的法定基准是「前收盘价」，不是现价。用现价推算会在股票当日已有
    涨跌幅时算出越界的委托价：例如已跌 8% 时 ``现价×0.9 = 昨收×0.828``，
    低于跌停价，委托直接被交易所拒绝。
    """
    try:
        conn = sqlite3.connect(db_path or DATABASE_PATH, timeout=30.0)
        try:
            row = conn.execute(
                "SELECT close FROM daily_data WHERE code = ? AND close > 0 "
                "ORDER BY date DESC LIMIT 1", (code[:6],)
            ).fetchone()
        finally:
            conn.close()
        return float(row[0]) if row else None
    except Exception as e:
        logger.warning(f"  {code}: 读取昨收失败 ({e})，将退回按现价估算涨跌停。")
        return None


def _limit_prices(code: str, ref_price: float, is_st: bool = False,
                  prev_close: float = None, db_path: str = None):
    """返回 (涨停价, 跌停价)，走 `core.factors.price_limits` 的**实测**限额表。

    旧实现硬编码 ``0.05 if is_st else 0.10``，对创业板/科创板(20%)、北交所(30%)
    全错，且主板 ST 已于 2026-07-06 由 5% 改为 10%（实测表自动跟随，静态表不会）。
    挂错价的后果是双向的：买入价不到涨停排不进队，卖出价高于跌停在跌停日卖不掉。
    """
    from core.factors.price_limits import limit_prices as _lp

    base = prev_close if (prev_close and prev_close > 0) else ref_price
    if not base or base <= 0:
        return None, None
    today = datetime.now().strftime('%Y-%m-%d')
    up, down = _lp(code[:6], today, base, is_st=is_st, db_path=db_path)
    if up is None:
        return None, None
    # 委托价再各让一分，避免边界舍入被判越界；仍稳稳落在涨跌停区间内且排在队首/队尾。
    return round(up - 0.01, 2), round(down + 0.01, 2)


def _calc_limit_up_price(ref_price: float, is_st: bool = False, prev_close: float = None,
                         code: str = None) -> float:
    """计算买入委托价（贴近涨停，确保排队靠前）。"""
    if code:
        up, _ = _limit_prices(code, ref_price, is_st, prev_close)
        if up:
            return up
    base = prev_close if prev_close and prev_close > 0 else ref_price
    rate = 0.05 if is_st else 0.10
    return round(int(base * (1 + rate) * 100) / 100, 2)


def _calc_limit_down_price(ref_price: float, is_st: bool = False, prev_close: float = None,
                           code: str = None) -> float:
    """计算卖出委托价（贴近跌停，确保尾盘成交）。结果不得低于交易所实际跌停价。"""
    if code:
        _, down = _limit_prices(code, ref_price, is_st, prev_close)
        if down:
            return down
    base = prev_close if prev_close and prev_close > 0 else ref_price
    rate = 0.05 if is_st else 0.10
    return round((int(base * (1 - rate) * 100) + 1) / 100, 2)


def _parse_price_limit_from_error(error_msg: str):
    """
    从"超过涨跌限制"错误信息中解析允许的价格范围。
    示例: '超过涨跌限制。9.21-7.53。' -> (7.53, 9.21)
    返回 (min_price, max_price) 或 (None, None)
    """
    match = _re.search(r'(\d+\.?\d*)-(\d+\.?\d*)', error_msg)
    if match:
        try:
            a, b = float(match.group(1)), float(match.group(2))
            return (min(a, b), max(a, b))
        except ValueError:
            pass
    return None, None


def _get_trading_days_count(entry_date_str: str, today_str: str, db_path: str) -> int:
    """
    计算两个日期之间的交易日数量（含 entry_date，不含 today_str）。
    使用数据库 daily_data 表的日期近似（以有记录的日期为交易日）。
    若查询失败，退回自然日计算。
    """
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT COUNT(DISTINCT date) FROM daily_data
            WHERE date >= ? AND date < ?
            """,
            (entry_date_str, today_str)
        )
        row = cursor.fetchone()
        conn.close()
        return row[0] if row and row[0] is not None else 0
    except Exception as e:
        logger.warning(f"查询交易日数量失败，退回自然日计算: {e}")
        try:
            entry_dt = datetime.strptime(entry_date_str, "%Y-%m-%d")
            today_dt = datetime.strptime(today_str, "%Y-%m-%d")
            return (today_dt - entry_dt).days
        except Exception:
            return 0


class ExecutionController:
    """
    交易执行控制核心。
    
    买入逻辑（对齐回测）：
      - 在开盘时间窗内挂贴近涨停的限价买入，保证以开盘价成交（回测用 next_day_open）。
      - 单笔预算 = 总资产 / MAX_POSITIONS_AUTO，以可用现金封顶。

    卖出逻辑（对齐回测）：
      - 仅在尾盘时间窗内检查退出条件（止损/止盈/时间止损），共用 evaluate_exit。
      - 触发后挂贴近跌停的限价卖出，保证当日以收盘价附近成交。
      - **元数据缺失时不卖**：不知道成本价就无法判定任何一条退出规则，
        在「不知道」和「全部卖掉」之间正确的选择是持有（见 _rebuild_meta_from_position）。
    """

    def __init__(self, trader: AutoTrader, guard=None):
        self.trader = trader
        # 连接守护器（可选注入，duck typing 避免循环依赖）：买入读资金失败且
        # 判定客户端失联时，用它的软重连重试一次（2026-12-16 事故修复）。
        self.guard = guard
        self.signals_cache = []  # 存储待执行的买入信号

        # 本地状态追踪
        self.tracking_file = os.path.join(SYSTEM_DATA_DIR, "automation", "tracking.json")
        self.tracking_data = self._load_tracking()

        # 数据库路径（用于交易日计算）
        self._db_path = DATABASE_PATH

    def _load_tracking(self):
        """加载本地持仓追踪记录"""
        os.makedirs(os.path.dirname(self.tracking_file), exist_ok=True)
        default_data = {"current_day": "", "pending_buys": [], "processed_today": {}, "positions": {}}
        
        if os.path.exists(self.tracking_file):
            try:
                with open(self.tracking_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 补充缺失字段
                    for k, v in default_data.items():
                        if k not in data:
                            data[k] = v
                    return data
            except Exception as e:
                logger.error(f"加载 tracking 文件失败: {e}，备份损坏文件并重置。")
                # 备份损坏文件，避免静默丢失数据
                backup_path = self.tracking_file + ".bak"
                try:
                    import shutil
                    shutil.copy2(self.tracking_file, backup_path)
                    logger.warning(f"已备份损坏文件至: {backup_path}")
                except Exception as be:
                    logger.error(f"备份失败: {be}")
        return default_data

    def _save_tracking(self):
        """保存本地记录"""
        os.makedirs(os.path.dirname(self.tracking_file), exist_ok=True)
        try:
            tracking_json = json.dumps(self.tracking_data, ensure_ascii=False, indent=4,
                                       default=numpy_json_default)
            with open(self.tracking_file, 'w', encoding='utf-8') as f:
                f.write(tracking_json)
        except Exception as e:
            logger.error(f"保存 tracking 文件出错: {e}")

    def set_buy_signals(self, signals: List[Dict]):
        """设置今日待执行的买入信号"""
        today = datetime.now().strftime("%Y-%m-%d")
        if signals:
            try:
                check_buy_signal_freshness(signals, self._db_path, datetime.now())
            except DataFreshnessError as e:
                logger.error(f"拒绝加载买入信号: {e}")
                signals = []
        self.signals_cache = signals

        # 如果是新的一天，重置 processed_today 与卖出重试计数
        if self.tracking_data.get("current_day") != today:
            logger.info(f"新交易日检测: {today}，重置处理记录。")
            self.tracking_data["current_day"] = today
            self.tracking_data["processed_today"] = {}
            self.tracking_data["sell_retry_counts"] = {}

        self.tracking_data["pending_buys"] = [s['stock_code'] for s in signals]
        self._save_tracking()
        logger.info(f"已加载今日买入信号: {self.tracking_data['pending_buys']}")

    def _sell_retry_counts(self) -> Dict[str, int]:
        """读取/初始化当日卖出明确失败的重试计数（随 tracking 持久化）。"""
        counts = self.tracking_data.get('sell_retry_counts')
        if not isinstance(counts, dict):
            counts = {}
            self.tracking_data['sell_retry_counts'] = counts
        return counts

    def restore_signals_from_tracking(self, full_signals: List[Dict]) -> List[Dict]:
        """
        程序重启后，用 pending_buys 过滤 full_signals，恢复未完成的买入任务到 signals_cache。
        full_signals: 外部传入的完整信号列表（含价格等信息）。
        返回恢复的信号列表（同时更新 signals_cache）。
        """
        self.signals_cache = []
        today = datetime.now().strftime("%Y-%m-%d")
        if self.tracking_data.get("current_day") != today:
            logger.info("pending_buys 属于昨日，不恢复。")
            return []

        pending = set(self.tracking_data.get("pending_buys", []))
        if not pending:
            return []

        restored = [s for s in full_signals if s.get('stock_code', '')[:6] in pending]
        if restored:
            try:
                check_buy_signal_freshness(restored, self._db_path, datetime.now())
            except DataFreshnessError as e:
                logger.error(f"拒绝恢复过期买入信号: {e}")
                return []
            self.signals_cache = restored
            logger.info(f"从 pending_buys 恢复 {len(restored)} 个买入信号: {[s['stock_code'] for s in restored]}")
        return restored

    def sync_positions(self, cleanup=False):
        """同步本地追踪与实盘持仓。
        cleanup=True: 仅在确认账户绝对空仓（市值=0且列表空）时清理本地 positions。
        cleanup=False: 仅返回实盘持仓列表，不修改本地元数据（默认安全模式）。
        返回：None=获取失败，[]=确认空仓，[...]=持仓列表
        """
        logger.info(f"同步持仓 (cleanup={cleanup})...")
        real_positions = self.trader.get_positions()
        if real_positions is None:
            if not self.trader.is_connected:
                logger.error("持仓同步失败：桌面不可交互，等待下一调度周期自动恢复。")
            else:
                logger.warning("持仓同步失败：GUI 数据获取异常。")
            return None

        # 实盘识别为空时的交叉验证，防止 GUI 被干扰（如验证码、未加载完）导致误判空仓
        if len(real_positions) == 0:
            balance = self.trader.get_balance()
            if not balance:
                logger.warning("实盘持仓为空，但资金表读取失败，跳过同步以保护本地数据。")
                return None
            
            # 扩展市值字段检查，确保覆盖模拟盘和实盘不同版本
            market_val_keys = ['参考市值', '股票市值', '证券市值', '持仓市值', '市值', '总市值']
            market_value = 0.0
            for k in market_val_keys:
                v = balance.get(k)
                if v is not None:
                    try:
                        market_value = float(v)
                        break
                    except ValueError:
                        continue

            if market_value > 5.0: # 留 5 元容错
                logger.warning(f"实盘持仓列表为空，但资金表显示市值={market_value}，疑似 GUI 干扰，跳过同步。")
                return None

        real_codes = []
        for p in real_positions:
            code = p.get('证券代码', p.get('stock_code', ''))
            base_code = code[:6] if len(code) >= 6 else code
            if not base_code:
                logger.debug(f"  同步: 跳过无效持仓记录（证券代码为空）: {p}")
                continue
            real_codes.append(base_code)

        # 逻辑修改：不再根据实盘列表“差集”删除本地记录。
        # 理由：GUI 自动化经常出现漏扫、滚动不到位等情况，按差集删除会导致元数据永久丢失。
        # 元数据的删除应严格由 execute_sells 在确认成交后执行。
        if cleanup:
            if len(real_codes) == 0:
                # 只有当实盘和资金表均确认为 0 时，才允许清理
                if self.tracking_data["positions"]:
                    logger.info("实盘与资金表均确认绝对空仓，安全清除本地持仓记录。")
                    self.tracking_data["positions"].clear()
                    self._save_tracking()
            else:
                # 实盘非空。如果本地有但实盘没读到，仅警告，不删除。
                for code in list(self.tracking_data["positions"].keys()):
                    if code not in real_codes:
                        logger.warning(f"  [数据同步不一致] 本地追踪 {code} 但实盘未见，可能因 GUI 未滚动或已手动卖出，保留记录。")

        logger.info(f"持仓同步运行完毕，实盘持仓 {len(real_positions)} 只: {real_codes}")
        return real_positions

    def _verify_entrust_by_ui(self, code: str, side: str, amount: Optional[int] = None) -> Optional[Dict]:
        """交易窗口结束后通过客户端 UI 只读核验当日委托/成交，绝不重发委托。"""
        verifier = getattr(self.trader, 'verify_entrust', None)
        if not verifier:
            return None
        try:
            return verifier(code, side=side, amount=amount)
        except Exception as e:
            logger.error(f"  {code} UI 委托核验异常: {e}")
            return None

    def reconcile_unknown_orders(self) -> int:
        """窗口结束后核验当日 UNKNOWN 委托并回写 tracking（只读核验，不重发）。

        下单当刻只落 UNKNOWN；本方法在买/卖窗口结束后扫描 ``processed_today``
        里的 UNKNOWN，用 ``verify_entrust`` 查当日成交（硬证据）和当日委托。
        查到匹配记录才改判 SUCCESS：买入保留/补建持仓元数据（成本价由
        ``update_entry_prices_from_positions`` 同步），卖出确认后清理本地持仓。
        查不到仍保持 UNKNOWN，当日不会自动重发。返回本次确认条数。
        """
        processed = self.tracking_data.get('processed_today', {})
        unknown_keys = [key for key, status in processed.items()
                        if status == OperationStatus.UNKNOWN.value]
        if not unknown_keys:
            logger.info("UNKNOWN 委托核验: 今日无待确认记录。")
            return 0

        confirmed = 0
        for key in unknown_keys:
            is_sell = key.startswith('sell_')
            code = key[5:] if is_sell else key
            side = 'sell' if is_sell else 'buy'
            verified = self._verify_entrust_by_ui(code, side)
            if not verified or not verified.get('verified'):
                logger.warning(
                    f"  [UNKNOWN 未确认] {code} {side}: {verified or '无返回'}，保持 UNKNOWN，禁止重发。"
                )
                continue
            processed[key] = OperationStatus.SUCCESS.value
            if is_sell:
                self.tracking_data['positions'].pop(code, None)
            confirmed += 1
            logger.warning(
                f"  [UNKNOWN 已确认] {code} {side} 委托号 {verified.get('entrust_no', '-')} "
                f"来源 {verified.get('source', '-')}，状态更新为 SUCCESS。"
            )

        if confirmed:
            self._save_tracking()
            logger.info(f"UNKNOWN 委托核验完成: 确认 {confirmed}/{len(unknown_keys)} 条。")
        return confirmed

    def _execute_with_retry(self, action_func, max_retries=3, retry_delay=2,
                            price_adjust_callback=None) -> Dict:
        """执行下单并解释回执。

        实盘铁律：**只有明确拿到委托回执才算成功；任何「结果未确认」都绝不重发**。

        GUI 自动化里「读弹窗失败 / 抛异常 / 没有回执」与「委托失败」是两回事：
        委托可能已经进了交易所，可用股份/资金已被冻结。旧实现把这类情况当成
        可重试失败，造成 2026-11-12 688557 同一笔卖单被提交 6 次，后续每次都被
        券商以「输入数量超出最大可卖数量(0股)」拒绝。

        允许重试的只有两类**明确发生在提交之前**的拒绝/故障：
          1. 涨跌停价格越界（券商明确拒绝，回执里带允许价格区间）；
          2. 验证码识别失败（连数据都没读到，委托不可能发出）。
        桌面不可交互（no active desktop / moving mouse cursor）只来自 pywinauto
        的 click_input，发生在提交点击之前，返回 FAILED（可由尾盘 job 有限次重试）；
        其余一律返回 UNKNOWN，由调用方写 tracking 并交人工核对今日委托。

        price_adjust_callback: (min_price, max_price) -> bool，遇到涨跌限制时调用。

        未取得明确回执时统一落 UNKNOWN；当日委托/成交核验改由交易窗口结束后的
        ``reconcile_unknown_orders`` 只读执行，避免下单当刻 GUI 查询拖慢/误判。
        """
        last_res = {"status": "error", "msg": "execution_not_started"}

        for i in range(max_retries):
            try:
                res = action_func()
            except Exception as e:
                err_msg = str(e)
                if "no active desktop" in err_msg.lower() or "moving mouse cursor" in err_msg.lower():
                    logger.error(f"桌面不可交互，停止重试: {e}")
                    return {"op_status": OperationStatus.FAILED,
                            "raw": {"status": "error", "msg": err_msg}}
                logger.error(
                    f"下单过程抛异常，委托结果未确认，**禁止自动重发**: {e}"
                    "；窗口结束后统一核验当日委托/成交。"
                )
                return {"op_status": OperationStatus.UNKNOWN,
                        "raw": {"status": "unknown", "message": err_msg},
                        "needs_manual_check": True}

            if not isinstance(res, dict):
                res = {"message": str(res)}

            has_entrust = bool(res.get('entrust_no'))
            # 伪成功回执：easytrader 父类 _handle_pop_dialogs 在循环正常结束时
            # 无条件返回 {"message": "success"}，它没有委托号，绝不能算成交。
            fake_success = (not has_entrust
                            and str(res.get('message', '')).strip().lower() == 'success')
            if has_entrust or (res.get('status') == 'success' and not fake_success):
                return {"op_status": OperationStatus.SUCCESS, "raw": res}

            msg = str(res.get('message', res.get('msg', '')))
            msg_lower = msg.lower()
            last_res = res

            if "no active desktop" in msg_lower or "moving mouse cursor" in msg_lower:
                logger.error("桌面不可交互，停止重试。")
                return {"op_status": OperationStatus.FAILED, "raw": res}

            # 明确的价格拒绝：委托没有发出，可以改价后重试
            if "超过涨跌限制" in msg or "涨跌限制" in msg:
                min_p, max_p = _parse_price_limit_from_error(msg)
                logger.warning(f"委托价超出涨跌限制，允许范围: {min_p}-{max_p}")
                if price_adjust_callback and min_p is not None:
                    if price_adjust_callback(min_p, max_p):
                        time.sleep(retry_delay)
                        continue
                return {"op_status": OperationStatus.FAILED, "raw": res,
                        "price_limit": (min_p, max_p)}

            # 券商明确拒绝 / 无需执行：委托没发出，也不需要重试
            skip_keywords = [
                "资金不足", "余额不足", "insufficent", "invalid", "交易时间",
                "可用余额", "最大可卖数量", "可卖数量", "输入数量超出",
                "zero_balance", "no_position", "持仓为 0",
            ]
            if any(k in msg_lower for k in skip_keywords) or res.get("status") == "skipped":
                return {"op_status": OperationStatus.SKIPPED, "raw": res}

            # 验证码类：发生在读数据/提交前，委托不可能发出，才允许重试
            pre_submit_keywords = ["验证码", "captcha", "识别", "failed to refresh"]
            if any(k in msg_lower for k in pre_submit_keywords):
                logger.warning(f"提交前故障 ({msg})，第 {i+2}/{max_retries} 次重试...")
                time.sleep(retry_delay * (i + 1))
                continue

            # 其它一切（伪 success / unknown / 超时 / 未响应 / 弹窗异常）：结果未确认
            logger.error(
                "未取得明确委托回执，委托结果未确认，**禁止自动重发**"
                "；窗口结束后统一核验当日委托/成交。"
                f"原始响应: {res}"
            )
            return {"op_status": OperationStatus.UNKNOWN, "raw": res,
                    "needs_manual_check": True}

        logger.error(f"提交前故障重试耗尽，未取得委托回执，标记 UNKNOWN: {last_res}")
        return {"op_status": OperationStatus.UNKNOWN, "raw": last_res,
                "needs_manual_check": True}

    def execute_buys(self):
        """执行买入任务（开盘时间窗内运行）"""
        if not self.signals_cache:
            logger.info("无待买入信号，跳过。")
            return

        try:
            check_buy_signal_freshness(self.signals_cache, self._db_path, datetime.now())
        except DataFreshnessError as e:
            logger.error(f"数据时效检查未通过，禁止买入（卖出不受影响）: {e}")
            return

        # 所有信号今日已有终态（含 UNKNOWN），静默跳过。
        # UNKNOWN = 委托结果未确认，必须像 FAILED 一样阻断重发，否则下一轮调度会重复买入。
        all_done = all(
            self.tracking_data["processed_today"].get(s['stock_code'][:6]) is not None
            for s in self.signals_cache
        )
        if all_done:
            logger.info("所有信号今日已处理完毕，跳过买入。")
            return

        logger.info("步骤1: 获取账户资金...")
        balance = self.trader.get_balance()
        if not balance and self.guard is not None and not self.trader.is_connected:
            # 断连（句柄失效/进程退出）：买入 job 正持锁，此处软重连重建 pywinauto
            # 连接到现有窗口，不提交委托、不杀进程，安全；只重试一次。
            logger.warning("  → 客户端失联，买入窗口内即时软重连后重试读资金（一次）...")
            try:
                if self.guard.soft_reconnect_now():
                    balance = self.trader.get_balance()
            except Exception as e:
                logger.error(f"  → 软重连异常: {e}")
        if not balance and not self.trader.is_connected:
            logger.warning("  → 桌面不可用，等待恢复后继续买入...")
            if not self.trader.wait_for_desktop(timeout_seconds=300):
                logger.error("  → 桌面恢复超时，取消本次买入。")
                return
            logger.info("  → 桌面已恢复，重新获取资金...")
            balance = self.trader.get_balance()
        if not balance:
            logger.warning("  → 资金数据获取失败（GUI 异常或验证码），取消买入。")
            return
        logger.info("  → 资金获取成功")

        available_cash = float(balance.get('可用', balance.get('可用余额', balance.get('可用金额', 0))))
        logger.info(f"  当前可用资金: {available_cash:.2f}")

        if available_cash < 200:
            logger.warning(f"  → 可用资金 ({available_cash:.2f}) 不足 200 元，取消买入。")
            return

        logger.info("步骤2: 同步持仓...")
        positions = self.sync_positions(cleanup=False)
        if positions is None:
            logger.error("  → 获取持仓失败，为安全起见，取消本次买入。")
            return
        logger.info("  → 持仓同步完成")
        
        holding_codes = [p.get('证券代码', p.get('stock_code', ''))[:6] for p in positions]

        # 2. 计算单笔预算 —— 口径必须与回测一致：**总资产 / 最大持仓数**（等权）。
        #
        # 旧实现是 `可用现金 × SINGLE_BUY_RATIO`。回测里
        # `capital_per_position = portfolio.total_value / max_positions`（见
        # core/backtest/engine.py::_check_entry_signals），分母是**总资产**。
        # 有持仓时可用现金 ≪ 总资产，按现金比例分配会让每笔仓位系统性偏小，
        # 且偏小的程度随持仓数变化 —— 回测的收益/回撤对它完全没有约束力。
        total_assets = _read_balance_number(
            balance, ['总资产', '资产总值', '总市值加可用', '资产'],
        )
        if total_assets is None or total_assets <= 0:
            # 读不到总资产时用「可用现金 + 持仓市值」兜底，仍优于纯现金口径
            market_value = _read_balance_number(
                balance, ['参考市值', '股票市值', '证券市值', '持仓市值', '市值', '总市值'],
            ) or 0.0
            total_assets = available_cash + market_value
            logger.info(f"  总资产字段不可读，按 可用({available_cash:.2f}) + 市值({market_value:.2f}) 估算")

        budget_per_stock = total_assets / max(1, MAX_POSITIONS_AUTO)
        budget_per_stock = max(0.0, budget_per_stock - CASH_BUFFER)
        # 单笔不得超过当前可用现金（否则必然报资金不足）
        budget_per_stock = min(budget_per_stock, max(0.0, available_cash - CASH_BUFFER))
        logger.info(f"  总资产 {total_assets:.2f} / {MAX_POSITIONS_AUTO} 仓 "
                    f"→ 单笔预算 {budget_per_stock:.2f}")

        # 跟踪当前可用资金（本地跟踪，减少对不稳定性 GUI 的依赖）
        running_avail = available_cash

        logger.info(f"步骤3: 预过滤信号 (共 {len(self.signals_cache)} 个)...")
        targets = []
        for s in self.signals_cache:
            code = s['stock_code']
            base_code = code[:6]
            if base_code in holding_codes:
                logger.info(f"  {code} 已在持仓，同步元数据后跳过下单。")
                # 即使已持仓，也确保本地有元数据（防止手动买入或之前记录丢失）
                if base_code not in self.tracking_data["positions"]:
                    self.tracking_data["positions"][base_code] = {
                        "entry_date": datetime.now().strftime("%Y-%m-%d"),
                        "entry_price": s.get('current_price', 0),
                        "stop_loss": s.get('stop_loss'),
                        "take_profit": s.get('take_profit'),
                        "confidence": s.get('confidence'),
                        "is_st": s.get('is_st', False),
                    }
                    self._save_tracking()
                continue
            
            p_status = self.tracking_data["processed_today"].get(base_code)
            if p_status == OperationStatus.SUCCESS.value:
                logger.info(f"  {code} 今日已买入，跳过。")
                continue
            elif p_status == OperationStatus.SKIPPED.value:
                if running_avail > (budget_per_stock * 0.8):
                    logger.info(f"  {code} 之前跳过但当前资金充足，重新尝试。")
                else:
                    logger.info(f"  {code} 今日已跳过（资金不足），跳过。")
                    continue
            
            targets.append(s)

        if not targets:
            logger.info(f"  → 所有 {len(self.signals_cache)} 个信号均已处理完毕，无待买入。")
            return

        logger.info(f"步骤4: 开始执行买入 (共 {len(targets)} 个目标)...")
        for signal in targets:
            code = signal['stock_code']
            base_code = code[:6]
            ref_price = signal.get('current_price', 0)
            
            if ref_price <= 0:
                logger.warning(f"  {code}: 参考价格无效 ({ref_price})，跳过。")
                continue

            is_st = signal.get('is_st', False)
            # 涨停价基准必须是**昨收**（法定口径），不是当前价。
            prev_close = _get_prev_close(code, self._db_path)
            limit_up_price = _calc_limit_up_price(ref_price, is_st=is_st,
                                                  prev_close=prev_close, code=code)
            volume = int((budget_per_stock / limit_up_price) / 100) * 100

            if volume < 100:
                logger.warning(f"  {code}: 预算不足一手 ({limit_up_price:.2f} x 100 > {budget_per_stock:.2f})，跳过。")
                continue

            logger.info(f"  买入委托: {code} x{volume} @ {limit_up_price:.2f}")
            
            buy_price_box = [limit_up_price]

            def do_buy():
                nonlocal running_avail
                required = volume * buy_price_box[0]
                
                bal = self.trader.get_balance()
                if bal:
                    current_avail_gui = float(bal.get('可用', bal.get('可用余额', bal.get('可用金额', 0))))
                    if current_avail_gui == 0 and running_avail > 200:
                        logger.warning(f"  {code}: GUI 资金读数为 0，使用本地缓存 {running_avail:.2f}。")
                    else:
                        running_avail = current_avail_gui
                
                if running_avail < required:
                    logger.warning(f"  {code}: 资金不足 (可用={running_avail:.2f}, 需要={required:.2f})")
                    return {"status": "skipped", "msg": "资金不足以执行下一笔下单"}

                try:
                    check_buy_signal_freshness([signal], self._db_path, datetime.now())
                except DataFreshnessError as e:
                    logger.error(f"下单前数据时效检查未通过，禁止买入 {code}: {e}")
                    return {"status": "skipped", "msg": f"数据时效检查未通过: {e}"}
                return self.trader.buy(code, amount=volume, price=buy_price_box[0])

            def on_buy_price_limit_error(min_price, max_price) -> bool:
                if max_price is None:
                    return False
                adjusted = round(max_price - 0.01, 2)
                if buy_price_box[0] != adjusted:
                    logger.warning(f"  {code} 买入价 {buy_price_box[0]} 超出限制 [{min_price}, {max_price}]，调整为 {adjusted}")
                    buy_price_box[0] = adjusted
                    return True
                return False

            res_report = self._execute_with_retry(
                do_buy,
                price_adjust_callback=on_buy_price_limit_error,
            )

            if res_report["op_status"] == OperationStatus.SUCCESS:
                self.tracking_data["processed_today"][base_code] = OperationStatus.SUCCESS.value
                actual_entry = buy_price_box[0]
                raw_sl = signal.get('stop_loss')
                raw_tp = signal.get('take_profit')
                adjusted_sl = (actual_entry - (ref_price - float(raw_sl))) if ref_price > 0 and raw_sl is not None else raw_sl
                adjusted_tp = (actual_entry + (float(raw_tp) - ref_price)) if ref_price > 0 and raw_tp is not None else raw_tp
                self.tracking_data["positions"][base_code] = {
                    "entry_date": datetime.now().strftime("%Y-%m-%d"),
                    "entry_price": actual_entry,
                    "stop_loss": adjusted_sl,
                    "take_profit": adjusted_tp,
                    "confidence": signal.get('confidence'),
                    "is_st": is_st,
                }
                running_avail -= (volume * buy_price_box[0])
                logger.info(f"  [OK] {code} 买入成功，委托号: {res_report['raw'].get('entrust_no', '-')}，剩余资金估算: {running_avail:.2f}")
            elif res_report["op_status"] == OperationStatus.SKIPPED:
                reason = res_report["raw"].get('message', res_report["raw"].get('msg', ''))
                logger.warning(f"  [跳过] {code}: {reason}")
                self.tracking_data["processed_today"][base_code] = OperationStatus.SKIPPED.value
            else:
                reason = res_report["raw"].get('message', res_report["raw"].get('msg', ''))
                if res_report["op_status"] == OperationStatus.UNKNOWN:
                    logger.error(
                        f"  [待人工核对] {code} 买入委托结果未确认 ({reason})，"
                        f"本日不再自动重发，请核对今日委托/成交。"
                    )
                else:
                    logger.error(f"  [失败] {code}: {reason}")
                # 写入真实终态：UNKNOWN 也必须落盘，否则下一轮调度会重复买入。
                self.tracking_data["processed_today"][base_code] = res_report["op_status"].value

            self._save_tracking()
            time.sleep(1)

    def execute_sells(self):
        """执行卖出任务（尾盘时间窗内运行）"""
        from config.strategy_config import (
            ENABLE_STOP_LOSS_EXIT, ENABLE_TAKE_PROFIT_EXIT, ENABLE_TIME_STOP_EXIT
        )

        # 核心修复：卖出时仅以此刻读到的实盘为准，不执行破坏性的 cleanup。
        positions = self.sync_positions(cleanup=False)
        if positions is None:
            if not self.trader.is_connected:
                logger.warning("桌面不可用，等待恢复后继续卖出...")
                if not self.trader.wait_for_desktop(timeout_seconds=300):
                    logger.error("桌面恢复超时，取消本次卖出。")
                    return
                positions = self.sync_positions()
            if positions is None:
                logger.error("持仓获取失败，为防止意外清仓，不执行卖出。")
                return

        if not positions:
            logger.info("当前无持仓。")
            return

        today_str = datetime.now().strftime("%Y-%m-%d")

        for p in positions:
            code = p.get('证券代码', p.get('stock_code', ''))
            if not code:
                logger.warning(f"持仓记录缺少证券代码，跳过: {p}")
                continue
            base_code = code[:6]

            # T+1 和 今日已操作保护
            if self.tracking_data["processed_today"].get(base_code) == OperationStatus.SUCCESS.value:
                logger.info(f"  {code} 今日买入 (T+1 保护)，跳过。")
                continue
            
            # 幂等分层：
            #   SUCCESS / UNKNOWN —— 委托已发出或结果未确认，本日绝不重发
            #     （2026-11-12 688557 因 UNKNOWN 被重发 6 次）。
            #   FAILED / SKIPPED —— 明确发生在提交前的拒绝或桌面断连，委托未发出；
            #     允许在尾盘窗口内有限次重试，避免一次瞬时 GUI 抖动整日错过卖出。
            #     每轮都重新 sync_positions，若先前委托其实已冻结股份，可用余额为 0，
            #     attempt_sell 会直接跳过，不会产生第二笔委托。
            sell_status = self.tracking_data["processed_today"].get(f"sell_{base_code}")
            if sell_status is not None and not _sell_retryable(sell_status):
                logger.info(f"  {code} 今日已有卖出终态记录 (状态: {sell_status})，跳过防止重复下单。")
                continue
            retry_counts = self._sell_retry_counts()
            if sell_status is not None:
                attempts = retry_counts.get(base_code, 0)
                if attempts >= SELL_RETRY_MAX_ATTEMPTS:
                    logger.warning(
                        f"  {code} 今日卖出明确失败 ({sell_status})，"
                        f"已达 {SELL_RETRY_MAX_ATTEMPTS} 次重试上限，停止尝试。"
                    )
                    continue
                logger.warning(
                    f"  {code} 上次卖出明确失败 ({sell_status})，"
                    f"尾盘窗口内第 {attempts + 1}/{SELL_RETRY_MAX_ATTEMPTS} 次尝试..."
                )

            # 获取元数据
            meta = self.tracking_data["positions"].get(base_code, {})
            is_st = bool(meta.get('is_st', False))
            current_price = float(p.get('当前价', p.get('市价', p.get('现价', 0))) or 0)
            avail_amount = int(p.get('可用余额', p.get('可卖数量', p.get('可用数量', 0))) or 0)

            if not meta:
                # 元数据缺失时**不卖**。
                #
                # 旧行为是「兜底卖出」——这把一次 GUI 读数异常直接变成一次清仓。
                # 缺元数据意味着我们不知道成本价，也就无法判断止损/止盈/时间止损中
                # 任何一条是否成立；在「不知道」和「全部卖掉」之间，正确的选择是持有。
                # 先尝试从今日信号 / 实盘成本价重建，重建不了就告警等人工介入。
                rebuilt = self._rebuild_meta_from_position(base_code, p)
                if rebuilt:
                    logger.warning(f"  {code} 元数据缺失，已从实盘成本价重建: {rebuilt}")
                    meta = rebuilt
                else:
                    logger.error(
                        f"  {code} 无跟踪元数据且无法重建（实盘成本价不可读），"
                        f"本轮**保持持有**，请人工检查 tracking.json。"
                    )
                    continue

            entry_price = float(meta.get('entry_price') or 0)
            entry_date_str = meta.get('entry_date', '')

            if current_price <= 0 or entry_price <= 0:
                logger.warning(f"  {code}: 价格无效 (current={current_price}, entry={entry_price})")
                continue

            # 条件检查
            holding_days = _get_trading_days_count(entry_date_str, today_str, self._db_path)
            unrealized_pnl_pct = (current_price - entry_price) / entry_price
            sl = meta.get('stop_loss')
            tp = meta.get('take_profit')
            decision = evaluate_exit(
                current_price=current_price,
                entry_price=entry_price,
                holding_days=holding_days,
                stop_loss=float(sl) if sl is not None else None,
                take_profit=float(tp) if tp is not None else None,
                enable_stop_loss=ENABLE_STOP_LOSS_EXIT,
                enable_take_profit=ENABLE_TAKE_PROFIT_EXIT,
                enable_time_stop=ENABLE_TIME_STOP_EXIT,
                time_stop_days=TIME_STOP_DAYS,
                time_stop_max_return_pct=TIME_STOP_MIN_LOSS_PCT,
            )

            if decision.should_exit:
                reason = decision.reason
                logger.info(f"  {code} 触发卖出: {reason} | 持有 {holding_days}D | 浮盈 {unrealized_pnl_pct*100:.2f}%")
                success, op_status = self._do_sell_robust(code, ref_price=current_price, is_st=is_st, avail_amount=avail_amount)

                # 任何结果都立即落盘：SUCCESS / UNKNOWN 成不可逆终态，
                # 仅明确提交前失败（FAILED / SKIPPED）计入有限次重试。
                self.tracking_data["processed_today"][f"sell_{base_code}"] = op_status.value
                retry_counts = self._sell_retry_counts()
                if op_status == OperationStatus.SUCCESS:
                    retry_counts.pop(base_code, None)
                    if success and base_code in self.tracking_data["positions"]:
                        del self.tracking_data["positions"][base_code]
                elif op_status == OperationStatus.UNKNOWN:
                    retry_counts.pop(base_code, None)
                    logger.error(
                        f"  [待人工核对] {code} 卖出委托结果未确认，本日**不再自动重发**；"
                        f"请查询券商今日委托/成交后再决定撤单或补卖，本地持仓元数据保留。"
                    )
                else:
                    retry_counts[base_code] = retry_counts.get(base_code, 0) + 1
                    logger.warning(
                        f"  [可重试] {code} 卖出明确失败 ({op_status.value})，"
                        f"已用 {retry_counts[base_code]}/{SELL_RETRY_MAX_ATTEMPTS} 次，"
                        f"尾盘窗口内后续周期将重新尝试。"
                    )
                self._save_tracking()
            else:
                logger.info(f"  {code} 持有 {holding_days}D | 浮盈 {unrealized_pnl_pct*100:.2f}% | 继续持有。")

    def _rebuild_meta_from_position(self, base_code: str, pos_row: Dict) -> Optional[Dict]:
        """元数据丢失时，从实盘持仓行 + 今日信号重建最小可用的跟踪记录。

        成本价从实盘读（券商记的账才是真的）；entry_date 无从得知，保守取**今日**
        —— 这只会让时间止损**推迟**触发，不会提前清仓，是安全方向的错。
        止损/止盈若能从今日信号恢复就按成交价平移，否则留空（对应"该条退出规则
        本轮不参与判定"，而不是"立即卖出"）。
        """
        cost_keys = ['成本价', '成本', '买入成本', '持仓成本', '买入均价']
        actual_entry = 0.0
        for k in cost_keys:
            if k in pos_row:
                try:
                    actual_entry = float(pos_row.get(k))
                    break
                except (ValueError, TypeError):
                    continue
        if actual_entry <= 0:
            return None

        signal = next((s for s in self.signals_cache
                       if s.get('stock_code', '')[:6] == base_code), None)
        sl = tp = None
        if signal:
            ref_price = signal.get('current_price', 0)
            raw_sl, raw_tp = signal.get('stop_loss'), signal.get('take_profit')
            if ref_price and ref_price > 0:
                if raw_sl is not None:
                    sl = actual_entry - (ref_price - float(raw_sl))
                if raw_tp is not None:
                    tp = actual_entry + (float(raw_tp) - ref_price)

        meta = {
            "entry_date": datetime.now().strftime("%Y-%m-%d"),
            "entry_price": actual_entry,
            "stop_loss": sl,
            "take_profit": tp,
            "confidence": (signal or {}).get('confidence'),
            "is_st": (signal or {}).get('is_st', False),
            "rebuilt": True,   # 标记：entry_date 是推断值，不是真实买入日
        }
        self.tracking_data["positions"][base_code] = meta
        self._save_tracking()
        return meta

    def _do_sell_robust(self, code: str, ref_price: Optional[float], is_st: bool, avail_amount: int = 0):
        """健壮卖出执行。返回 (success: bool, OperationStatus)
        avail_amount 由调用方传入可避免重复 get_positions()，为 0 时内部懒加载兜底。
        """
        base_code = code[:6]
        prev_close = _get_prev_close(code, self._db_path)
        sell_price_box = [
            _calc_limit_down_price(ref_price, is_st=is_st, prev_close=prev_close, code=code)
            if ((ref_price and ref_price > 0) or (prev_close and prev_close > 0)) else None
        ]

        def attempt_sell():
            nonlocal avail_amount
            amount = avail_amount
            if amount <= 0:
                pos_list = self.trader.get_positions()
                if pos_list:
                    for pos in pos_list:
                        p_code = pos.get('证券代码', pos.get('stock_code', ''))
                        if p_code and (base_code in p_code or p_code in base_code):
                            amount = int(pos.get('可用余额', pos.get('可卖数量', 0)) or 0)
                            avail_amount = amount
                            break
            
            if amount <= 0:
                return {"status": "skipped", "msg": "可用余额为0（可能已下单）"}
            
            if sell_price_box[0] is None:
                return self.trader.sell_all(code)
            
            logger.info(f"  卖出委托: {code} x{amount} @ {sell_price_box[0]:.3f}")
            return self.trader.sell(code, amount=amount, price=sell_price_box[0])

        def on_price_limit_error(min_price, max_price) -> bool:
            if min_price is None:
                return False
            adjusted = round(min_price + 0.01, 2)
            if sell_price_box[0] is None or adjusted != sell_price_box[0]:
                logger.warning(f"  {code} 卖出价 {sell_price_box[0]} 超出限制 [{min_price}, {max_price}]，调整为 {adjusted}")
                sell_price_box[0] = adjusted
                return True
            return False

        res_report = self._execute_with_retry(
            attempt_sell,
            price_adjust_callback=on_price_limit_error,
        )
        
        if res_report["op_status"] == OperationStatus.SUCCESS:
            logger.info(f"  [OK] {code} 卖出成功，委托号: {res_report['raw'].get('entrust_no', '-')}")
            return True, res_report["op_status"]
        elif res_report["op_status"] == OperationStatus.SKIPPED:
            logger.warning(f"  [跳过] {code} 卖出: {res_report['raw'].get('msg', res_report['raw'].get('message', ''))}")
            return False, res_report["op_status"]
        elif res_report["op_status"] == OperationStatus.UNKNOWN:
            logger.error(
                f"  [待人工核对] {code} 卖出委托结果未确认，禁止自动重发: "
                f"{res_report['raw'].get('message', res_report['raw'].get('msg', ''))}"
            )
            return False, res_report["op_status"]
        else:
            logger.error(f"  [失败] {code} 卖出: {res_report['raw'].get('message', res_report['raw'].get('msg', ''))}")
            return False, res_report["op_status"]


    def update_entry_prices_from_positions(self):
        """买入窗口结束后，从实盘持仓的「成本价」字段修正 entry_price 并同步持仓列表。
        1. 移除本地 tracking 中已不存在于实盘的记录。
        2. 将实盘中存在但本地 tracking 缺失的记录添加进来（尽量从今日信号中恢复元数据）。
        3. 修正已存在记录的成本价。
        """
        positions = self.sync_positions(cleanup=False)
        if positions is None:
            logger.warning("update_entry_prices: 持仓获取失败，跳过同步。")
            return

        real_codes = []
        real_positions_dict = {}
        for p in positions:
            code = p.get('证券代码', p.get('stock_code', ''))
            if not code: continue
            base_code = code[:6]
            real_codes.append(base_code)
            real_positions_dict[base_code] = p

        today_str = datetime.now().strftime("%Y-%m-%d")
        modified = False

        # 1. 实盘未读到的本地记录：**只告警，不删除**。
        #
        # 这里曾按「实盘列表的差集」直接 del，与 sync_positions 的保护性设计正好相反
        # （那里明确写着「GUI 经常漏扫、滚动不到位，按差集删除会导致元数据永久丢失」）。
        # 后果是一条完整的清仓链：漏扫一次 → 09:31 元数据被删 → 14:50 execute_sells
        # 发现 `not meta` → 兜底卖出。三个模块各自看着都合理，串起来是无条件清仓。
        # 元数据的删除只允许发生在 execute_sells 确认成交之后。
        for code in list(self.tracking_data["positions"].keys()):
            if code not in real_codes:
                logger.warning(
                    f"  [数据同步不一致] 本地追踪 {code} 但本次实盘未读到（GUI 漏扫或已手动卖出），"
                    f"保留元数据。确认已清仓请手工编辑 tracking.json。"
                )

        # 2. 添加与修正
        for base_code, p in real_positions_dict.items():
            # 兼容多种成本价字段名称
            cost_keys = ['成本价', '成本', '买入成本', '持仓成本', '买入均价']
            raw_cost = None
            for k in cost_keys:
                if k in p:
                    raw_cost = p.get(k)
                    break
            
            actual_entry = 0.0
            if raw_cost is not None:
                try:
                    actual_entry = float(raw_cost)
                except (ValueError, TypeError):
                    pass

            if base_code not in self.tracking_data["positions"]:
                # 添加：实盘有但本地无 (可能是今日买入成功但确认记录丢失，或者手动买入)
                logger.info(f"  {base_code}: 实盘有持仓但本地未追踪，尝试添加记录...")
                
                # 尝试从今日信号中恢复 SL/TP
                signal = next((s for s in self.signals_cache if s['stock_code'][:6] == base_code), None)
                
                if signal:
                    ref_price = signal.get('current_price', 0)
                    raw_sl = signal.get('stop_loss')
                    raw_tp = signal.get('take_profit')
                    # 按实际成交价偏移重算
                    adjusted_sl = (actual_entry - (ref_price - float(raw_sl))) if ref_price > 0 and raw_sl is not None else raw_sl
                    adjusted_tp = (actual_entry + (float(raw_tp) - ref_price)) if ref_price > 0 and raw_tp is not None else raw_tp
                    
                    self.tracking_data["positions"][base_code] = {
                        "entry_date": today_str,
                        "entry_price": actual_entry,
                        "stop_loss": adjusted_sl,
                        "take_profit": adjusted_tp,
                        "confidence": signal.get('confidence'),
                        "is_st": signal.get('is_st', False),
                    }
                    logger.info(f"  {base_code}: 已从信号列表恢复元数据并添加。")
                else:
                    # 彻底无元数据，添加基础记录
                    self.tracking_data["positions"][base_code] = {
                        "entry_date": today_str, # 只能假设是今天
                        "entry_price": actual_entry,
                        "stop_loss": None,
                        "take_profit": None,
                        "is_st": False, # 默认
                    }
                    logger.info(f"  {base_code}: 无关联信号，已添加基础追踪记录。")
                modified = True
            else:
                # 修正已有的成本价
                meta = self.tracking_data["positions"][base_code]
                old_entry = meta.get('entry_price', 0)
                if abs(actual_entry - old_entry) >= 0.001:
                    old_sl = meta.get('stop_loss')
                    old_tp = meta.get('take_profit')
                    new_sl = round(actual_entry + (float(old_sl) - old_entry), 3) if old_sl is not None and old_entry > 0 else old_sl
                    new_tp = round(actual_entry + (float(old_tp) - old_entry), 3) if old_tp is not None and old_entry > 0 else old_tp
                    
                    meta['entry_price'] = actual_entry
                    meta['stop_loss'] = new_sl
                    meta['take_profit'] = new_tp
                    logger.info(f"  {base_code}: 成本价修正 {old_entry} → {actual_entry} | SL {old_sl} → {new_sl}")
                    modified = True

        if modified:
            self._save_tracking()
            logger.info("update_entry_prices: tracking.json 已同步。")
        else:
            logger.info("update_entry_prices: 无需变更。")

    def is_in_buy_window(self) -> bool:
        now = datetime.now().strftime("%H:%M:%S")
        return BUY_WINDOW_START <= now <= BUY_WINDOW_END

    def is_in_sell_window(self) -> bool:
        now = datetime.now().strftime("%H:%M:%S")
        return SELL_WINDOW_START <= now <= SELL_WINDOW_END
