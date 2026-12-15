#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
全市场数据增量更新脚本 (Baostock 版)

一次跑完日常所需的五类数据，顺序**有依赖**，不要随意调换：

  1. 个股日频行情      → stock_daily.db
  2. 个股财务基本面    → stock_finance.db
  3. 指数日线 + 货币供应 → index_daily / macro_money_supply
  4. 行业季频快照      → stock_industry（2026-12-02 并入）
  5. 因子缓存增量更新  → TrainingConfig.CURRENT_CACHE_DIR

第 3 步必须排在第 5 步之前：指数日线是 idx_* 和部分 msens_* 因子的原料。
必需指数缺少最新行情日时，不更新因子缓存。

原本独立的落库脚本（ingest_index_and_macro.py / update_industry.py）已先后
并入本流程 —— 它们本就是"每日数据更新"的一部分，单独放一个脚本
只会让人忘记跑它（行业表曾因此停在 2026-03-23 长达 8 个月）。

沿用 E10 预告落库的三条纪律：
  1. 探针先行：接口空返回 = 登录/配额/接口坏，立即中止，不写任何进度；
  2. 字段名硬校验：缺关键列直接 ABORT 并打印实际列名（query_forecast_report
     的 pubDate 改名坑真踩过一次）；
  3. 幂等可重跑：INSERT OR REPLACE + 主键，重跑不产生重复行。

用法:
  python scripts/update_daily_data.py                      # 全市场增量（含指数/货币/因子缓存）
  python scripts/update_daily_data.py --skip-index --skip-money
  python scripts/update_daily_data.py --mode single --symbol sh.600000
  python scripts/update_daily_data.py --probe-constituents # 只探针成分股 API 深度
"""
import sys
import os
import argparse
import socket
import contextlib
import sqlite3
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
from tqdm import tqdm

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.data.baostock_main import BaostockDataManager
import config
from config import DATABASE_PATH
from config.baostock_config import BAOSTOCK_SOCKET_TIMEOUT, REQUIRED_INDEX_CODES


# ==============================================================================
# 指数日线 + 货币供应落库
# ==============================================================================

# 先补生产因子依赖的指数，再补中证500和上证50。
INDEX_CODES = (*REQUIRED_INDEX_CODES, 'sh.000905', 'sh.000016')

INDEX_DDL = '''
CREATE TABLE IF NOT EXISTS index_daily (
    code TEXT, date TEXT,
    open REAL, high REAL, low REAL, close REAL, preclose REAL,
    volume REAL, amount REAL, pctChg REAL,
    PRIMARY KEY (code, date)
)
'''

MONEY_DDL = '''
CREATE TABLE IF NOT EXISTS macro_money_supply (
    statMonth TEXT PRIMARY KEY,
    m0Month REAL, m0YOY REAL, m0ChainRelative REAL,
    m1Month REAL, m1YOY REAL, m1ChainRelative REAL,
    m2Month REAL, m2YOY REAL, m2ChainRelative REAL,
    fetched_at TEXT
)
'''


def _f(x):
    try:
        return float(x) if x not in ('', None) else None
    except (TypeError, ValueError):
        return None


def ingest_index(start: str, end: str, *, incremental: bool = True) -> bool:
    from core.data.baostock_fetcher_methods import _bs_query
    from core.factors.index_relative_factors import missing_index_bars, valid_index_bar

    if start > end:
        raise ValueError(f'指数起始日 {start} 晚于目标日 {end}')
    fields = 'date,code,open,high,low,close,preclose,volume,amount,pctChg'
    numeric_fields = fields.split(',')[2:]
    ok = True
    with contextlib.closing(sqlite3.connect(DATABASE_PATH, timeout=60.0)) as conn:
        conn.execute(INDEX_DDL)
        conn.execute('CREATE INDEX IF NOT EXISTS idx_index_daily_date ON index_daily (date)')
        conn.commit()
        recent_start = max(start, (date.fromisoformat(end) - timedelta(
            days=config.TrainingConfig.FACTOR_CACHE_LOOKBACK_DAYS)).isoformat())
        gaps = missing_index_bars(conn, recent_start, end, INDEX_CODES) if incremental else {}
        seeded = {code for code, in conn.execute('SELECT DISTINCT code FROM index_daily WHERE date <= ?', (end,))}
        for code in INDEX_CODES:
            missing_days = gaps.get(code, [])
            query_start = start
            if incremental and code in seeded:
                if not missing_days:
                    continue
                query_start = missing_days[0]

            rs = _bs_query('query_history_k_data_plus', code=code, fields=fields,
                           start_date=query_start, end_date=end, frequency='d')
            if rs is None or not rs.data:
                print(f'[警告] 指数 {code} 无返回: {query_start} → {end}')
                ok = False
                continue
            missing = {'date', 'code', 'close', 'preclose', 'pctChg'} - set(rs.fields)
            if missing:
                print(f'[警告] 指数 {code} 返回缺列 {sorted(missing)}，实际列 {rs.fields}')
                ok = False
                continue

            needed = set(missing_days)
            if code not in seeded or not incremental:
                needed.add(end)
            rows = []
            for values in rs.data:
                row = dict(zip(rs.fields, values))
                day = row.get('date')
                if row.get('code') != code or not isinstance(day, str) or not query_start <= day <= end:
                    continue
                if incremental and code in seeded and day not in needed:
                    continue
                numbers = {c: _f(row.get(c)) for c in numeric_fields}
                if valid_index_bar(numbers['close'], numbers['preclose'], numbers['pctChg']):
                    rows.append((code, day, *numbers.values()))
            conn.executemany(
                'INSERT OR REPLACE INTO index_daily VALUES (?,?,?,?,?,?,?,?,?,?)', rows)
            conn.commit()
            dates = {row[1] for row in rows}
            print(f'  {code}: {len(rows)} 行  {min(dates, default="-")} → {max(dates, default="-")}')
            unresolved = needed - dates
            if unresolved:
                print(f'[警告] 指数 {code} 仍缺 {len(unresolved)} 个交易日（首日 {min(unresolved)}）')
                ok = False
        n = conn.execute('SELECT COUNT(*), COUNT(DISTINCT code) FROM index_daily').fetchone()
        print(f'index_daily 合计: {n[0]} 行 / {n[1]} 个指数')
    return ok


def ingest_money(start_ym: str, end_ym: str) -> bool:
    """货币供应月度落库。M1-M2 剪刀差是标量门终检（T116）唯一的外生条件化信号。

    PIT 对齐一律按 ``statMonth 次月 15 日``才可见（月度数据发布滞后约次月
    10~15 日），特征侧不得直接用 statMonth 当可见日。
    """
    from config.baostock_config import META_DB_PATH
    from core.data.baostock_fetcher_methods import _bs_query

    rs = _bs_query('query_money_supply_data_month', start_date=start_ym, end_date=end_ym)
    if rs is None or not rs.data:
        print('[ABORT] 货币供应无返回 —— 接口/登录异常，不写库')
        return False
    cols = list(rs.fields)
    # E10 字段名硬校验：剪刀差必需 m1YOY/m2YOY。
    # 首跑实测：接口把年月拆成 statYear + statMonth 两列（statMonth 只有 '01'..'12'），
    # 只存 statMonth 会让主键把全部历史坍缩成 12 行 —— 必须组合成 'YYYY-MM'。
    need = ['statYear', 'statMonth', 'm1YOY', 'm2YOY']
    missing = [c for c in need if c not in cols]
    if missing:
        print(f'[ABORT] 货币供应返回 {len(rs.data)} 行但缺列 {missing} —— 实际列 {cols}；'
              f'接口字段名与预期不符，先修本脚本的列映射，不要落库。')
        return False
    idx = {c: cols.index(c) for c in cols}
    now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    keep = ['m0Month', 'm0YOY', 'm0ChainRelative',
            'm1Month', 'm1YOY', 'm1ChainRelative',
            'm2Month', 'm2YOY', 'm2ChainRelative']
    rows = []
    for r in rs.data:
        ym = f"{r[idx['statYear']]}-{str(r[idx['statMonth']]).zfill(2)}"
        vals = [r[idx[c]] if c in idx else None for c in keep]
        rows.append((ym,) + tuple(_f(v) for v in vals) + (now,))

    conn = sqlite3.connect(META_DB_PATH, timeout=60.0)
    try:
        conn.execute('DROP TABLE IF EXISTS macro_money_supply')
        conn.execute(MONEY_DDL)
        conn.executemany(
            'INSERT OR REPLACE INTO macro_money_supply VALUES (?,?,?,?,?,?,?,?,?,?,?)', rows)
        conn.commit()
        chk = conn.execute(
            'SELECT MIN(statMonth), MAX(statMonth), COUNT(*) FROM macro_money_supply').fetchone()
        nn = conn.execute('SELECT COUNT(*) FROM macro_money_supply '
                          'WHERE m1YOY IS NOT NULL AND m2YOY IS NOT NULL').fetchone()[0]
        print(f'macro_money_supply: {chk[2]} 行  {chk[0]} → {chk[1]}  '
              f'(m1YOY&m2YOY 非空 {nn})')
    finally:
        conn.close()
    return True


def probe_constituents():
    """只探针不落库：验证 query_hs300_stocks(date) 的历史深度。

    若只有近期快照，拿它做历史特征就是幸存者偏差 —— 所以先探针，不建表。
    """
    from core.data.baostock_fetcher_methods import _bs_query
    print('成分股 API 历史深度探针（只打印，不建表）:')
    for d in ['2010-06-30', '2015-06-30', '2020-06-30', '2024-06-28', '2026-08-14']:
        for api in ['query_hs300_stocks', 'query_zz500_stocks', 'query_sz50_stocks']:
            rs = _bs_query(api, date=d)
            n = len(rs.data) if rs is not None else -1
            print(f'  {api}({d}): {n} 行')


def update_index_and_macro(start: str, end: str, *, index_end: str,
                           do_index: bool = True, do_money: bool = True,
                           incremental: bool = True) -> bool:
    from core.data.baostock_fetcher import BaostockFetcher

    with _socket_timeout(BAOSTOCK_SOCKET_TIMEOUT):
        if not BaostockFetcher._bs_login():
            print('[ABORT] baostock 登录失败')
            return False
        try:
            index_ok = not do_index or ingest_index(start, index_end, incremental=incremental)
            money_ok = not do_money or ingest_money(start[:7], end[:7])
            return index_ok and money_ok
        finally:
            _bs_logout()


def _bs_logout():
    """通过统一的会话状态注销并释放会话锁。"""
    try:
        from core.data.baostock_fetcher import BaostockFetcher
        BaostockFetcher.logout()
    except Exception:
        pass


# ==============================================================================
# 个股行情 / 财务
# ==============================================================================

def update_single_stock(symbol, incremental=False, start_date=None, end_date=None):
    """更新单只股票数据"""
    print(f"\n开始更新股票 {symbol} | 模式: {'增量' if incremental else '全量'}")
    manager = BaostockDataManager()
    try:
        # 单只更新时仍保持原有逻辑顺序
        manager.update_stock_data(symbol, incremental=incremental, start_date=start_date, end_date=end_date)
        manager.update_finance_data(symbol, incremental=incremental)
    finally:
        manager.close()
        manager.logout()

def update_multiple_stocks(symbols, incremental=True, workers=None, start_date=None, end_date=None):
    """批量更新多只股票数据"""
    if workers is None:
        workers = config.WORKERS_NUM

    print(f"\n正在批量更新 {len(symbols)} 只股票 (并发数: {workers}) | 模式: {'增量' if incremental else '全量'}")
    manager = BaostockDataManager()
    try:
        # 核心逻辑：先同步所有股票的日频数据
        print("\n--- 第一步: 同步日频行情数据 ---")
        manager.update_specific_stocks(symbols, incremental=incremental, workers=workers, mode='daily', start_date=start_date, end_date=end_date)

        # 再同步所有股票的财务数据
        print("\n--- 第二步: 同步财务基本面数据 ---")
        manager.update_specific_stocks(symbols, incremental=incremental, workers=workers, mode='finance')
    finally:
        manager.close()

@contextlib.contextmanager
def _stdout_to_log():
    """把当前进程的 Python stdout/stderr 追加到 UTF-8 更新日志。

    不用 os.dup2 替换 fd 1：它会关闭 WindowsConsoleIO 缓存的控制台句柄，
    让下一条 print 抛 WinError 6。spawn worker 不继承 Python 流对象；
    定时任务由 scheduler 启动独立进程，在启动时将标准句柄一起接到日志。
    此上下文会临时替换全局流，不应在线程中与后端请求共用一个进程。
    若调度器已提供日志标准句柄，则直接复用，避免重复打开同一文件覆盖 worker 输出。
    """
    inherited_log = os.environ.get('QUANT_DAILY_UPDATE_LOG')
    if inherited_log:
        yield inherited_log
        return
    log_dir = os.path.join(PROJECT_ROOT, 'diagnose_output')
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, f'daily_update_{datetime.now().strftime("%Y%m%d")}.log')
    with open(path, 'a', encoding='utf-8', buffering=1) as log_file:
        with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
            yield path


@contextlib.contextmanager
def _socket_timeout(seconds):
    """给本进程新建的 socket 设默认超时，退出时恢复。

    baostock 的 login()/recv() 没有超时参数，服务端不响应时会**永久阻塞**。
    实测 2026-09-11 的定时任务因此挂起 12 天（max_instances=1 让之后 7 个
    交易日的定时任务全部被 skip）。这里只改"新建 socket 的默认值"，
    并在退出时恢复原值，不影响 uvicorn 等已建立的监听 socket。
    """
    old = socket.getdefaulttimeout()
    socket.setdefaulttimeout(seconds)
    try:
        yield
    finally:
        socket.setdefaulttimeout(old)


def _latest_stock_date(end: str) -> str:
    path = Path(DATABASE_PATH).resolve()
    with contextlib.closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=5.0)) as conn:
        latest = conn.execute('SELECT MAX(date) FROM daily_data WHERE date <= ?', (end,)).fetchone()[0]
    if latest is None:
        raise RuntimeError(f'截至 {end} 没有个股日线，无法确定指数更新目标日')
    return latest


def repair_index_factor_cache(start: str, end: str, cache_dir: str) -> int:
    import numpy as np
    import pandas as pd
    from core.factors.index_relative_factors import (
        INDEX_REL_COLUMNS, INDEX_REL_FILLS, MARKET_INDEX, board_series, compute_features,
        load_index_returns, require_index_bars,
    )
    from core.factors.market_sensitivity import (
        MSENS_COLUMNS, MSENS_FILLS, compute_production_features, index_volatility,
    )
    from core.factors.rolling_stats import align_to_dates

    if start > end:
        raise ValueError(f'修复起始日 {start} 晚于最近行情日 {end}')
    files = sorted(Path(cache_dir).glob('*_factors.parquet'))
    if not files:
        raise FileNotFoundError(f'因子缓存为空: {cache_dir}')
    path = Path(DATABASE_PATH).resolve()
    msens_columns = [c for c in MSENS_COLUMNS if c.startswith(('msens_idxret_', 'msens_idxvol_'))]
    columns = INDEX_REL_COLUMNS + msens_columns
    updated = 0
    with contextlib.closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=5.0)) as conn:
        lookback_start = (date.fromisoformat(start) - timedelta(
            days=config.TrainingConfig.FACTOR_CACHE_LOOKBACK_DAYS)).isoformat()
        require_index_bars(conn, lookback_start, end)
        indices = load_index_returns(str(path), refresh=True)
        market_vol = index_volatility(indices)
        for file in tqdm(files, desc='修复指数相关因子'):
            cached = pd.read_parquet(file)
            days = cached['date'].astype(str).str[:10]
            affected = days.between(start, end).to_numpy()
            if not affected.any():
                continue
            code = file.name.removesuffix('_factors.parquet')
            missing = set(columns) - set(cached.columns)
            if missing:
                raise RuntimeError(f'{code} 缓存缺少待修复的因子列: {sorted(missing)}')
            stock = pd.read_sql_query(
                'SELECT date, pctChg FROM daily_data WHERE code=? AND date<=? ORDER BY date',
                conn, params=(code, end), index_col='date',
            )
            if not days[affected].isin(stock.index).all():
                raise RuntimeError(f'{code} 待修复的因子行缺少对应个股行情')
            returns = pd.to_numeric(stock['pctChg'], errors='coerce') / 100.0
            relative = compute_features(returns, indices[MARKET_INDEX], board_series(code, indices))
            sensitivity = compute_production_features(returns, code, indices, market_vol, None)
            corrected = np.column_stack((
                align_to_dates(relative, days, INDEX_REL_COLUMNS, INDEX_REL_FILLS).to_numpy()[affected],
                align_to_dates(sensitivity, days, msens_columns, MSENS_FILLS).to_numpy()[affected],
            ))
            if np.array_equal(cached.loc[affected, columns].to_numpy(), corrected):
                continue
            cached.loc[affected, columns] = corrected
            with tempfile.NamedTemporaryFile(dir=file.parent, suffix='.tmp', delete=False) as handle:
                tmp = Path(handle.name)
            try:
                cached.to_parquet(tmp, index=False)
                os.replace(tmp, file)
            finally:
                tmp.unlink(missing_ok=True)
            updated += 1
    print(f'指数相关因子修复完成: {start} → {end}，已修改 {updated} 个缓存文件')
    return updated


def _run_index_and_macro_step(do_index, do_money, start, *, index_end, incremental):
    from core.data.baostock_fetcher_methods import QuotaExceededError

    try:
        ok = update_index_and_macro(start, datetime.now().strftime('%Y-%m-%d'),
                                    index_end=index_end, do_index=do_index, do_money=do_money,
                                    incremental=incremental)
    except (QuotaExceededError, OSError) as e:
        print(f'[警告] 指数/货币供应更新失败，不撤销已同步的个股行情: {e}')
        return False
    if not ok:
        print('[警告] 指数/货币供应落库未完全成功')
    return ok


def update_all_stocks(incremental=True, workers=None, start_date=None, end_date="2030-01-01",
                      do_index=True, do_money=True, do_industry=True, index_start='2005-01-01'):
    """更新所有股票数据 + 指数/货币供应 + 行业季频 + 因子缓存。

    外面套两层护栏（2026-09-23 事故后加）：
      * ``_socket_timeout``  —— 防止 baostock 无响应时永久阻塞；
      * ``_stdout_to_log``   —— print 输出落盘，事后可查现场。
    返回日志文件路径；异常向调用方传播。
    """
    with _socket_timeout(BAOSTOCK_SOCKET_TIMEOUT):
        with _stdout_to_log() as log_path:
            _update_all_stocks_impl(incremental=incremental, workers=workers,
                                    start_date=start_date, end_date=end_date,
                                    do_index=do_index, do_money=do_money,
                                    do_industry=do_industry, index_start=index_start)
            return log_path


def _update_all_stocks_impl(incremental=True, workers=None, start_date=None, end_date="2030-01-01",
                            do_index=True, do_money=True, do_industry=True, index_start='2005-01-01'):
    if workers is None:
        workers = config.WORKERS_NUM

    print(f"\n=== 开始同步全市场数据 (源: Baostock) | 模式: {'增量' if incremental else '全量'} ===")
    manager = BaostockDataManager()
    try:
        # 第一步：获取日频数据
        print("\n--- 第一步: 同步全市场日频数据 ---")
        manager.init_all_stocks(incremental=incremental, workers=workers, mode='daily', start_date=start_date, end_date=end_date)

        # 第二步：获取财务数据
        print("\n--- 第二步: 同步全市场财务数据 ---")
        manager.init_all_stocks(incremental=incremental, workers=workers, mode='finance')
    finally:
        manager.close()

    today = datetime.now().strftime('%Y-%m-%d')
    source_end = _latest_stock_date(min(end_date, today))
    if do_index or do_money:
        print("\n--- 第三步: 同步指数日线 / 货币供应 ---")
        _run_index_and_macro_step(do_index, do_money, index_start,
                                  index_end=source_end, incremental=incremental)
    else:
        print("\n--- 第三步: 跳过指数/货币供应 (--skip-index / --skip-money) ---")

    if do_industry:
        print("\n--- 第四步: 同步行业季频快照 ---")
        try:
            from scripts.update_industry import main as update_industry_main
            # 增量模式：只补缺失的季末快照，已有季度跳过；单次失败记日志不中断整批。
            rc = update_industry_main([])
            if rc != 0:
                print(f'[警告] 行业快照未完全成功（rc={rc}），已同步的行情不受影响')
        except Exception as e:
            import traceback
            print(f"[警告] 行业快照更新未完成，已同步的行情不受影响: {e}")
            traceback.print_exc()
    else:
        print("\n--- 第四步: 跳过行业快照 (--skip-industry) ---")

    print("\n--- 第五步: 更新选股因子缓存 ---")
    try:
        from scripts.select_stocks import _update_factor_cache_incremental, get_all_stock_codes

        cache_dir = os.path.join(PROJECT_ROOT, config.TrainingConfig.CURRENT_CACHE_DIR)
        _update_factor_cache_incremental(
            db_path=DATABASE_PATH,
            codes=get_all_stock_codes(DATABASE_PATH),
            cache_dir=cache_dir,
            workers=workers,
            end_date=source_end,
        )
    except Exception as e:
        import traceback
        print(f"[警告] 因子缓存更新未完成，已同步的行情不受影响: {e}")
        traceback.print_exc()

    # ── 第六步：交易日历（年频门禁，权威区间落后才联网生成） ──
    # needs_refresh 只读本地 JSON，日常 364 天零成本跳过；年初首次日更才走
    # 带会话锁的生成链路。失败只记日志：日历外推区间已覆盖未来 4 年，
    # 缺一次权威刷新不会中断行情同步，也不影响买入（新鲜度检查兜底）。
    print("\n--- 第六步: 更新交易日历（年频门禁）---")
    try:
        from scripts.generate_trade_calendar import refresh_if_needed
        refresh_if_needed()
    except Exception as e:
        import traceback
        print(f"[警告] 交易日历更新未完成，已同步的行情不受影响: {e}")
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description='股票数据增量更新脚本')
    parser.add_argument('--mode', choices=['single', 'multiple', 'all'], default='all')
    parser.add_argument('--symbol', type=str, help='股票代码 (mode=single)')
    parser.add_argument('--symbols', type=str, nargs='+', help='代码列表 (mode=multiple)')
    parser.add_argument('--full', action='store_true', help='全量更新 (从 10 年前开始)')
    parser.add_argument('--workers', type=int, default=None, help=f'并发线程数 (默认: {config.WORKERS_NUM})')
    parser.add_argument('--start', type=str, default='2010-01-01', help='起始日期 (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default='2030-01-01', help='结束日期 (YYYY-MM-DD)')

    # ── 指数 / 宏观 ──
    parser.add_argument('--skip-index', action='store_true',
                        help='跳过指数日线落库（idx_* 因子的原料，日常不要跳）')
    parser.add_argument('--skip-money', action='store_true',
                        help='跳过货币供应月度落库')
    parser.add_argument('--skip-industry', action='store_true',
                        help='跳过行业季频快照落库（行业停更 8 个月的教训：日常不要跳）')
    parser.add_argument('--index-start', type=str, default='2005-01-01',
                        help='指数/货币供应起始界限；指数默认只补缺口，--full 可重刷区间')
    special = parser.add_mutually_exclusive_group()
    special.add_argument('--only-index-macro', action='store_true',
                         help='只跑指数+货币供应，不动个股行情与因子缓存')
    special.add_argument('--repair-index-factors-from', type=date.fromisoformat, metavar='YYYY-MM-DD',
                         help='用已补齐的指数日线修复此日起已写入的指数相关因子，不联网')
    special.add_argument('--probe-constituents', action='store_true',
                         help='只探针成分股 API 的历史深度（不建表不落库），跑完即退出')

    args = parser.parse_args()
    incremental = not args.full

    if args.probe_constituents:
        from core.data.baostock_fetcher import BaostockFetcher
        if not BaostockFetcher._bs_login():
            print('[ABORT] baostock 登录失败')
            return 1
        try:
            probe_constituents()
        finally:
            _bs_logout()
        return 0

    if args.repair_index_factors_from or args.only_index_macro:
        today = datetime.now().strftime('%Y-%m-%d')
        if args.repair_index_factors_from:
            target = _latest_stock_date(min(args.end, today))
            cache_dir = os.path.join(PROJECT_ROOT, config.TrainingConfig.CURRENT_CACHE_DIR)
            repair_index_factor_cache(args.repair_index_factors_from.isoformat(), target, cache_dir)
            return 0
        if args.skip_index and args.skip_money:
            parser.error('--only-index-macro 不能同时跳过指数和货币供应')
        target = today if args.skip_index else _latest_stock_date(min(args.end, today))
        ok = _run_index_and_macro_step(not args.skip_index, not args.skip_money, args.index_start,
                                       index_end=target, incremental=incremental)
        return 0 if ok else 1

    if args.mode == 'single' and args.symbol:
        update_single_stock(args.symbol, incremental=incremental, start_date=args.start, end_date=args.end)
    elif args.mode == 'multiple' and args.symbols:
        update_multiple_stocks(args.symbols, incremental=incremental, workers=args.workers, start_date=args.start, end_date=args.end)
    else:
        update_all_stocks(incremental=incremental, workers=args.workers,
                          start_date=args.start, end_date=args.end,
                          do_index=not args.skip_index,
                          do_money=not args.skip_money,
                          do_industry=not args.skip_industry,
                          index_start=args.index_start)
    return 0

if __name__ == "__main__":
    sys.exit(main())
