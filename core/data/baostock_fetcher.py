"""
Baostock 数据获取器 - 基础类
核心特性：
1. 使用不复权数据 + 前复权因子实现动态前复权
2. 获取完整的财务基本面数据
3. 统一使用 daily_data 作为主表名
"""
import pandas as pd
import sqlite3
import os
import sys
import time
import baostock as bs
from datetime import datetime
from typing import List, Dict, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config.baostock_config import DATABASE_PATH, META_DB_PATH, FINANCE_DB_PATH

# Baostock 限制同一账号/IP 同时只有 1 个登录会话，并发连接会触发黑名单。
# 用跨进程文件锁把“登录→注销”包成全局临界区：任意时刻全机器最多 1 个 baostock 会话。
_BS_LOCK_PATH = os.path.join(os.path.dirname(DATABASE_PATH), '.baostock_session.lock')
_BS_LOCK_FD = None
# 等待其他进程释放会话锁的最长阻塞时间（秒）。正常 cron 不重叠；手动并发跑则超时放弃，优于被拉黑。
BS_SESSION_LOCK_TIMEOUT = 3600.0


def _acquire_bs_session_lock(timeout: float = BS_SESSION_LOCK_TIMEOUT) -> int:
    """阻塞获取跨进程 baostock 会话锁，返回锁文件 fd；超时抛 TimeoutError。"""
    global _BS_LOCK_FD
    if _BS_LOCK_FD is not None:
        return _BS_LOCK_FD
    fd = os.open(_BS_LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o644)
    os.lseek(fd, 0, os.SEEK_SET)
    deadline = time.time() + timeout
    waited = False
    while True:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _BS_LOCK_FD = fd
            if waited:
                print(f"[baostock-lock] 已获取会话锁 (PID: {os.getpid()})")
            return fd
        except (OSError, IOError):
            if not waited:
                waited = True
                print(f"[baostock-lock] 等待其他进程的 baostock 会话锁 (最多 {timeout:.0f}s, PID: {os.getpid()})...")
            if time.time() >= deadline:
                os.close(fd)
                raise TimeoutError(
                    f"等待 baostock 会话锁超时 ({timeout:.0f}s)，可能另有进程正在访问 Baostock API；"
                    f"并发连接会触发黑名单，已主动放弃本次登录"
                )
            time.sleep(2)


def _release_bs_session_lock():
    """释放跨进程 baostock 会话锁（进程退出时 OS 也会自动释放，作为兜底）。"""
    global _BS_LOCK_FD
    fd = _BS_LOCK_FD
    if fd is None:
        return
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
    except (OSError, IOError):
        pass
    finally:
        try:
            os.close(fd)
        except Exception:
            pass
        _BS_LOCK_FD = None


class _EofGuardSocket:
    def __init__(self, connection):
        self._connection = connection

    def recv(self, *args, **kwargs):
        data = self._connection.recv(*args, **kwargs)
        if not data:
            raise ConnectionError('Baostock socket closed before response completed')
        return data

    def __getattr__(self, name):
        return getattr(self._connection, name)


def _install_bs_eof_guard():
    from baostock.common import context
    from baostock.util.socketutil import SocketUtil

    original_connect = SocketUtil.connect

    def connect(self):
        original_connect(self)
        connection = getattr(context, 'default_socket', None)
        if connection is not None:
            # SDK 的 recv 循环不检查 EOF，空返回必须变成它能捕获的异常。
            context.default_socket = _EofGuardSocket(connection)

    SocketUtil.connect = connect


_install_bs_eof_guard()


def _close_bs_socket():
    from baostock.common import context

    connection = getattr(context, 'default_socket', None)
    try:
        if connection is not None:
            connection.close()
    except OSError:
        pass
    finally:
        context.default_socket = None


class BaostockFetcher:
    """
    Baostock 数据获取器基类
    """
    _global_bs_logged_in = False
    
    _db_initialized = False
    
    def __init__(self):
        self.db_path = DATABASE_PATH
        self.db_dir = os.path.dirname(self.db_path)
        self._conn = None
        if not BaostockFetcher._db_initialized:
            self.init_database()
            BaostockFetcher._db_initialized = True
    
    @property
    def conn(self):
        if self._conn is None:
            self._conn = self._get_conn()
        return self._conn
    
    def _get_conn(self):
        """获取数据库连接并附加其他数据库"""
        conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
        # WAL 模式和 Synchronous 设置移动到 init_database 中，不再每次连接都设置，减少写事务开销
        conn.row_factory = sqlite3.Row
        
        # 附加其他数据库
        db_configs = {
            'meta': META_DB_PATH,
            'finance': FINANCE_DB_PATH
        }
        for alias, path in db_configs.items():
            if os.path.exists(path):
                conn.execute(f"ATTACH DATABASE '{path}' AS {alias}")
        return conn

    def safe_commit(self, max_retries: int = 5, initial_delay: float = 0.5):
        """
        带重试机制的提交，解决 sqlite3 "database is locked" 问题
        """
        import time
        import random
        
        last_err = None
        for i in range(max_retries):
            try:
                self.conn.commit()
                return
            except sqlite3.OperationalError as e:
                if "database is locked" in str(e):
                    last_err = e
                    # 随机指数避让
                    delay = initial_delay * (2 ** i) + random.random()
                    time.sleep(delay)
                    continue
                else:
                    raise
            except Exception as e:
                raise e
        
        if last_err:
            print(f"  ⚠ 数据库提交多次重试失败 (PID: {os.getpid()}): {last_err}")
            raise last_err
    
    @classmethod
    def _bs_login(cls, force: bool = False) -> bool:
        """登录 baostock（含跨进程会话锁，保证全机器同时仅 1 个会话）"""
        if force or not BaostockFetcher._global_bs_logged_in:
            # 先拿跨进程锁，再登录；锁在 logout() 时释放
            _acquire_bs_session_lock()
            try:
                BaostockFetcher._global_bs_logged_in = False
                if force:
                    _close_bs_socket()
                lg = bs.login()
                if lg.error_code == '0':
                    BaostockFetcher._global_bs_logged_in = True
                    print(f"Baostock 登录成功 (PID: {os.getpid()})")
                    # 登录本身也是一次 API 调用，纳入每日配额计数（仅计数，不拦截登录）
                    try:
                        from .baostock_fetcher_methods import _register_api_call
                        _register_api_call(1, gate=False)
                    except Exception:
                        pass
                else:
                    print(f"Baostock 登录失败 (PID: {os.getpid()}): {lg.error_msg}")
                    if "黑名单" in str(lg.error_msg):
                        try:
                            from .baostock_fetcher_methods import _mark_server_blacklist
                            _mark_server_blacklist()
                        except Exception:
                            pass
                    _close_bs_socket()
                    _release_bs_session_lock()  # 登录失败同样要释放锁
                    return False
            except Exception:
                BaostockFetcher._global_bs_logged_in = False
                _close_bs_socket()
                _release_bs_session_lock()  # 异常时释放锁，避免死锁
                raise
        return BaostockFetcher._global_bs_logged_in
    
    def close(self):
        """关闭数据库连接 (不注销 baostock，由管理器统一注销)"""
        if self._conn:
            self._conn.close()
            self._conn = None
    
    @classmethod
    def logout(cls):
        """显式注销 baostock（释放跨进程会话锁）"""
        try:
            if BaostockFetcher._global_bs_logged_in:
                bs.logout()
                print("Baostock 已注销")
        finally:
            BaostockFetcher._global_bs_logged_in = False
            try:
                _close_bs_socket()
            finally:
                _release_bs_session_lock()
    
    def init_database(self):
        """初始化数据库表结构"""
        with sqlite3.connect(self.db_path, timeout=60.0) as conn:
            # 在初始化时设置一次即可，WAL 模式是数据库级别持久的
            conn.execute('PRAGMA journal_mode=WAL')
            conn.execute('PRAGMA synchronous=OFF') 
            
            # 统一使用 daily_data 表名
            conn.execute('''
                CREATE TABLE IF NOT EXISTS daily_data (
                    code TEXT,
                    date TEXT,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL,
                    preclose REAL,
                    volume REAL,
                    amount REAL,
                    adjustflag TEXT,
                    turnover_rate REAL,
                    tradestatus INTEGER,
                    pctChg REAL,
                    peTTM REAL,
                    pbMRQ REAL,
                    psTTM REAL,
                    pcfNcfTTM REAL,
                    is_st INTEGER,
                    PRIMARY KEY (code, date)
                )
            ''')
            
            # 复权因子表
            conn.execute('''
                CREATE TABLE IF NOT EXISTS adjust_factor (
                    code TEXT,
                    date TEXT,
                    fore_adjust_factor REAL,
                    back_adjust_factor REAL,
                    PRIMARY KEY (code, date)
                )
            ''')
            
            # 创建索引
            conn.execute('CREATE INDEX IF NOT EXISTS idx_daily_date ON daily_data (date)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_daily_code_date ON daily_data (code, date)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_adjust_date ON adjust_factor (date)')
            conn.execute('CREATE INDEX IF NOT EXISTS idx_adjust_code_date ON adjust_factor (code, date)')
        
        # 初始化财务数据库
        self._init_finance_database()
        
        # 初始化元数据数据库
        self._init_meta_database()
        
        # 检查并补齐 daily_data 缺少的列
        self._check_and_update_schema()


    def _check_and_update_schema(self):
        """检查 daily_data 结构，补齐缺少的列 (如 PE/PB 等)"""
        try:
            with sqlite3.connect(self.db_path, timeout=30.0) as conn:
                cursor = conn.cursor()
                cursor.execute("PRAGMA table_info(daily_data)")
                columns = [col[1] for col in cursor.fetchall()]
                
                # 需要确保存在的列
                new_columns = {
                    'preclose': 'REAL',
                    'adjustflag': 'TEXT',
                    'turnover_rate': 'REAL',
                    'tradestatus': 'INTEGER',
                    'pctChg': 'REAL',
                    'peTTM': 'REAL',
                    'pbMRQ': 'REAL',
                    'psTTM': 'REAL',
                    'pcfNcfTTM': 'REAL',
                    'is_st': 'INTEGER'
                }
                
                for col, dtype in new_columns.items():
                    if col not in columns:
                        # 特殊处理 turn -> turnover_rate 的情况
                        if col == 'turnover_rate' and 'turn' in columns:
                             print(f"检测到旧列名 turn，正在重命名为 turnover_rate...")
                             # SQLite 3.25+ supports RENAME COLUMN, but for compatibility we might just add and copy
                             # But usually we can just add and later system will fill.
                             # Here we add the new one.
                             pass
                        
                        print(f"正在为 daily_data 添加缺失列: {col}")
                        conn.execute(f"ALTER TABLE daily_data ADD COLUMN {col} {dtype}")
                
                # 兼容旧列名（如果存在 turn 但没有 turnover_rate，进行一次性补偿）
                if 'turn' in columns and 'turnover_rate' in columns:
                    conn.execute("UPDATE daily_data SET turnover_rate = turn WHERE turnover_rate IS NULL")
                    # 不删除 turn 以保持安全
                # 检查并补齐财务表索引
                from config.baostock_config import FINANCE_TABLES
                finance_db_path = os.path.join(self.db_dir, 'stock_finance.db')
                if os.path.exists(finance_db_path):
                    with sqlite3.connect(finance_db_path) as f_conn:
                        for table in FINANCE_TABLES:
                            f_conn.execute(f'CREATE INDEX IF NOT EXISTS idx_{table}_code_stat ON {table} (code, stat_date)')
        except Exception as e:
            print(f"架构检查失败 (忽略): {e}")

    def _init_finance_database(self):
        """初始化财务数据库表结构 - 仅初始化配置开启的表"""
        from config.baostock_config import FINANCE_TABLES
        finance_db_path = os.path.join(self.db_dir, 'stock_finance.db')
        with sqlite3.connect(finance_db_path, timeout=30.0) as conn:
            # 盈利能力
            if 'profit_ability' in FINANCE_TABLES:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS profit_ability (
                        code TEXT, pub_date TEXT, stat_date TEXT,
                        roeAvg REAL, npMargin REAL, gpMargin REAL, netProfit REAL,
                        epsTTM REAL, MBRevenue REAL, totalShare REAL, liqaShare REAL,
                        PRIMARY KEY (code, pub_date, stat_date)
                    )
                ''')
            # 营运能力
            if 'operation_ability' in FINANCE_TABLES:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS operation_ability (
                        code TEXT, pub_date TEXT, stat_date TEXT,
                        NRTurnRatio REAL, NRTurnDays REAL, INVTurnRatio REAL, INVTurnDays REAL,
                        CATurnRatio REAL, AssetTurnRatio REAL,
                        PRIMARY KEY (code, pub_date, stat_date)
                    )
                ''')
            # 成长能力
            if 'growth_ability' in FINANCE_TABLES:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS growth_ability (
                        code TEXT, pub_date TEXT, stat_date TEXT,
                        YOYEquity REAL, YOYAsset REAL, YOYNI REAL, YOYEPSBasic REAL, YOYPNI REAL,
                        PRIMARY KEY (code, pub_date, stat_date)
                    )
                ''')
            # 偿债能力
            if 'balance_ability' in FINANCE_TABLES:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS balance_ability (
                        code TEXT, pub_date TEXT, stat_date TEXT,
                        currentRatio REAL, quickRatio REAL, cashRatio REAL, YOYLiability REAL,
                        liabilityToAsset REAL, assetToEquity REAL,
                        PRIMARY KEY (code, pub_date, stat_date)
                    )
                ''')
            # 现金流量
            if 'cash_flow' in FINANCE_TABLES:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS cash_flow (
                        code TEXT, pub_date TEXT, stat_date TEXT,
                        CAToAsset REAL, NCAToAsset REAL, tangibleAssetToAsset REAL,
                        ebitToInterest REAL, CFOToOR REAL, CFOToNP REAL, CFOToGr REAL,
                        PRIMARY KEY (code, pub_date, stat_date)
                    )
                ''')
            # 杜邦指数
            if 'dupont' in FINANCE_TABLES:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS dupont (
                        code TEXT, pub_date TEXT, stat_date TEXT,
                        dupontROE REAL, dupontAssetStoEquity REAL, dupontAssetTurn REAL,
                        dupontPnitoni REAL, dupontNitogr REAL, dupontTaxBurden REAL,
                        dupontIntburden REAL, dupontEbittogr REAL,
                        PRIMARY KEY (code, pub_date, stat_date)
                    )
                ''')
            # 业绩预告
            if 'performance_forecast' in FINANCE_TABLES:
                conn.execute('''
                    CREATE TABLE IF NOT EXISTS performance_forecast (
                        code TEXT, pub_date TEXT, stat_date TEXT,
                        profitForcastExpPubDate TEXT, profitForcastType TEXT,
                        profitForcastAbstract TEXT, profitForcastChgPctUp REAL, profitForcastChgPctDwn REAL,
                        PRIMARY KEY (code, pub_date, stat_date)
                    )
                ''')
            
            # 为启用的表添加索引
            for table in FINANCE_TABLES:
                conn.execute(f'CREATE INDEX IF NOT EXISTS idx_{table}_code_stat ON {table} (code, stat_date)')

    def _init_meta_database(self):
        """初始化元数据数据库表结构"""
        meta_db_path = META_DB_PATH
        with sqlite3.connect(meta_db_path, timeout=30.0) as conn:
            # 元数据库开启 WAL，降低并发写（配额计数 / 同步状态）时的 database is locked 概率
            conn.execute('PRAGMA journal_mode=WAL')
            conn.execute('PRAGMA synchronous=NORMAL')
            conn.execute('''
                CREATE TABLE IF NOT EXISTS sync_status (
                    code TEXT PRIMARY KEY,
                    last_daily_sync TEXT,
                    last_finance_sync TEXT
                )
            ''')
            # 每日 Baostock API 请求配额计数器（防止单日请求超过上限被拉黑）
            conn.execute('''
                CREATE TABLE IF NOT EXISTS api_quota (
                    date TEXT PRIMARY KEY,
                    count INTEGER NOT NULL DEFAULT 0
                )
            ''')
            # 基础股票列表缓存
            conn.execute('''
                CREATE TABLE IF NOT EXISTS stock_basic (
                    code TEXT PRIMARY KEY,
                    code_name TEXT,
                    ipoDate TEXT,
                    outDate TEXT,
                    type TEXT,
                    status TEXT,
                    update_time TEXT
                )
            ''')
            # 基础股票行业缓存（季频快照历史）
            #
            # 2026-12-02：主键由 code 单独改为 (code, update_date)。
            # 原设计是「单日快照」——INSERT OR REPLACE 按 code 覆盖，历史无法留存。
            # baostock query_stock_industry(date=...) 实测支持历史回溯（2015 年可取），
            # 因此按季频落库、保留 update_date 维度，行业归属变更才成为可 PIT 对齐的一手数据。
            # 现有调用方（_get_stock_industry_from_db）默认只返回最新快照，行为不变。
            conn.execute('''
                CREATE TABLE IF NOT EXISTS stock_industry (
                    code TEXT,
                    update_date TEXT,
                    stock_name TEXT,
                    industry TEXT,
                    industry_classification TEXT,
                    update_time TEXT,
                    PRIMARY KEY (code, update_date)
                )
            ''')
            # 低频数据集的「本期已检查」标记（复权因子等）。
            #
            # 为什么不复用 sync_status：那里的 stamp 语义是「**数据已入库**」，
            # 只在真的写进行之后才落 —— 这是故意的，为了让拉取失败/返回空能被
            # 下次增量自动重试，不被"假成功"状态掩盖。
            #
            # 但有一类数据不适用这个语义：它们的变更时点不定、频率远低于每天。
            # 复权因子只在除权除息时才变，而财报披露前的那些季度**天天都是空
            # 返回**。沿用「入库才 stamp」的话，空返回 = 永远不 stamp = 每晚把
            # 全历史重抓一遍（2026-10 实测 5126 只股票每晚白烧 ~5600 次调用，
            # 要一直烧到三季报披露）。这类数据的正确语义是「本期已经检查过了」，
            # 与这次有没有拿到数据无关，因此单独一张表、独立打标。
            conn.execute('''
                CREATE TABLE IF NOT EXISTS low_freq_sync (
                    code TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    period TEXT NOT NULL,
                    updated_at TEXT,
                    PRIMARY KEY (code, kind)
                )
            ''')

    def _get_sync_status(self, code: str) -> Dict[str, Optional[str]]:
        """获取同步状态"""
        cursor = self.conn.cursor()
        try:
            cursor.execute("SELECT last_daily_sync, last_finance_sync FROM meta.sync_status WHERE code = ?", (code,))
            row = cursor.fetchone()
            if row:
                return {'daily': row[0], 'finance': row[1]}
        except:
            pass
        return {'daily': None, 'finance': None}

    def _get_stock_ipo_year(self, code: str) -> Optional[int]:
        """从缓存获取股票上市年份"""
        cursor = self.conn.cursor()
        try:
            cursor.execute("SELECT ipoDate FROM meta.stock_basic WHERE code = ?", (code,))
            row = cursor.fetchone()
            if row and row[0]:
                return int(row[0][:4])
        except:
            pass
        return None

    def _get_stock_out_year(self, code: str) -> Optional[int]:
        """从缓存获取股票退市年份"""
        cursor = self.conn.cursor()
        try:
            cursor.execute("SELECT outDate FROM meta.stock_basic WHERE code = ?", (code,))
            row = cursor.fetchone()
            if row and row[0]:
                return int(row[0][:4])
        except:
            pass
        return None

    def _update_sync_status(self, code: str, sync_type: str, value: str):
        """更新同步状态"""
        cursor = self.conn.cursor()
        col = 'last_daily_sync' if sync_type == 'daily' else 'last_finance_sync'
        try:
            cursor.execute(f'''
                INSERT INTO meta.sync_status (code, {col}) VALUES (?, ?)
                ON CONFLICT(code) DO UPDATE SET {col} = excluded.{col}
            ''', (code, value))
            self.safe_commit()
        except Exception as e:
            print(f"  ⚠ 更新同步状态失败 ({code}): {e}")

    def get_low_freq_marker(self, code: str, kind: str) -> Optional[str]:
        """读某只股票某类低频数据的「已检查期间」（当前约定为 'YYYY-MM'）。

        读不到（没打过标 / 表还没建 / 库被锁）一律返回 None，也就是"该重跑" ——
        这个方向的失败只会多做一次请求，反过来则会漏掉一次本该做的刷新。
        """
        try:
            row = self.conn.execute(
                "SELECT period FROM meta.low_freq_sync WHERE code = ? AND kind = ?",
                (code, kind)).fetchone()
            return row[0] if row else None
        except Exception:
            return None

    def set_low_freq_marker(self, code: str, kind: str, period: str):
        """打上「本期已检查」标记。

        调用方负责只在**这次确实检查过了**时调用：请求正常返回（哪怕数据是空的、
        因为已退市而结构性缺失）就打标；抛异常（网络错 / 配额超限）则不打标，
        留给下一次运行重试。
        """
        try:
            self.conn.execute(
                "INSERT INTO meta.low_freq_sync (code, kind, period, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(code, kind) DO UPDATE SET period = excluded.period, "
                "updated_at = excluded.updated_at",
                (code, kind, period, datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
            self.safe_commit()
        except Exception as e:
            print(f"  ⚠ 更新低频标记失败 ({code}/{kind}): {e}")

    def _get_stock_basic_from_db(self) -> pd.DataFrame:
        """从元数据库获取股票列表"""
        try:
            # 检查是否有数据
            query = "SELECT code, code_name, ipoDate, outDate, type, status, update_time FROM meta.stock_basic"
            df = pd.read_sql_query(query, self.conn)
            return df
        except:
            return pd.DataFrame()

    def _save_stock_basic_to_db(self, df: pd.DataFrame):
        """将股票列表保存到元数据库（仅保存 type=1 的普通股票）"""
        if df.empty: return
        # 过滤非股票证券（基金/债券/指数等），避免误存
        if 'type' in df.columns:
            before = len(df)
            df = df[df['type'] == '1'].copy()
            removed = before - len(df)
            if removed > 0:
                print(f"  ℹ _save_stock_basic_to_db: 过滤 {removed} 条 type!=1 的非股票记录")
        if df.empty: return
        cursor = self.conn.cursor()
        now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # 准备数据，适配 Baostock 原始字段和我们需要的
        rows = []
        for _, row in df.iterrows():
            rows.append((
                row['code'], row.get('code_name', ''), row.get('ipoDate', ''), 
                row.get('outDate', ''), row.get('type', ''), row.get('status', ''),
                now_str
            ))
            
        sql = '''
            INSERT OR REPLACE INTO meta.stock_basic 
            (code, code_name, ipoDate, outDate, type, status, update_time)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        '''
        cursor.executemany(sql, rows)
        self.safe_commit()

    def _get_stock_industry_from_db(self, as_of: str = None) -> pd.DataFrame:
        """从元数据库获取股票行业信息。

        默认只返回**最新一期快照**（每只股票一行），与历史行为完全一致：
        现有调用方拿到 code→industry 映射后 drop_duplicates('code')，对单行无影响。

        ``as_of`` 传 YYYY-MM-DD 时返回 <= 该日的最近一期快照，用于 PIT 对齐；
        返回列不变，仍含 update_date，调用方据此判断实际数据日期。
        """
        try:
            if as_of:
                query = """
                    SELECT code, update_date, stock_name, industry, industry_classification
                    FROM meta.stock_industry
                    WHERE update_date <= ?
                      AND update_date = (SELECT MAX(update_date) FROM meta.stock_industry
                                         WHERE update_date <= ?)
                """
                df = pd.read_sql_query(query, self.conn, params=(as_of, as_of))
            else:
                query = """
                    SELECT code, update_date, stock_name, industry, industry_classification
                    FROM meta.stock_industry
                    WHERE update_date = (SELECT MAX(update_date) FROM meta.stock_industry)
                """
                df = pd.read_sql_query(query, self.conn)
            return df
        except Exception:
            return pd.DataFrame()

    def _save_stock_industry_to_db(self, df: pd.DataFrame):
        """将某一期行业快照保存到元数据库。

        复合主键 (code, update_date) 下 INSERT OR REPLACE 只覆盖同一期的同一只股票，
        不会抹掉其它季度历史。写入方必须保证 df 内 update_date 单一且非空——
        混期写入会让「最新快照」的 MAX(update_date) 语义失效。
        """
        if df.empty: return
        if 'update_date' not in df.columns or df['update_date'].isna().any():
            raise ValueError('行业快照缺 update_date，拒绝写入（会破坏季频历史语义）')
        if df['update_date'].nunique() != 1:
            raise ValueError(f'一次写入只能包含一期快照，实际 {df["update_date"].nunique()} 期')
        cursor = self.conn.cursor()
        now_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        rows = []
        for _, row in df.iterrows():
            rows.append((
                row['code'], row.get('update_date', ''), row.get('stock_name', ''),
                row.get('industry', ''), row.get('industry_classification', ''),
                now_str
            ))

        sql = '''
            INSERT OR REPLACE INTO meta.stock_industry 
            (code, update_date, stock_name, industry, industry_classification, update_time)
            VALUES (?, ?, ?, ?, ?, ?)
        '''
        cursor.executemany(sql, rows)
        self.safe_commit()
