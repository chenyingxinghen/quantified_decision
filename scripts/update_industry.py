#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""行业分类快照：季频落库 + 历史回填。

2026-12-02 重写。原实现只在 update_date 列写当天日期、按 code 覆盖全表，
导致库里永远只有单日快照（实测停在 2026-03-23）。baostock 的
query_stock_industry(date=...) 实测支持历史回溯（2015 年可取，返回请求日或
之前最近一期），因此改为按季末日期抓取、保留 update_date 维度。

表结构：stock_industry 主键 (code, update_date)，一期一股票一行。
读取方 _get_stock_industry_from_db() 默认只取 MAX(update_date) 快照，行为不变。

用法::

    python scripts/update_industry.py                     # 增量：补齐缺失的季末快照
    python scripts/update_industry.py --from 2015         # 全量回填 2015 年起
    python scripts/update_industry.py --date 2026-09-30   # 只抓指定日期（最近一期）
    python scripts/update_industry.py --status            # 只看已有覆盖，不联网

纪律（沿用 update_daily_data.py）：
  1. 探针先行：空返回 = 登录/接口异常，立即中止，不写进度；
  2. 字段名硬校验：缺列直接报错；
  3. 幂等可重跑：INSERT OR REPLACE + 复合主键，重跑不产生重复行；
  4. 网络重试：单次失败重试 3 次，仍失败则跳过该季度并记录（不中断整批）。
"""
import sys
import os
import argparse
import socket
import time
from datetime import date

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

from config.baostock_config import META_DB_PATH, BAOSTOCK_SOCKET_TIMEOUT
from core.data.baostock_fetcher import BaostockFetcher
from core.data.baostock_fetcher_methods import fetch_stock_industry

REQUIRED_COLUMNS = {'update_date', 'code', 'stock_name', 'industry', 'industry_classification'}


def quarter_end_dates(start_year: int, end_year: int):
    """生成季末日期列表（YYYY-MM-DD），从 start_year 的 Q1 到 end_year 的 Q4。"""
    out = []
    for y in range(start_year, end_year + 1):
        for m, d in ((3, 31), (6, 30), (9, 30), (12, 31)):
            out.append(f'{y:04d}-{m:02d}-{d:02d}')
    return out


def existing_dates():
    import sqlite3
    with sqlite3.connect(META_DB_PATH) as conn:
        rows = conn.execute(
            'SELECT update_date, COUNT(*) FROM stock_industry GROUP BY update_date ORDER BY update_date'
        ).fetchall()
    return {r[0]: r[1] for r in rows}


def fetch_one(date_str: str, retries: int = 3) -> pd.DataFrame:
    """抓一期全市场行业快照，带重试。返回空 DataFrame 表示彻底失败。"""
    for attempt in range(1, retries + 1):
        try:
            df = fetch_stock_industry(date=date_str)
            if df.empty:
                print(f'  [{date_str}] 尝试 {attempt}: 空返回', flush=True)
                time.sleep(2 * attempt)
                continue
            missing = REQUIRED_COLUMNS - set(df.columns)
            if missing:
                raise RuntimeError(f'字段缺失 {sorted(missing)}，实际列 {list(df.columns)}')
            return df
        except Exception as e:
            print(f'  [{date_str}] 尝试 {attempt}: {type(e).__name__}: {e}', flush=True)
            time.sleep(2 * attempt)
    return pd.DataFrame()


def save_one(fetcher: BaostockFetcher, df: pd.DataFrame, date_str: str) -> int:
    """落库一期快照。返回新增行数。

    baostock 返回的 update_date 可能是请求日之前最近一期，以实际返回值为准——
    同一期重复抓会得到相同 update_date，INSERT OR REPLACE 幂等。
    """
    if df.empty:
        return 0
    actual = df['update_date'].astype(str).str[:10].unique()
    if len(actual) != 1:
        raise RuntimeError(f'{date_str} 返回多个 update_date: {actual[:10]}')
    before = fetcher.conn.execute(
        'SELECT COUNT(*) FROM meta.stock_industry WHERE update_date=?', (actual[0],)
    ).fetchone()[0]
    fetcher._save_stock_industry_to_db(df)
    after = fetcher.conn.execute(
        'SELECT COUNT(*) FROM meta.stock_industry WHERE update_date=?', (actual[0],)
    ).fetchone()[0]
    return after - before


def main(argv=None) -> int:
    """argv=None 时解析 sys.argv；被 update_daily_data.py 调用时传 [] 走默认增量。"""
    ap = argparse.ArgumentParser(description='行业分类快照季频落库')
    ap.add_argument('--from', dest='from_year', type=int, default=2007,
                    help='回填起始年（默认 2007，baostock 行业历史实测最早可到 2007-12-31）')
    ap.add_argument('--date', type=str, help='只抓指定日期 YYYY-MM-DD')
    ap.add_argument('--status', action='store_true', help='只显示已有覆盖，不联网')
    ap.add_argument('--force', action='store_true', help='已存在的季度也重新抓取')
    args = ap.parse_args(argv if argv is not None else None)

    have = existing_dates()
    if args.status:
        print(f'stock_industry 已有 {len(have)} 期快照：')
        for d, n in have.items():
            print(f'  {d}: {n} 只')
        return 0

    if args.date:
        targets = [args.date]
    else:
        targets = quarter_end_dates(args.from_year, date.today().year)
        targets = [d for d in targets if d <= date.today().isoformat()]
        if not args.force:
            # baostock 返回的是请求日或之前最近一期快照日，通常比季末早 1~5 天
            # （实测 47 期里仅 4 期正好落在季末当天）。因此不能用季末日期精确匹配，
            # 否则每次增量都会把已有季度误判为缺失、白白重抓一遍。
            from datetime import timedelta
            def covered(target):
                t = date.fromisoformat(target)
                return any(abs((date.fromisoformat(h) - t).days) <= 10 for h in have)
            skip = [d for d in targets if covered(d)]
            targets = [d for d in targets if not covered(d)]
            if skip:
                print(f'已有 {len(skip)} 期（±10 天容差），跳过（--force 可重刷）')

    if not targets:
        print('没有需要抓取的季度')
        return 0

    socket.setdefaulttimeout(BAOSTOCK_SOCKET_TIMEOUT)
    if not BaostockFetcher._bs_login():
        print('[ABORT] baostock 登录失败')
        return 1

    fetcher = BaostockFetcher()
    ok = failed = added = 0
    try:
        for i, d in enumerate(targets, 1):
            print(f'[{i}/{len(targets)}] {d}', flush=True)
            df = fetch_one(d)
            if df.empty:
                print(f'  ✗ {d} 抓取失败', flush=True)
                failed += 1
                continue
            try:
                n = save_one(fetcher, df, d)
            except Exception as e:
                print(f'  ✗ {d} 落库失败: {e}', flush=True)
                failed += 1
                continue
            actual = df['update_date'].iloc[0]
            print(f'  ✓ 快照日 {actual}，{len(df)} 只，新增 {n} 行', flush=True)
            ok += 1
            added += n
            time.sleep(0.5)  # 温和限速，避免触发上游限流
    finally:
        fetcher.close()
        BaostockFetcher.logout()

    print(f'\n完成：成功 {ok} 期，失败 {failed} 期，新增 {added} 行')
    return 0 if failed == 0 else 2


if __name__ == '__main__':
    sys.exit(main())
