"""生成独立交易日历文件，与行情库彻底解耦。

数据源：baostock query_trade_dates，覆盖到最新已公布年度（当前 2026-12-31）。
外推：尚未公布的年份按周一至周五补齐到 PROJECTION_YEARS 年后。外推日期只用于
      早上判断 required 日期；法定节假日当天的行情校验由 check_market_data_freshness
      兜底（休市日指数数据不会到位，自动 fail-closed）。

国务院公布次年放假安排后重跑本脚本，即可把外推区间替换为精确日历。
输出：database/system_data/trade_calendar.json
"""
import json
import socket
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import baostock as bs

from config.baostock_config import SYSTEM_DATA_DIR

OUTPUT_PATH = Path(SYSTEM_DATA_DIR) / 'trade_calendar.json'
PROJECTION_YEARS = 4


def fetch_exact_days():
    """从 baostock 拉取权威交易日历（只取 is_trading_day='1'）。"""
    socket.setdefaulttimeout(20)
    login = bs.login()
    if login.error_code != '0':
        raise RuntimeError(f'baostock 登录失败: {login.error_msg}')
    try:
        rs = bs.query_trade_dates(
            start_date='1990-01-01', end_date=f'{date.today().year}-12-31')
        if rs.error_code != '0':
            raise RuntimeError(f'baostock 查询交易日历失败: {rs.error_msg}')
        days = []
        while rs.next():
            row = rs.get_row_data()
            if row[1] == '1':
                days.append(row[0])
        if not days:
            raise RuntimeError('baostock 交易日历为空')
        return sorted(set(days))
    finally:
        bs.logout()


def project_future_days(exact_days, through_year):
    """外推未来年份的交易日：周一至周五，排除精确日历已覆盖的日期。"""
    exact = set(exact_days)
    current = date.fromisoformat(exact_days[-1]) + timedelta(days=1)
    end = date(through_year, 12, 31)
    projected = []
    while current <= end:
        if current.weekday() < 5 and current.isoformat() not in exact:
            projected.append(current.isoformat())
        current += timedelta(days=1)
    return projected


def main():
    exact = fetch_exact_days()
    through_year = date.today().year + PROJECTION_YEARS
    projected = project_future_days(exact, through_year)
    days = sorted(set(exact) | set(projected))
    payload = {
        'source': 'baostock query_trade_dates',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'exact_through': exact[-1],
        'projected_through': f'{through_year}-12-31',
        'dates': days,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'交易日历已写入 {OUTPUT_PATH}: '
          f'精确 {len(exact)} 天（至 {exact[-1]}），'
          f'外推 {len(projected)} 天（至 {through_year}-12-31），合计 {len(days)} 天')


if __name__ == '__main__':
    main()
