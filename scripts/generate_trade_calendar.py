"""生成独立交易日历文件，与行情库彻底解耦。

数据源：baostock query_trade_dates，覆盖到最新已公布年度（当前 2026-12-31）。
外推：尚未公布的年份按周一至周五补齐到 PROJECTION_YEARS 年后。外推日期只用于
      早上判断 required 日期；法定节假日当天的行情校验由 check_market_data_freshness
      兜底（休市日指数数据不会到位，自动 fail-closed）。

更新频率：**年频**。权威日历只在国务院公布次年放假安排后扩展，日频/季频拉取
都是重复同一份历史。本脚本挂在工作日 18:30 的 update_daily_data.py 末尾，
每天只做零成本的 needs_refresh() 门禁判断，实际联网生成一年一次（年初触发）。
手动直接运行本脚本仍为强制生成（覆盖当年权威区间）。

会话：baostock 查询统一走 BaostockFetcher._bs_login + _bs_query（跨进程会话锁
+ 配额护栏），不再自行裸调 bs.login()/logout()，避免与日更流程争抢会话。

输出：database/system_data/trade_calendar.json（运行时数据，不随代码入库）
"""
import json
import socket
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.baostock_config import SYSTEM_DATA_DIR

OUTPUT_PATH = Path(SYSTEM_DATA_DIR) / 'trade_calendar.json'
PROJECTION_YEARS = 4
# 年初权威数据未及时扩展时的重试间隔：避免 exact_through 年份持续落后导致
# 每天联网重拉（退化成日频）。正常年份拉一次后年份对齐，整年不再触发。
RETRY_INTERVAL_DAYS = 30


def needs_refresh(now=None, path=None) -> bool:
    """年频门禁：权威区间年份落后于当前年份时刷新；文件缺失/损坏同样刷新。

    只读本地 JSON，零网络成本，可每天调用。以 exact_through（baostock 权威
    末日）而非 projected_through（weekday 外推）为判据——后者永远是未来年份，
    不能反映权威数据是否更新。

    退避：若年份已落后但上次生成距今天数 < RETRY_INTERVAL_DAYS，说明刚尝试过
    而权威数据尚未扩展，本轮跳过，至多每月重试一次，不会退化为日频。
    """
    target = Path(path or OUTPUT_PATH)
    if not target.exists():
        return True
    try:
        payload = json.loads(target.read_text(encoding='utf-8'))
        if not isinstance(payload, dict):
            return True
        exact_through = payload.get('exact_through')
        if not isinstance(exact_through, str) or len(exact_through) < 4:
            return True
        now_dt = now or datetime.now()
        if int(exact_through[:4]) >= now_dt.year:
            return False
        generated_at = payload.get('generated_at')
        if isinstance(generated_at, str):
            try:
                generated_dt = datetime.fromisoformat(generated_at)
                if (now_dt - generated_dt).days < RETRY_INTERVAL_DAYS:
                    return False
            except ValueError:
                pass
        return True
    except (OSError, ValueError, TypeError, AttributeError):
        return True


def _session_login():
    """复用带跨进程锁的会话登录（幂等：已登录时直接返回 True）。"""
    from core.data.baostock_fetcher import BaostockFetcher
    return BaostockFetcher._bs_login()


def _session_logout():
    from core.data.baostock_fetcher import BaostockFetcher
    BaostockFetcher.logout()


def fetch_exact_days(today=None):
    """从 baostock 拉权威交易日历（只取 isTradingDay='1'）。调用方须已登录。"""
    from core.data.baostock_fetcher_methods import _bs_query

    today = today or date.today()
    socket.setdefaulttimeout(20)
    rs = _bs_query('query_trade_dates',
                   start_date='1990-01-01', end_date=f'{today.year}-12-31')
    if rs is None or not getattr(rs, 'data', None):
        raise RuntimeError('baostock 交易日历为空或查询失败')
    days = []
    for row in rs.data:
        if len(row) > 1 and str(row[1]).strip() == '1':
            day = str(row[0]).strip()[:10]
            if day:
                days.append(day)
    if not days:
        raise RuntimeError('baostock 交易日历为空')
    return sorted(set(days))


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


def _generate_year_notice(year):
    """尝试用国务院通知解析指定年份的 A股交易日；失败返回 None 由调用方降级。"""
    try:
        from core.data.holiday_calendar import generate_year_from_notice
        result = generate_year_from_notice(year)
        return result['dates'], result['source']
    except Exception as e:
        print(f'[警告] {year} 年国务院通知解析失败，将降级 weekday 外推: {e}')
        return None, None


def generate(today=None, output_path=None):
    """生成日历文件；调用方负责登录/注销会话。返回写入摘要。

    双源：
      - 历史年份（baostock 权威区间）→ query_trade_dates；
      - 当前年及以后 → 国务院办公厅通知解析（能识别法定节假日，且比 baostock
        同步早约 1~2 个月）；解析失败才退回 weekday 外推。
    """
    today = today or date.today()
    now = datetime.combine(today, datetime.now().time())
    exact = fetch_exact_days(today)  # baostock 权威历史（至 exact[-1]）
    exact_year = date.fromisoformat(exact[-1]).year
    through_year = today.year + PROJECTION_YEARS

    # baostock 权威区间之后的年份：逐个尝试国务院通知解析（一次网络请求/年）。
    # 权威区间内的年份直接用 baostock，不被通知解析覆盖（数据更可靠）。
    notice_days = {}
    for year in range(exact_year + 1, through_year + 1):
        days, _src = _generate_year_notice(year)
        if days:
            notice_days[year] = days

    projected = project_future_days(exact, through_year)
    days = set(exact) | set(projected)
    for year, ydays in notice_days.items():
        # 用通知解析的精确交易日替换该年份的 weekday 外推
        days = {d for d in days if not d.startswith(f'{year}-')} | set(ydays)

    notice_years = sorted(notice_days)
    days = sorted(days)
    payload = {
        'source': 'baostock query_trade_dates + 国务院办公厅通知解析'
                  if notice_years else 'baostock query_trade_dates',
        'generated_at': now.isoformat(timespec='seconds'),
        'exact_through': exact[-1],
        'projected_through': f'{through_year}-12-31',
        'notice_years': notice_years,
        'dates': days,
    }
    target = Path(output_path or OUTPUT_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    summary = (f'交易日历已写入 {target}: baostock 至 {exact[-1]}，'
               f'国务院通知解析年份={notice_years or "无"}，'
               f'外推至 {through_year}-12-31，合计 {len(days)} 天')
    print(summary)
    return summary


def refresh_if_needed(now=None, output_path=None):
    """日更流程入口：年频门禁 + 带锁会话。返回是否真正生成。

    门禁在登录之前判断，避免绝大多数日子里无谓占用 baostock 会话锁。
    异常向上抛，由调用方（日更流程）捕获，不影响已同步的行情数据。
    """
    if not needs_refresh(now=now, path=output_path):
        print('交易日历权威区间已是本年版本，跳过（年频门禁）。')
        return False
    if not _session_login():
        raise RuntimeError('baostock 登录失败，交易日历未更新')
    try:
        generate(today=(now.date() if now else None), output_path=output_path)
    finally:
        _session_logout()
    return True


def main():
    """手动运行：强制生成（重跑本脚本即可把外推区间换成权威日历）。"""
    if not _session_login():
        print('[ABORT] baostock 登录失败')
        return 1
    try:
        generate()
    finally:
        _session_logout()
    return 0


if __name__ == '__main__':
    sys.exit(main())
