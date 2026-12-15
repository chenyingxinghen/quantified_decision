"""从国务院办公厅节假日安排通知解析 A股交易日历。

数据源：gov.cn 政策文件库搜索 API → 通知正文。国务院一般在前一年 11 月
公布次年安排，比 baostock 的 query_trade_dates 同步早约 1~2 个月。

A股规则（与交易所休市安排一致，2026 年沪深交易所通知已核实）：
  - 交易日 = 周一至周五 且 不在国务院放假区间内；
  - **调休上班的周末不计入交易日**（A股周末休市，不跟随国务院调休上班）。
    例如 2026-01-04 周日国务院调休上班，但交易所明示为"周末休市"。

容错：网络/结构/解析异常一律抛 RuntimeError，由调用方决定降级；
本模块不返回"看起来对但实际残缺"的日历。
"""
import logging
import re
import time
from datetime import date, timedelta
from typing import Dict, List, Tuple

logger = logging.getLogger("HolidayCalendar")

GOV_SEARCH_API = 'https://sousuo.www.gov.cn/search-gov/data'
REQUEST_TIMEOUT = 20
USER_AGENT = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
              'AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36')

# 条目起始：一、元旦： / 二、春节： ...
# gov.cn 正文里条目名与日期常分成两行（"一、元旦：\n1月1日…放假"），
# 因此这里只匹配条目头，日期从后续若干行拼接后再解析。
_ITEM_RE = re.compile(r'^\s*([一二三四五六七八九十]+)、\s*([^\n：:]{2,10})\s*[：:]\s*(.*)$')
# 起止日期须相邻出现，中间只允许间隔一个括号注释（周X / 农历…）与"至"。
# 严格结构：起始 月日 [括号] [至 [月]日 [括号]] …放假
# 结束日两种写法：跨月 "至12月3日" / 同月 "至3日"（只一个数字 = 日）
_SPAN_RE = re.compile(
    r'(\d{1,2})月(\d{1,2})日'                   # 起始月日
    r'(?:[（(][^）)]{1,20}[）)])?'              # 可选括号（周X / 农历…）
    r'(?:至\s*(?:(\d{1,2})月)?(\d{1,2})日'      # 结束：可选月 + 日
    r'(?:[（(][^）)]{1,20}[）)])?)?'            # 结束括号
)


def _http_get(url: str, params: dict = None) -> str:
    import requests
    resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT,
                        headers={'User-Agent': USER_AGENT})
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or resp.encoding or 'utf-8'
    return resp.text


def find_notice_url(year: int) -> str:
    """按标题在 gov.cn 政策文件库搜索次年节假日安排通知的 URL。"""
    import json
    text = _http_get(GOV_SEARCH_API, params={
        't': 'zhengcelibrary',
        'q': f'{year}年部分节假日安排',
        'p': 0, 'n': 10, 'sort': 'score', 'searchfield': 'title',
    })
    try:
        payload = json.loads(text)
        groups = payload['searchVO']['catMap']
        candidates = []
        for group in groups.values():
            if isinstance(group, dict):
                candidates.extend(group.get('listVO') or [])
        for item in candidates:
            title = re.sub(r'<[^>]+>', '', str(item.get('title', '')))
            if f'{year}年部分节假日安排' in title and item.get('url'):
                return str(item['url'])
    except (ValueError, KeyError, TypeError) as e:
        raise RuntimeError(f'国务院通知搜索结果解析失败: {e}') from e
    raise RuntimeError(f'未找到 {year} 年国务院节假日安排通知')


def fetch_notice_text(url: str) -> str:
    """抓取通知正文，去掉 HTML 标签，保留条目文字。"""
    from bs4 import BeautifulSoup
    html = _http_get(url)
    soup = BeautifulSoup(html, 'html.parser')
    # 正文通常在 div.pages_content / div.TRS_Editor 内；兜底取全文
    body = None
    for selector in ('div.pages_content', 'div.TRS_Editor', 'div#UCAP-CONTENT', 'div.content'):
        node = soup.select_one(selector)
        if node and len(node.get_text(strip=True)) > 200:
            body = node
            break
    text = (body or soup).get_text('\n', strip=True)
    text = text.replace('\u3000', ' ').replace('\xa0', ' ')
    if '放假' not in text:
        raise RuntimeError('通知正文未找到放假安排内容')
    return text


def parse_holiday_ranges(text: str, year: int) -> List[Tuple[date, date]]:
    """解析各条放假区间，返回 [(起, 止), ...]（含首尾，含周末）。"""
    lines = text.splitlines()
    # 先把每条"一、元旦："及其后续行合并成独立条目文本（ gov.cn 常换行）
    entries = []
    for idx, line in enumerate(lines):
        m = _ITEM_RE.match(line)
        if not m:
            continue
        combined = m.group(3) or ''
        for follow in lines[idx + 1:]:
            if _ITEM_RE.match(follow) or '放假安排' in follow or '鼓励单位' in follow:
                break
            combined += follow.strip()
            if '放假' in combined:
                break
        entries.append((m.group(2), combined))

    ranges = []
    for name, body in entries:
        if '放假' not in body:
            raise RuntimeError(f'节假日条目[{name}]未找到放假安排: {body[:80]}')
        # 只取"放假"之前的片段，避免把"上班"日当区间
        segment = body.split('放假', 1)[0] + '放假'
        span = _SPAN_RE.search(segment)
        if not span or '放假' not in segment:
            raise RuntimeError(f'节假日条目[{name}]解析失败: {body[:80]}')
        sm, sd, em, ed = span.groups()
        start = date(year, int(sm), int(sd))
        if em is None and ed is None:
            end = start
        else:
            end_month = int(em) if em is not None else int(sm)
            end = date(year, end_month, int(ed))
            # 跨年区间（12月末→次年1月）：结束年份顺延
            if end < start:
                end = date(year + 1, end_month, int(ed))
        if end < start:
            raise RuntimeError(f'节假日区间起止倒置: {body[:80]}')
        ranges.append((start, end))
    if len(ranges) < 5:
        raise RuntimeError(f'节假日条目解析不足（{len(ranges)} 条），拒绝采用')
    return sorted(ranges)


def derive_trading_days(ranges: List[Tuple[date, date]], year: int) -> List[str]:
    """由放假区间推导 A股交易日：工作日且不在假期区间内。调休周末不加。"""
    holiday_days = set()
    for start, end in ranges:
        cur = start
        while cur <= end:
            holiday_days.add(cur)
            cur += timedelta(days=1)
    trading = []
    cur = date(year, 1, 1)
    end = date(year, 12, 31)
    while cur <= end:
        if cur.weekday() < 5 and cur not in holiday_days:
            trading.append(cur.isoformat())
        cur += timedelta(days=1)
    if len(trading) < 200:
        raise RuntimeError(f'推导的 {year} 年交易日仅 {len(trading)} 天，拒绝采用')
    return trading


def generate_year_from_notice(year: int) -> Dict:
    """完整链路：搜索 → 抓取 → 解析 → 推导，返回带来源标注的日历 payload。"""
    url = find_notice_url(year)
    text = fetch_notice_text(url)
    ranges = parse_holiday_ranges(text, year)
    days = derive_trading_days(ranges, year)
    return {
        'source': f'国务院办公厅通知解析 ({url})',
        'year': year,
        'holiday_ranges': [[s.isoformat(), e.isoformat()] for s, e in ranges],
        'dates': days,
    }
