"""国务院节假日通知解析的单测：用内联样本，不访问 gov.cn / baostock。"""
import importlib.util
import sys
import types
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_module():
    spec = importlib.util.spec_from_file_location(
        'holiday_calendar_test', PROJECT_ROOT / 'core' / 'data' / 'holiday_calendar.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 2027 通知正文样本（gov.cn 实际结构：条目名与日期分行）
NOTICE_2027 = """国务院办公厅关于2027年部分节假日安排的通知
经国务院批准，现将2027年元旦、春节、清明节、劳动节、端午节、中秋节和国庆节放假调休日期的具体安排通知如下。
一、元旦：
1月1日（周五）至3日（周日）放假，共3天。
二、春节：
2月5日（农历除夕、周五）至13日（农历正月初八、周六）放假调休，共9天。1月31日（周日）、2月14日（周日）上班。
三、清明节：
4月3日（周六）至5日（周一）放假，共3天。
四、劳动节：
5月1日（周六）至5日（周三）放假调休，共5天。5月8日（周六）上班。
五、端午节：
6月9日（周三）放假，共1天。
六、中秋节：
9月15日（周三）放假，共1天。
七、国庆节：
10月1日（周五）至7日（周四）放假调休，共7天。9月26日（周日）、10月9日（周六）上班。
鼓励单位和个人结合落实带薪年休假等制度，实际形成较长假期。
"""

# 条目与日期同行 + 跨月区间的样本
NOTICE_INLINE_CROSSMONTH = """一、元旦：12月30日（周三）至1月1日（周五）放假，共3天。
二、春节：2月10日（周二）至17日（周二）放假调休，共8天。2月4日（周三）上班。
三、清明节：4月4日（周五）至6日（周日）放假，共3天。
四、劳动节：5月1日（周五）至5日（周二）放假调休，共5天。
五、端午节：6月19日（周五）放假，共1天。
六、中秋节：9月25日（周五）放假，共1天。
七、国庆节：10月1日（周三）至8日（周三）放假调休，共8天。
"""


class ParseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()

    def test_parse_govcn_multiline_notice(self):
        ranges = self.module.parse_holiday_ranges(NOTICE_2027, 2027)
        self.assertEqual(len(ranges), 7)
        self.assertIn((date(2027, 1, 1), date(2027, 1, 3)), ranges)
        self.assertIn((date(2027, 2, 5), date(2027, 2, 13)), ranges)
        self.assertIn((date(2027, 10, 1), date(2027, 10, 7)), ranges)
        # 单日条目起止相同
        self.assertIn((date(2027, 6, 9), date(2027, 6, 9)), ranges)

    def test_parse_inline_and_cross_month(self):
        ranges = self.module.parse_holiday_ranges(NOTICE_INLINE_CROSSMONTH, 2027)
        self.assertEqual(len(ranges), 7)
        # 12月30日 → 次年1月1日：跨年顺延
        self.assertIn((date(2027, 12, 30), date(2028, 1, 1)), ranges)

    def test_too_few_entries_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, '解析不足'):
            self.module.parse_holiday_ranges('一、元旦：1月1日放假。\n', 2027)

    def test_unparseable_entry_fails_closed(self):
        text = '\n'.join([
            f'{c}、节{i}：放假安排另行通知。' for i, c in enumerate('一二三四五六七', 1)
        ])
        with self.assertRaisesRegex(RuntimeError, '解析失败'):
            self.module.parse_holiday_ranges(text, 2027)


class DeriveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()

    def test_weekday_minus_holidays(self):
        ranges = [
            (date(2027, 1, 1), date(2027, 1, 3)),
            (date(2027, 2, 5), date(2027, 2, 13)),
        ]
        days = set(self.module.derive_trading_days(ranges, 2027))
        self.assertNotIn('2027-01-01', days)     # 元旦
        self.assertNotIn('2027-02-08', days)     # 春节
        self.assertIn('2027-01-04', days)        # 普通周一
        self.assertIn('2027-02-15', days)        # 节后周一
        self.assertNotIn('2027-01-02', days)     # 周六
        self.assertNotIn('2027-01-03', days)     # 周日

    def test_makeup_weekend_is_not_trading_day(self):
        # 国务院调休上班的周末，A股仍休市：区间外也不应被加进来
        days = set(self.module.derive_trading_days([], 2027))
        self.assertNotIn('2027-09-26', days)     # 调休上班周日
        self.assertNotIn('2027-10-09', days)     # 调休上班周六

    def test_too_few_trading_days_fails_closed(self):
        ranges = [(date(2027, 1, 1), date(2027, 12, 31))]
        with self.assertRaisesRegex(RuntimeError, '拒绝采用'):
            self.module.derive_trading_days(ranges, 2027)


class SearchAndFetchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_module()

    def test_find_notice_url_from_search_api(self):
        payload = {'searchVO': {'catMap': {'gongwen': {'listVO': [
            {'title': '国务院办公厅关于<em>2027</em>年部分节假日安排的通知',
             'url': 'https://example.gov/2027.htm'},
        ]}}}}
        with patch.object(self.module, '_http_get', return_value=__import__('json').dumps(payload)):
            url = self.module.find_notice_url(2027)
        self.assertEqual(url, 'https://example.gov/2027.htm')

    def test_find_notice_url_ignores_wrong_year(self):
        payload = {'searchVO': {'catMap': {'gongwen': {'listVO': [
            {'title': '关于2026年部分节假日安排的通知', 'url': 'https://example.gov/2026.htm'},
        ]}}}}
        with patch.object(self.module, '_http_get', return_value=__import__('json').dumps(payload)):
            with self.assertRaisesRegex(RuntimeError, '未找到'):
                self.module.find_notice_url(2027)

    def test_generate_year_chains_all_steps(self):
        ranges = [(date(2027, 1, 1), date(2027, 1, 3))]
        with patch.object(self.module, 'find_notice_url', return_value='https://x'), \
                patch.object(self.module, 'fetch_notice_text', return_value=NOTICE_2027), \
                patch.object(self.module, 'parse_holiday_ranges', return_value=ranges):
            result = self.module.generate_year_from_notice(2027)
        self.assertEqual(result['year'], 2027)
        self.assertEqual(result['holiday_ranges'], [['2027-01-01', '2027-01-03']])
        self.assertIn('2027-01-04', result['dates'])
        self.assertNotIn('2027-01-01', result['dates'])


if __name__ == '__main__':
    unittest.main()
