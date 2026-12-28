"""回归测试：委托结果未确认时禁止重复卖出。

事故背景（2026-11-12 14:50-14:55，688557）：
第一次卖出委托其实已经提交，但弹窗识别失败 / 未读到合同编号，旧实现把
「结果未确认」当成「可重试失败」，同一笔 x1300 卖单被 GUI 提交 6 次，
后续每次都被券商以「输入数量超出最大可卖数量(0股)」拒绝。

本测试锁定以下不变量：
  1. 异常、伪 success、超时、未知回执绝不触发第二次下单；
  2. SUCCESS / UNKNOWN 永久阻断跨调度周期重卖；明确提交前失败
     （FAILED / SKIPPED）只在尾盘窗口内有限次重试；
  3. 拒绝类弹窗必须关闭并回传原文；
  4. 弹窗循环结束不得无条件返回 success；
  5. 提交只允许点一次，绝不补发 {ENTER}。
"""

import importlib.util
import logging
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, PropertyMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeElement:
    def __init__(self, text, cls="Static"):
        self._text = text
        self._cls = cls

    def window_text(self):
        return self._text

    def class_name(self):
        return self._cls


class _FakeTopWindow:
    """同时扮演 app.top_window() 和窗口本身，避免真实 GUI。"""

    def __init__(self, texts, title="提示信息"):
        self._texts = texts
        self._title = title

    def top_window(self):
        return self

    def descendants(self):
        return [_FakeElement(t) for t in self._texts]

    def window_text(self):
        return self._title

    def child_window(self, **kwargs):
        return Mock()

    def type_keys(self, *args, **kwargs):
        pass


class NoDuplicateSellTests(unittest.TestCase):
    @staticmethod
    def _load_with_stub(path, name, stub_name, stub_module):
        """只替换 sys.modules 里的单个键。

        不能用 patch.dict(sys.modules, ...)：它退出时会把整个 sys.modules 回滚到
        快照，把 with 块内新导入的 numpy/pandas 一并移除，之后再 import 会触发
        numpy C 扩展的 "cannot load module more than once per process"。
        """
        sentinel = object()
        old = sys.modules.get(stub_name, sentinel)
        sys.modules[stub_name] = stub_module
        try:
            with patch('logging.FileHandler', return_value=logging.NullHandler()), \
                    patch('logging.basicConfig'):
                return load_module(path, name)
        finally:
            if old is sentinel:
                del sys.modules[stub_name]
            else:
                sys.modules[stub_name] = old

    @classmethod
    def setUpClass(cls):
        # execution_controller 只需要一个 trader_interface 的占位，避免拉起 GUI 依赖。
        stub_trader = types.ModuleType('core.automation.trader_interface')
        stub_trader.AutoTrader = Mock
        cls.ec = cls._load_with_stub(
            PROJECT_ROOT / 'core' / 'automation' / 'execution_controller.py',
            'ec_no_duplicate_sell',
            'core.automation.trader_interface', stub_trader,
        )
        cls.ep = load_module(
            PROJECT_ROOT / 'core' / 'automation' / 'easytrader_patch.py',
            'ep_no_duplicate_sell',
        )
        # trader_interface 复用上面加载的补丁模块，避免重复 import 出第二份类。
        cls.ti = cls._load_with_stub(
            PROJECT_ROOT / 'core' / 'automation' / 'trader_interface.py',
            'ti_no_duplicate_sell',
            'core.automation.easytrader_patch', cls.ep,
        )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patcher = patch.object(self.ec, 'SYSTEM_DATA_DIR', str(self.root))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.trader = Mock()
        self.controller = self.ec.ExecutionController(self.trader)
        self.controller._save_tracking = Mock()

    # ---------- 1. 重试策略 ----------

    def _run_retry(self, action, **kwargs):
        return self.controller._execute_with_retry(action, **kwargs)

    def test_exception_never_resends(self):
        """第一次提交后读弹窗抛异常：委托可能已发出，绝不重发。"""
        action = Mock(side_effect=RuntimeError("Could not find 'Dialog' in dict_keys([...])"))
        report = self._run_retry(action)
        self.assertEqual(action.call_count, 1)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.UNKNOWN)
        self.assertTrue(report["needs_manual_check"])

    def test_fake_success_never_resends(self):
        """父类无条件返回的 {'message':'success'} 不是回执，不能当成功也不能重试。"""
        action = Mock(return_value={"status": "error", "message": "success"})
        report = self._run_retry(action)
        self.assertEqual(action.call_count, 1)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.UNKNOWN)

    def test_timeout_never_resends(self):
        """旧实现把「超时/未响应」列入 retry_keywords，这里必须收敛。"""
        action = Mock(return_value={"status": "error", "message": "下单超时，请重试"})
        report = self._run_retry(action)
        self.assertEqual(action.call_count, 1)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.UNKNOWN)

    def test_unknown_confirmation_never_resends(self):
        action = Mock(return_value={"status": "unknown", "message": "unknown_no_confirmation"})
        report = self._run_retry(action)
        self.assertEqual(action.call_count, 1)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.UNKNOWN)

    def test_gui_dialog_read_error_never_resends(self):
        """事故原始文本：弹窗读取异常被 trader_interface 包装成 error 后也不能重发。"""
        msg = "Could not find 'Dialog' in 'dict_keys([...])'"
        action = Mock(return_value={"status": "error", "message": msg})
        report = self._run_retry(action)
        self.assertEqual(action.call_count, 1)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.UNKNOWN)

    def test_max_sell_rejection_is_skipped(self):
        """券商明确报「最大可卖数量(0股)」= 没发出委托，直接 SKIPPED，不重试。"""
        msg = "输入数量超出最大可卖数量(0股) 否(&N) 提示信息"
        action = Mock(return_value={"status": "error", "message": msg})
        report = self._run_retry(action)
        self.assertEqual(action.call_count, 1)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.SKIPPED)

    def test_price_limit_still_adjusts_and_retries(self):
        """提交前被券商明确拒绝（价格越界）仍允许改价重试。"""
        action = Mock(side_effect=[
            {"status": "error", "message": "超过涨跌限制。9.21-7.53。"},
            {"entrust_no": "6360076387", "message": "success"},
        ])
        adjust = Mock(return_value=True)
        report = self._run_retry(action, price_adjust_callback=adjust, retry_delay=0)
        self.assertEqual(action.call_count, 2)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.SUCCESS)
        adjust.assert_called_once_with(7.53, 9.21)

    def test_captcha_can_still_retry(self):
        """验证码读不到 = 委托不可能发出，保留重试能力。"""
        action = Mock(side_effect=[
            {"status": "error", "message": "验证码识别失败"},
            {"entrust_no": "6360082229"},
        ])
        report = self._run_retry(action, retry_delay=0)
        self.assertEqual(action.call_count, 2)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.SUCCESS)

    def test_explicit_entrust_no_succeeds(self):
        action = Mock(return_value={"entrust_no": "6360073856", "message": "success"})
        report = self._run_retry(action)
        self.assertEqual(action.call_count, 1)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.SUCCESS)

    # ---------- 2. 卖出幂等 ----------

    def _prime_sell_controller(self):
        pos = {'证券代码': '688557', '当前价': 16.17, '可用余额': 1300}
        self.controller.sync_positions = Mock(return_value=[pos])
        self.controller.tracking_data["positions"]["688557"] = {
            'entry_date': '2026-11-02', 'entry_price': 16.955,
        }
        self.controller._do_sell_robust = Mock(
            return_value=(False, self.ec.OperationStatus.UNKNOWN)
        )
        for name, value in (
            ('evaluate_exit', types.SimpleNamespace(should_exit=True, reason='time_stop')),
        ):
            p = patch.object(self.ec, name, Mock(return_value=value))
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(self.ec, '_get_trading_days_count', Mock(return_value=8))
        p.start()
        self.addCleanup(p.stop)

    def test_execute_sells_skips_success_and_unknown(self):
        """SUCCESS / UNKNOWN 阻断下一分钟尾盘 job，绝不能重发。"""
        self._prime_sell_controller()
        for status in (self.ec.OperationStatus.SUCCESS, self.ec.OperationStatus.UNKNOWN):
            with self.subTest(status=status.value):
                self.controller.tracking_data["processed_today"] = {"sell_688557": status.value}
                self.controller.tracking_data["sell_retry_counts"] = {}
                self.controller._do_sell_robust.reset_mock()
                self.controller.execute_sells()
                self.controller._do_sell_robust.assert_not_called()

    def test_failed_sell_retries_within_sell_window_then_succeeds(self):
        """12-28 300800 场景：桌面瞬时不可交互失败后，后续周期应重试并成功。"""
        self._prime_sell_controller()
        self.controller._do_sell_robust = Mock(side_effect=[
            (False, self.ec.OperationStatus.FAILED),
            (True, self.ec.OperationStatus.SUCCESS),
        ])
        self.controller.execute_sells()
        self.assertEqual(self.controller._do_sell_robust.call_count, 1)
        self.assertEqual(
            self.controller.tracking_data["processed_today"]["sell_688557"],
            self.ec.OperationStatus.FAILED.value,
        )
        self.assertEqual(self.controller.tracking_data["sell_retry_counts"]["688557"], 1)

        self.controller.execute_sells()
        self.assertEqual(self.controller._do_sell_robust.call_count, 2)
        self.assertEqual(
            self.controller.tracking_data["processed_today"]["sell_688557"],
            self.ec.OperationStatus.SUCCESS.value,
        )
        self.assertIsNone(self.controller.tracking_data["sell_retry_counts"].get("688557"))
        self.assertNotIn('688557', self.controller.tracking_data["positions"])

        # 成功后第三轮不得再发单
        self.controller.execute_sells()
        self.assertEqual(self.controller._do_sell_robust.call_count, 2)

    def test_failed_sell_retry_is_bounded(self):
        """连续明确失败时最多尝试 SELL_RETRY_MAX_ATTEMPTS 次，避免窗口内空转。"""
        self._prime_sell_controller()
        self.controller._do_sell_robust = Mock(
            return_value=(False, self.ec.OperationStatus.FAILED)
        )
        limit = self.ec.SELL_RETRY_MAX_ATTEMPTS
        for _ in range(limit + 2):
            self.controller.execute_sells()
        self.assertEqual(self.controller._do_sell_robust.call_count, limit)
        self.assertEqual(
            self.controller.tracking_data["sell_retry_counts"]["688557"], limit
        )

    def test_skipped_sell_can_retry(self):
        """SKIPPED（明确拒绝/可卖数量为 0）同样允许后续周期重试。"""
        self._prime_sell_controller()
        self.controller._do_sell_robust = Mock(side_effect=[
            (False, self.ec.OperationStatus.SKIPPED),
            (True, self.ec.OperationStatus.SUCCESS),
        ])
        self.controller.execute_sells()
        self.controller.execute_sells()
        self.assertEqual(self.controller._do_sell_robust.call_count, 2)

    def test_unknown_after_failed_retry_permanently_blocks(self):
        """重试一旦落入 UNKNOWN（结果未确认），立即转为不可逆终态，禁止再发。"""
        self._prime_sell_controller()
        self.controller._do_sell_robust = Mock(side_effect=[
            (False, self.ec.OperationStatus.FAILED),
            (False, self.ec.OperationStatus.UNKNOWN),
        ])
        self.controller.execute_sells()
        self.controller.execute_sells()
        self.controller.execute_sells()
        self.assertEqual(self.controller._do_sell_robust.call_count, 2)
        self.assertEqual(
            self.controller.tracking_data["processed_today"]["sell_688557"],
            self.ec.OperationStatus.UNKNOWN.value,
        )
        self.assertIn('688557', self.controller.tracking_data["positions"])

    def test_execute_sells_persists_unknown_and_keeps_position(self):
        """结果未确认也要落盘，且不能删本地持仓元数据。"""
        self._prime_sell_controller()
        self.controller.execute_sells()
        self.assertEqual(
            self.controller.tracking_data["processed_today"]["sell_688557"],
            self.ec.OperationStatus.UNKNOWN.value,
        )
        self.assertIn('688557', self.controller.tracking_data["positions"])
        self.controller._save_tracking.assert_called_once()

    def test_first_submit_unknown_then_next_scheduled_run_is_noop(self):
        """端到端复现事故：第一次委托未确认后，下一分钟尾盘 job 必须 no-op。"""
        self._prime_sell_controller()
        self.controller.execute_sells()          # 14:50：第一次提交，回执未确认
        self.assertEqual(self.controller._do_sell_robust.call_count, 1)
        self.controller.execute_sells()          # 14:51：cron 再次触发
        self.assertEqual(self.controller._do_sell_robust.call_count, 1)
        self.assertEqual(
            self.controller.tracking_data["processed_today"]["sell_688557"],
            self.ec.OperationStatus.UNKNOWN.value,
        )

    def test_execute_sells_success_removes_position(self):
        self._prime_sell_controller()
        self.controller._do_sell_robust = Mock(
            return_value=(True, self.ec.OperationStatus.SUCCESS)
        )
        self.controller.execute_sells()
        self.assertEqual(
            self.controller.tracking_data["processed_today"]["sell_688557"],
            self.ec.OperationStatus.SUCCESS.value,
        )
        self.assertNotIn('688557', self.controller.tracking_data["positions"])

    # ---------- 3. 弹窗链路 ----------

    def test_reject_popup_returns_content_and_dismisses(self):
        app = _FakeTopWindow([
            "输入数量超出最大可卖数量(0股)", "否(&N)", "提示信息",
            "非交易用户只提供查询功能",
        ])
        handler = self.ep.PatchedTradePopDialogHandler(app)
        handler._dismiss = Mock()
        result = handler.handle("提示信息")
        self.assertEqual(result["status"], "rejected")
        self.assertIn("最大可卖数量", result["message"])
        handler._dismiss.assert_called_once()

    def test_success_popup_returns_entrust_no(self):
        app = _FakeTopWindow([
            "立即重启", "您的卖出委托已成功提交，合同编号：6360076387。", "提示",
        ])
        handler = self.ep.PatchedTradePopDialogHandler(app)
        handler._submit_by_click = Mock()
        result = handler.handle("提示")
        self.assertEqual(result["entrust_no"], "6360076387")
        handler._submit_by_click.assert_called_once()

    def test_dismiss_never_clicks_confirm_buttons(self):
        """关闭未知弹窗时绝不点「确定/是」，否则可能误确认第二笔委托。"""
        app = Mock()
        top = app.top_window.return_value
        seen = []

        def child_window(**kwargs):
            seen.append(kwargs.get('title_re'))
            btn = Mock()
            btn.exists.return_value = False
            return btn

        top.child_window.side_effect = child_window
        self.ep.PatchedTradePopDialogHandler(app)._dismiss()
        self.assertIn(r'否.*', seen)
        for forbidden in ('确定', 'OK', r'是.*'):
            self.assertNotIn(forbidden, seen)
        top.type_keys.assert_called_once_with('{ESC}')

    def test_popup_loop_without_dialog_is_not_success(self):
        """点击提交后压根没弹窗：不能像父类那样硬编码 success。"""
        trader = object.__new__(self.ep.RobustClientTrader)
        trader._app = Mock()
        trader.is_exist_pop_dialog = Mock(return_value=False)
        trader._get_pop_dialog_title = Mock(return_value="提示信息")
        result = trader._handle_pop_dialogs(self.ep.PatchedTradePopDialogHandler)
        self.assertNotEqual(result, {"message": "success"})
        self.assertEqual(result["message"], "unknown_no_confirmation")

    def test_afx_panel_without_title_control_is_not_pop_dialog(self):
        """456x208 的资金/持仓浮动面板没有 1365 标题控件，必须排除。"""
        trader = object.__new__(self.ep.RobustClientTrader)
        trader._app = Mock()
        trader._config = types.SimpleNamespace(POP_DIALOD_TITLE_CONTROL_ID=1365)
        trader._main = Mock()
        trader.wait = Mock()
        top = trader._app.top_window.return_value
        top.handle = 12345
        trader._main.handle = 67890
        top.class_name.return_value = "Afx:00150000:b:00010003"
        top.window_text.return_value = ""
        top.rectangle.return_value = Mock(width=Mock(return_value=456),
                                          height=Mock(return_value=208))
        top.child_window.return_value.exists.return_value = False
        self.assertFalse(trader.is_exist_pop_dialog())

    def test_afx_dialog_with_title_control_is_pop_dialog(self):
        trader = object.__new__(self.ep.RobustClientTrader)
        trader._app = Mock()
        trader._config = types.SimpleNamespace(POP_DIALOD_TITLE_CONTROL_ID=1365)
        trader._main = Mock()
        trader.wait = Mock()
        top = trader._app.top_window.return_value
        top.handle = 12345
        trader._main.handle = 67890
        top.class_name.return_value = "Afx:00150000:b:00010003"
        top.window_text.return_value = ""
        top.rectangle.return_value = Mock(width=Mock(return_value=456),
                                          height=Mock(return_value=208))
        top.child_window.return_value.exists.return_value = True
        self.assertTrue(trader.is_exist_pop_dialog())

    def test_popup_loop_grace_waits_for_late_receipt(self):
        """回执晚到几轮仍要捕获，不能因首轮未见弹窗就判未确认。"""
        trader = object.__new__(self.ep.RobustClientTrader)
        trader._app = Mock()
        # 前两轮无弹窗（Afx 面板已被规则排除），第三轮标准对话框出现
        trader.is_exist_pop_dialog = Mock(side_effect=[False, False, True])
        trader._get_pop_dialog_title = Mock(return_value="提示")
        with patch.object(self.ep.PatchedTradePopDialogHandler, 'handle',
                          return_value={"entrust_no": "6366781107", "message": "success"}):
            result = trader._handle_pop_dialogs(self.ep.PatchedTradePopDialogHandler)
        self.assertEqual(result["entrust_no"], "6366781107")
        self.assertEqual(trader.is_exist_pop_dialog.call_count, 3)

    def test_popup_loop_has_round_cap(self):
        """未识别弹窗不能每 0.5s 无限空转（事故里空转了 2.5 分钟）。"""
        trader = object.__new__(self.ep.RobustClientTrader)
        trader._app = Mock()
        trader.is_exist_pop_dialog = Mock(return_value=True)
        trader._get_pop_dialog_title = Mock(return_value="提示信息")
        cap = 3
        with patch.object(self.ep.RobustClientTrader, 'MAX_POP_DIALOG_ROUNDS', cap), \
                patch.object(self.ep.PatchedTradePopDialogHandler, 'handle',
                             return_value={"message": "unknown_dialog", "content": "x"}):
            result = trader._handle_pop_dialogs(self.ep.PatchedTradePopDialogHandler)
        self.assertEqual(trader.is_exist_pop_dialog.call_count, cap)
        self.assertEqual(result["message"], "unknown_dialog")

    def test_submit_trade_never_replays_enter(self):
        """单次调用只允许点一次提交，补发 {ENTER} 会造成二次下单。"""
        trader = object.__new__(self.ep.RobustClientTrader)
        trader._main = Mock()
        trader._config = types.SimpleNamespace(TRADE_SUBMIT_CONTROL_ID=1006)
        trader.wait = Mock()
        trader._submit_trade()
        trader._main.child_window.return_value.click_input.assert_called_once()
        trader._main.type_keys.assert_not_called()

    def test_trader_interface_marks_missing_receipt_as_unknown(self):
        t = self.ti.AutoTrader()
        t.dry_run = False
        t.is_connected = True
        t.user = Mock()
        t.user.sell.return_value = {"message": "unknown_no_confirmation"}
        result = t.sell("688557", 1300, price=16.17)
        self.assertEqual(result["status"], "unknown")

    # ---------- 4. 客户端 UI 当日委托核验 ----------

    def _autotrader_with_entrusts(self, entrusts):
        t = self.ti.AutoTrader()
        t.dry_run = False
        t.is_connected = True
        t.user = Mock()
        t.user.today_entrusts = entrusts
        t.user.today_trades = []
        return t

    def test_ui_verify_prefers_today_trades(self):
        """2026-11-17 实测：当日委托页空行，当日成交页却有完整成交记录。"""
        t = self._autotrader_with_entrusts([])
        t.user.today_trades = [{
            '委托时间': '14:50:22', '证券代码': '300303', '证券名称': '聚飞光电',
            '操作': '卖出', '成交数量': 4400, '成交均价': 5.572,
            '合同编号': '6366781107',
        }]
        result = t.verify_entrust('300303', 'sell', 4400)
        self.assertTrue(result['verified'])
        self.assertEqual(result['entrust_no'], '6366781107')
        self.assertEqual(result['source'], 'ui_today_trades')

    def test_blank_rows_are_not_treated_as_no_entrust(self):
        """空占位行 = 查询失败，绝非「当日无委托」（否则会诱导人工补单）。"""
        t = self._autotrader_with_entrusts([])
        blank = {'委托时间': '', '证券代码': '', '操作': '', '委托数量': 0,
                 '成交数量': 0, '合同编号': '', 'Unnamed: 12': ''}
        t.user.today_trades = [blank.copy(), blank.copy()]
        t.user.today_entrusts = [blank.copy(), blank.copy()]
        self.assertIsNone(t.query_today_trades())
        self.assertIsNone(t.query_today_entrusts())
        result = t.verify_entrust('301268', 'sell', 2400)
        self.assertEqual(result['reason'], 'query_failed')

    def test_ui_verify_matches_code_amount_and_side(self):
        """2026-11-17 300303 场景：UI 当日委托里能找到已提交的卖单。"""
        t = self._autotrader_with_entrusts([{
            '证券代码': '300303', '买卖标志': '卖出', '委托数量': 4400,
            '合同编号': '6366811516', '状态': '已报',
        }])
        result = t.verify_entrust('300303', 'sell', 4400)
        self.assertTrue(result['verified'])
        self.assertEqual(result['entrust_no'], '6366811516')

    def test_ui_verify_ignores_cancelled_entrust(self):
        t = self._autotrader_with_entrusts([{
            '证券代码': '300303', '买卖标志': '卖出', '委托数量': 4400,
            '合同编号': '6366811516', '状态': '已撤',
        }])
        result = t.verify_entrust('300303', 'sell', 4400)
        self.assertFalse(result['verified'])
        self.assertEqual(result['reason'], 'no_matching_entrust')

    def test_ui_verify_checks_amount_and_side(self):
        rows = [
            {'证券代码': '300303', '买卖标志': '卖出', '委托数量': 100, '状态': '已报'},
            {'证券代码': '301268', '买卖标志': '买入', '委托数量': 2400, '状态': '已报'},
        ]
        t = self._autotrader_with_entrusts(rows)
        self.assertFalse(t.verify_entrust('300303', 'sell', 4400)['verified'])
        self.assertFalse(t.verify_entrust('301268', 'sell', 2400)['verified'])
        self.assertTrue(t.verify_entrust('301268', 'buy', 2400)['verified'])

    def test_ui_verify_query_failure_stays_unknown(self):
        t = self._autotrader_with_entrusts([])
        # 成交页也只读到空行 → 两个数据源都不可用
        t.user.today_trades = [{'证券代码': '', '操作': '', '成交数量': 0, '合同编号': ''}]
        with patch.object(type(t.user), 'today_entrusts',
                          PropertyMock(side_effect=RuntimeError('GUI 不可用')), create=True):
            self.assertIsNone(t.query_today_entrusts())
            result = t.verify_entrust('300303', 'sell', 4400)
        self.assertFalse(result['verified'])
        self.assertEqual(result['reason'], 'query_failed')

    def test_unknown_stays_unknown_until_window_end_reconcile(self):
        """下单当刻不再查 GUI，未确认回执一律先落 UNKNOWN，且绝不重发。"""
        action = Mock(return_value={"status": "unknown", "message": "unknown_no_confirmation"})
        report = self._run_retry(action)
        self.assertEqual(action.call_count, 1)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.UNKNOWN)
        self.assertTrue(report["needs_manual_check"])

    def test_exception_path_waits_for_window_end_reconcile(self):
        """读弹窗抛异常（11-12 现场）也要等窗口结束后统一核验。"""
        action = Mock(side_effect=RuntimeError("Could not find 'Dialog'"))
        report = self._run_retry(action)
        self.assertEqual(action.call_count, 1)
        self.assertEqual(report["op_status"], self.ec.OperationStatus.UNKNOWN)

    def test_sell_unknown_is_not_verified_at_submit_time(self):
        """卖出未取得回执时只落 UNKNOWN；UI 核验推迟到窗口结束。"""
        self.trader.verify_entrust = Mock(return_value={
            'verified': True, 'entrust_no': '6366811516', 'status': '已报',
        })
        with patch.object(self.ec, '_get_prev_close', Mock(return_value=10.0)), \
                patch.object(self.ec, '_calc_limit_down_price', Mock(return_value=9.52)):
            self.trader.sell.return_value = {"status": "unknown", "message": "unknown_no_confirmation"}
            ok, status = self.controller._do_sell_robust(
                '300303', ref_price=10.5, is_st=False, avail_amount=4400
            )
        self.assertFalse(ok)
        self.assertEqual(status, self.ec.OperationStatus.UNKNOWN)
        self.trader.verify_entrust.assert_not_called()
        self.assertEqual(self.trader.sell.call_count, 1)

    def test_reconcile_unknown_updates_tracking_without_resending(self):
        """窗口结束后核验到当日委托：UNKNOWN→SUCCESS，卖出清理持仓，不重发。"""
        status = self.ec.OperationStatus
        self.controller.tracking_data = {
            'current_day': '2026-12-14',
            'pending_buys': [],
            'processed_today': {
                '300303': status.UNKNOWN.value,
                'sell_301268': status.UNKNOWN.value,
                '688221': status.SUCCESS.value,
            },
            'positions': {'301268': {'entry_price': 10.0}, '688221': {'entry_price': 20.0}},
        }

        def verify(code, side, amount=None):
            if code == '300303' and side == 'buy':
                return {'verified': True, 'entrust_no': '6366811516', 'source': 'ui_today_trades'}
            if code == '301268' and side == 'sell':
                return {'verified': True, 'entrust_no': '6366778055', 'source': 'ui_today_trades'}
            return {'verified': False, 'reason': 'no_matching_entrust'}

        self.trader.verify_entrust = Mock(side_effect=verify)
        confirmed = self.controller.reconcile_unknown_orders()
        self.assertEqual(confirmed, 2)
        processed = self.controller.tracking_data['processed_today']
        self.assertEqual(processed['300303'], status.SUCCESS.value)
        self.assertEqual(processed['sell_301268'], status.SUCCESS.value)
        self.assertEqual(processed['688221'], status.SUCCESS.value)
        self.assertNotIn('301268', self.controller.tracking_data['positions'])
        self.assertIn('688221', self.controller.tracking_data['positions'])
        self.trader.buy.assert_not_called()
        self.trader.sell.assert_not_called()
        self.controller._save_tracking.assert_called_once()

    def test_reconcile_unknown_keeps_unknown_when_ui_finds_nothing(self):
        status = self.ec.OperationStatus
        self.controller.tracking_data = {
            'current_day': '2026-12-14',
            'pending_buys': [],
            'processed_today': {'300303': status.UNKNOWN.value},
            'positions': {},
        }
        self.trader.verify_entrust = Mock(return_value={
            'verified': False, 'reason': 'no_matching_entrust',
        })
        self.assertEqual(self.controller.reconcile_unknown_orders(), 0)
        self.assertEqual(self.controller.tracking_data['processed_today']['300303'], status.UNKNOWN.value)
        self.controller._save_tracking.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
