import sys
import os
import re
import logging
import time
import pytesseract
import easytrader
import easyutils
from easytrader.clienttrader import ClientTrader

logger = logging.getLogger("EasytraderPatch")

# --- OCR System Config: Set Tesseract Path ---
TESSERACT_PATH = r"F:\Tesseract-OCR"
TESSERACT_EXE = os.path.join(TESSERACT_PATH, "tesseract.exe")

if os.path.exists(TESSERACT_EXE):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE
    # 同时加入系统环境变量供子进程调用 (easytrader 某些策略可能直接调用命令行)
    if TESSERACT_PATH not in os.environ["PATH"]:
        os.environ["PATH"] += os.pathsep + TESSERACT_PATH
    logger.info(f"Tesseract OCR path set to: {TESSERACT_EXE}")
else:
    logger.error(f"Target Tesseract path NOT found: {TESSERACT_EXE}")

# --- Fix 0: Monkey-patch easytrader's captcha recognition ---
import easytrader.utils.captcha as easy_captcha
from PIL import Image, ImageFilter

def improved_captcha_recognize(img_path):
    """
    改进的验证码识别：增加图像预处理以应对同花顺安全校验验证码
    """
    try:
        # 1. 载入并转换为灰度图
        # im = Image.open(img_path).convert("L")
        im = Image.open(img_path)
        
        # 5. 调用 Tesseract，限定只识别数字并使用单行模式
        config = '--psm 7 -c tessedit_char_whitelist=0123456789'
        num = pytesseract.image_to_string(im, config=config).strip()
        
        # 6. 过滤非数字
        import re
        num = "".join(re.findall(r'\d', num))
        
        logger.info(f"Improved OCR result for {img_path}: [{num}]")
        return num
    except Exception as e:
        logger.error(f"OCR patch evaluation failed: {e}")
        # 降级回原始逻辑（如果可能）或者返回空
        try:
            return pytesseract.image_to_string(Image.open(img_path)).strip()
        except:
            return ""

# 执行补丁
easy_captcha.captcha_recognize = improved_captcha_recognize

# --- Fix 0.1: Monkey-patch Copy strategy for better CAPTCHA interaction ---
import easytrader.grid_strategies as easy_strategies
import pywinauto.keyboard

def patched_get_clipboard_data(self):
    """
    改进的验证码交互逻辑：每次都主动探测验证码弹窗，
    不依赖 _need_captcha_reg 标志位（该标志一旦被置 False 就永久跳过检测）。
    """
    # 每次都主动检测，不依赖 _need_captcha_reg 状态
    try:
        top = self._trader.app.top_window()
        captcha_exists = top.child_window(
            class_name="Static", title_re=".*验证码.*", found_index=0
        ).exists(timeout=1)
    except Exception:
        captcha_exists = False

    if captcha_exists:
        import tempfile
        file_path = os.path.join(tempfile.gettempdir(), "easytrader_captcha.png")
        count = 5
        found = False
        while count > 0:
            top.set_focus()
            top.child_window(control_id=0x965, class_name="Static").capture_as_image().save(file_path)

            captcha_num = easy_captcha.captcha_recognize(file_path).strip()
            captcha_num = "".join(captcha_num.split())

            if len(captcha_num) == 4:
                logger.info(f"Trying CAPTCHA: [{captcha_num}] (Attempt {6-count}/5)")
                edit_ctrl = top.child_window(control_id=0x964, class_name="Edit")
                edit_ctrl.set_focus()
                edit_ctrl.type_keys("{BACKSPACE 10}{DELETE 10}", pause=0.01)
                edit_ctrl.type_keys(captcha_num, with_spaces=True, pause=0.1)
                time.sleep(0.3)
                top.type_keys("{ENTER}")
                time.sleep(1.0)
                try:
                    if not top.exists(timeout=0.1):
                        logger.info("CAPTCHA window disappeared, assuming success. Waiting for GUI refresh...")
                        time.sleep(1.0)
                        found = True
                        break
                except Exception:
                    found = True
                    break

            count -= 1
            if count > 0:
                logger.info("CAPTCHA failed, refreshing...")
                try:
                    top.child_window(control_id=0x965, class_name="Static").click()
                    time.sleep(0.5)
                except Exception:
                    pass

        if not found:
            try:
                top.child_window(title="取消", class_name="Button").click()
            except Exception:
                pass

    # 原有的剪切板获取逻辑
    count = 5
    while count > 0:
        try:
            import pywinauto.clipboard
            return pywinauto.clipboard.GetData()
        except Exception as e:
            count -= 1
            time.sleep(0.2)
    return ""
# 执行补丁
easy_strategies.Copy._get_clipboard_data = patched_get_clipboard_data

# --- Fix 1: Monkey-patch easyutils to prevent NoneType format error ---
# This fixes the "unsupported format string passed to NoneType.__format__" error
_original_round_price = easyutils.round_price_by_code

def patched_round_price_by_code(price, code):
    if price is None:
        logger.warning(f"Detected None price for stock {code}, defaulting to '0.00'")
        return "0.00"
    try:
        return _original_round_price(price, code)
    except Exception as e:
        logger.error(f"Error rounding price {price} for {code}: {e}")
        return str(price)

easyutils.round_price_by_code = patched_round_price_by_code

from easytrader import pop_dialog_handler

# --- Fix 3: More Robust Pop-up Handler to capture entrust_no ---
class PatchedTradePopDialogHandler(pop_dialog_handler.TradePopDialogHandler):
    """
    增强版弹窗处理器：使用更通用的方式抓取标题和内容。

    与父类 TradePopDialogHandler 的关键区别：父类 handle("提示信息") 对未识别的
    文本直接 return None —— 既不点按钮也不关闭弹窗，导致 _handle_pop_dialogs 的
    while 每 0.5s 反复扫同一个错误弹窗，循环结束时还被上报成 success。
    2026-11-12 的「输入数量超出最大可卖数量(0股)」就是这样被吞掉的。
    """

    # 券商明确拒绝委托的错误文本：这些弹窗必须关闭并把原文回传上层
    REJECT_PATTERNS = (
        "超出最大可卖数量", "输入数量超出", "超过涨跌限制", "涨跌限制",
        "资金不足", "余额不足", "非交易时间", "委托失败", "委托被拒绝",
        "不允许", "无此权限", "超出可买数量",
    )
    REJECT_RE = re.compile(r"超出.{0,8}(最大可卖|可卖|可用|最大可买).{0,6}数量")

    def _extract_content(self):
        """深度扫描弹窗内的所有文本控件"""
        try:
            # 尝试直接通过 top_window 获取，避免 pywinauto 的 app.Dialog 魔术方法崩溃
            top = self._app.top_window()
            # 确保我们真的在看一个弹窗，而不是主窗体
            # 注意：PatchedTradePopDialogHandler 实例创建时 app 是一样的，但我们需要确保我们没在扫主窗体

            elements = top.descendants()
            # logger.info(f"扫到 {len(elements)} 个候选控件")

            extracted_texts = []
            for e in elements:
                try:
                    txt = e.window_text()
                    cls = e.class_name()
                    if txt and len(txt) > 0 and len(txt) < 100: # 过滤掉超长文本（通常是主窗体上的数据列表）
                        if txt not in ["确定", "取消", "是", "否", "OK", "Cancel", "确认", "点击激活"]:
                            extracted_texts.append(txt)
                except:
                    continue

            content = " ".join(extracted_texts) if extracted_texts else top.window_text()
            return content
        except Exception as e:
            logger.error(f"提取内容失败: {e}")
            return ""

    def _dismiss(self):
        """关闭拒绝/未知弹窗：只点「否 / 取消」这类取消按钮，或发 ESC。

        刻意**不点「确定 / 是 / OK」**：未知弹窗可能是「委托确认」，误点确认
        会真的发出第二笔委托。宁可让系统判为「结果未确认」，交人工核对。
        也绝不能像父类那样留着弹窗不管——那会让 _handle_pop_dialogs 空转。
        """
        top = self._app.top_window()
        for pattern in (r"否.*", r"取消", r"Cancel"):
            try:
                btn = top.child_window(title_re=pattern, class_name="Button")
                if btn.exists(timeout=0.2):
                    btn.click()
                    return
            except Exception:
                continue
        try:
            top.type_keys("{ESC}")
        except Exception as e:
            logger.warning(f"关闭弹窗失败: {e}")

    def handle(self, title):
        # 如果标题为空，尝试从窗口本身获取
        if not title:
            try: title = self._app.top_window().window_text()
            except Exception: title = ""

        logger.info(f"正在处理弹窗: [{title}]")
        content = self._extract_content()
        logger.info(f"内容详情: {content}")

        # 1) 券商明确拒绝：关掉弹窗并把原文回传，绝不吞掉
        if any(p in content for p in self.REJECT_PATTERNS) or self.REJECT_RE.search(content):
            logger.warning(f"券商拒绝委托: {content[:200]}")
            self._dismiss()
            return {"status": "rejected", "message": content}

        # 2) 明确成功：只有抓到合同编号才算成交
        if ("提示" in title or "信息" in title) and "成功" in content:
            try:
                entrust_no = self._extract_entrust_id(content)
                logger.info(f"捕获到委托单号: {entrust_no}")
                self._submit_by_click()
                return {"entrust_no": entrust_no, "message": "success"}
            except Exception:
                logger.warning("匹配单号失败，按未确认回执处理")
                self._dismiss()
                return {"message": "success_but_no_entrust_no", "content": content}

        # 3) 其它弹窗：同样回传内容，绝不静默 return None
        self._dismiss()
        return {"message": "unknown_dialog", "content": content}

class RobustClientTrader(ClientTrader):
    """
    增强型交易客户端：修正窗口锁定逻辑，增强弹窗检测。避开拷贝检测。
    """
    from easytrader import grid_strategies
    # 强制尝试 WMCopy，因为它包含了验证码自动填入逻辑
    # 如果 WMCopy 经常报验证码错误，可能是因为点击提交太快
    grid_strategy = grid_strategies.WMCopy

    def __init__(self, window_title_re=None):
        super().__init__()
        self._window_title_re = window_title_re or r".*股票交易.*|.*模拟炒股.*|同花顺.*"

    @staticmethod
    def _grab_foreground(hwnd=None):
        """
        向 Windows 申请前台输入权限，解决长时间无用户操作后
        SendInput / type_keys 报 'no active desktop' 的问题。
        使用 PostMessage 不需要前台权限，但 set_focus/type_keys 需要。
        """
        import ctypes
        pid = ctypes.windll.kernel32.GetCurrentProcessId()
        ctypes.windll.user32.AllowSetForegroundWindow(pid)
        if hwnd:
            # 先附加到目标线程的输入队列，再设置前台
            target_tid = ctypes.windll.user32.GetWindowThreadProcessId(hwnd, None)
            cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
            if target_tid and target_tid != cur_tid:
                ctypes.windll.user32.AttachThreadInput(cur_tid, target_tid, True)
                ctypes.windll.user32.SetForegroundWindow(hwnd)
                ctypes.windll.user32.AttachThreadInput(cur_tid, target_tid, False)
            else:
                ctypes.windll.user32.SetForegroundWindow(hwnd)

    @staticmethod
    def _post_key(hwnd, vk_code):
        """
        用 PostMessage 发送按键，完全绕过 SendInput 的前台限制。
        WM_KEYDOWN=0x0100, WM_KEYUP=0x0101
        """
        import ctypes
        WM_KEYDOWN = 0x0100
        WM_KEYUP   = 0x0101
        ctypes.windll.user32.PostMessageW(hwnd, WM_KEYDOWN, vk_code, 0)
        time.sleep(0.05)
        ctypes.windll.user32.PostMessageW(hwnd, WM_KEYUP,   vk_code, 0)

    def connect(self, exe_path=None, **kwargs):
        import pywinauto
        import ctypes
        connect_path = exe_path or self._config.DEFAULT_EXE_PATH
        os.startfile(connect_path)
        time.sleep(5)
        logger.info(f"尝试连接: {connect_path}")
        
        try:
            self._app = pywinauto.Application().connect(path=connect_path, timeout=10)
            
            # 1. 寻找可见的且符合特征的主窗体
            self._main = None
            all_windows = self._app.windows()
            
            visible_windows = [w for w in all_windows if w.is_visible()]
            logger.info(f"可见窗口列表: {[w.window_text() for w in visible_windows]}")
            
            # 优先匹配有标题的可见 Afx 窗口
            for window in visible_windows:
                title = window.window_text()
                cls = window.class_name()
                if "Afx" in cls and title and re.search(self._window_title_re, title):
                    self._main = self._app.window(handle=window.handle)
                    logger.info(f"命中目标主窗体: [{title}] (Class: {cls})")
                    break
            
            # 兜底：如果没找到精确匹配，找任意一个有标题的可见窗口
            if self._main is None:
                for window in visible_windows:
                    title = window.window_text()
                    if title and re.search(self._window_title_re, title) and "Visual Studio" not in title:
                        self._main = self._app.window(handle=window.handle)
                        logger.info(f"模糊匹配到可见窗体: [{title}]")
                        break
            
            if self._main is None: 
                raise

            logger.info(f"最终绑定窗体: [{self._main.window_text()}] (Handle: {self._main.handle})")
            
            # 抢占前台输入权限，防止后续 type_keys 因无用户操作而失败
            self._grab_foreground(self._main.handle)
            try:
                self._main.set_focus()
            except:
                pass
                
            try: self._init_toolbar()
            except: logger.warning("工具栏初始化失败")
        except Exception as e:
            logger.error(f"连接失败: {e}", exc_info=True)
            raise

    def _has_popup_title_control(self, window) -> bool:
        """窗口是否含同花顺弹窗标题控件（POP_DIALOD_TITLE_CONTROL_ID=1365）。

        真正的委托回执/确认弹窗有这个控件；主窗体的资金/持仓浮动面板没有。
        2026-11-12/17 两次事故都是把 456x208 的 Afx 浮动面板误判成弹窗，
        之后在它上面找标题控件超时，把已提交的委托误报为「结果未确认」。
        """
        try:
            control_id = getattr(self._config, 'POP_DIALOD_TITLE_CONTROL_ID', 1365)
            return window.child_window(control_id=control_id).exists(timeout=0.2)
        except Exception:
            return False

    def is_exist_pop_dialog(self):
        """增强版弹窗识别：通过 handle, class, size 多重校验"""
        self.wait(0.5)
        try:
            top = self._app.top_window()
            top_handle = top.handle
            main_handle = self._main.handle
            cls = top.class_name()
            title = top.window_text()
            
            # 如果 handle 相同，绝对不是弹窗
            if top_handle == main_handle:
                return False
                
            # 获取窗口尺寸
            rect = top.rectangle()
            width = rect.width()
            height = rect.height()
            
            # 主窗体通常很大 (如 1024x768+)，交易弹窗通常很小 (如 200x150, 400x300)
            # 如果宽度大于主窗体的 80% 且高度大于 80%，极有可能是 misidentify 了主窗体，或者是半透明通知
            # (这里设置一个保守阈值)
            if width > 800 and height > 500:
                logger.debug(f"跳过大尺寸疑似主窗体: [{title}] {width}x{height}")
                return False

            # 特征识别
            # 1. 类名如果是 #32770 (标准对话框)
            if cls == "#32770":
                logger.info(f"侦测到标准对话框: [{title}]")
                return True
                
            # 2. 标题包含关键字
            if any(k in title for k in ["提示", "确认", "下单", "警告", "信息"]):
                logger.info(f"侦测到关键字弹窗: [{title}] (Class: {cls})")
                return True
                
            # 3. Afx 小窗：必须同时含弹窗标题控件才认作弹窗。
            #    同花顺主窗体的资金/持仓浮动面板（实测 456x208, title=[]）也符合
            #    「Afx + 小尺寸」，但它没有 1365 标题控件，必须以它排除，
            #    否则委托回执被误判为 unknown_no_confirmation（11-12 / 11-17 事故）。
            if "Afx" in cls and width < 600 and height < 400:
                if self._has_popup_title_control(top):
                    logger.info(f"侦测到小型 Afx 弹窗（含标题控件）: [{title}] ({width}x{height})")
                    return True
                logger.debug(f"跳过 Afx 浮动面板（无标题控件）: [{title}] ({width}x{height})")

            return False
        except Exception as e:
            logger.debug(f"弹窗检测异常: {e}")
            return False

    def _fill_stock_code(self, stock_code):
        logger.info(f"填写代码: {stock_code}")
        # 兼容性处理：如果 _config 没这些属性，使用同花顺标准 ID
        control_id = getattr(self._config, 'TRADE_STOCK_CONTROL_ID', 1032)
        edit = self._main.child_window(control_id=control_id)
        edit.set_focus()
        edit.click_input()
        try: edit.set_edit_text("")
        except: pass
        edit.type_keys("{BACKSPACE 20}{DELETE 20}", pause=0.01)
        edit.type_keys(stock_code, pause=0.1)
        edit.type_keys("{TAB}")

    def _fill_price(self, price):
        logger.info(f"填写价格: {price}")
        control_id = getattr(self._config, 'TRADE_PRICE_CONTROL_ID', 1033)
        edit = self._main.child_window(control_id=control_id)
        edit.set_focus()
        edit.click_input()
        try: edit.set_edit_text("")
        except: pass
        edit.type_keys("{BACKSPACE 20}{DELETE 20}", pause=0.01)
        edit.type_keys(str(price), pause=0.1)
        edit.type_keys("{TAB}")

    def _fill_amount(self, amount):
        logger.info(f"填写数量: {amount}")
        control_id = getattr(self._config, 'TRADE_AMOUNT_CONTROL_ID', 1034)
        edit = self._main.child_window(control_id=control_id)
        edit.set_focus()
        edit.click_input()
        try: edit.set_edit_text("")
        except: pass
        edit.type_keys("{BACKSPACE 20}{DELETE 20}", pause=0.01)
        edit.type_keys(str(amount), pause=0.1)
        edit.type_keys("{TAB}")

    def buy(self, stock_code, price, amount):
        logger.info(f"==> 执行定制买入流程: {stock_code} {price} {amount}")
        self._switch_left_menus(['买入[F1]'])
        return self._do_trade(stock_code, price, amount)

    def sell(self, stock_code, price, amount):
        logger.info(f"==> 执行定制卖出流程: {stock_code} {price} {amount}")
        self._switch_left_menus(['卖出[F2]'])
        return self._do_trade(stock_code, price, amount)

    def _do_trade(self, stock_code, price, amount):
        self.wait(1.0)
        self._grab_foreground(self._main.handle)
        self._main.set_focus()
        
        self._fill_stock_code(stock_code)
        self.wait(0.5)
        self._fill_price(price)
        self.wait(0.5)
        self._fill_amount(amount)
        self.wait(0.5)
        
        self._grab_foreground(self._main.handle)
        self._main.set_focus()
        self._submit_trade()
        
        return self._handle_pop_dialogs(PatchedTradePopDialogHandler)

    def _submit_trade(self):
        """提交委托：只点一次，绝不补发按键。

        旧实现在「点击后 1s 未见弹窗」时补发 {ENTER}，但弹窗延迟/误判很常见，
        补发的回车可能落在已提交的委托上造成二次下单
        （2026-11-12 14:52:25 日志实测）。弹窗统一交给 _handle_pop_dialogs 处理；
        点击本身异常时直接向上抛，由上层判定为「结果未确认」而不是重试。
        """
        logger.info("正在尝试点击 [提交] 按钮...")
        self._main.set_focus()
        control_id = getattr(self._config, 'TRADE_SUBMIT_CONTROL_ID', 1006)
        btn = self._main.child_window(control_id=control_id)
        try: btn.set_focus()
        except Exception: pass
        btn.click_input()
        self.wait(1.0)

    def _get_pop_dialog_title(self):
        """覆盖标题获取逻辑：优先从窗口标题栏读取；异常向上抛，不伪造「提示」。"""
        from pywinauto import findwindows
        try:
            top = self._app.top_window()
            title = top.window_text()
            if title: return title
            return super()._get_pop_dialog_title()
        except findwindows.ElementNotFoundError:
            raise
        except Exception as e:
            logger.debug(f"读取弹窗标题失败: {e}")
            return ""

    # is_exist_pop_dialog 每次 wait(0.5)，20 轮约 10s 上限，避免空转数分钟
    MAX_POP_DIALOG_ROUNDS = 20
    # 回执弹窗可能比点击晚 1-2s 才弹出；前几轮未见弹窗不立即判未确认，
    # 连续 POPUP_GRACE_ROUNDS 轮（约 3s）都没有才结束等待。
    POPUP_GRACE_ROUNDS = 6

    def _handle_pop_dialogs(self, handler_class=pop_dialog_handler.PopDialogHandler):
        """交易弹窗循环：带轮数上限与回执确认，绝不把「没读到弹窗」当成成交。"""
        logger.info(f"进入弹窗处理循环，使用处理器: {handler_class.__name__}")
        if handler_class is pop_dialog_handler.TradePopDialogHandler:
            handler_class = PatchedTradePopDialogHandler
        # 查询/撤单等仍走 easytrader 原逻辑，本次收紧只作用于下单路径。
        if handler_class is not PatchedTradePopDialogHandler:
            res = super()._handle_pop_dialogs(handler_class)
            logger.info(f"退出弹窗处理循环，结果: {res}")
            return res

        from pywinauto import findwindows
        handler = handler_class(self._app)
        last_result = None
        missed_rounds = 0
        for _ in range(self.MAX_POP_DIALOG_ROUNDS):
            if not self.is_exist_pop_dialog():
                missed_rounds += 1
                if missed_rounds >= self.POPUP_GRACE_ROUNDS:
                    logger.debug(f"连续 {missed_rounds} 轮未见弹窗，结束等待回执")
                    break
                continue
            missed_rounds = 0  # 见到弹窗即重置宽限计数
            try:
                title = self._get_pop_dialog_title()
            except findwindows.ElementNotFoundError:
                logger.warning("弹窗标题控件消失，未取得委托回执")
                break
            result = handler.handle(title)
            if isinstance(result, dict):
                # 明确成交 / 明确拒绝都是终态，立即返回。
                if result.get("entrust_no") or result.get("status") == "rejected":
                    logger.info(f"退出弹窗处理循环，结果: {str(result)[:300]}")
                    return result
                # 未知弹窗可能只是二次确认的前置弹窗，记录内容后继续等回执。
                last_result = result
        else:
            logger.warning(
                f"弹窗处理循环达到上限 {self.MAX_POP_DIALOG_ROUNDS} 轮，未取得委托回执"
            )

        # 父类在这里无条件 return {"message": "success"}，是 2026-11-12 假成功的源头。
        # 没有明确回执就只能是 unknown，由上层标记「结果未确认」并禁止重发。
        res = last_result or {"message": "unknown_no_confirmation"}
        logger.info(f"退出弹窗处理循环，结果: {str(res)[:300]}")
        return res

    def _switch_left_menus(self, path, sleep=0.5):
        """修复菜单切换：优先用 PostMessage 发快捷键，完全绕过 SendInput 前台限制"""
        # VK codes for F1-F4
        VK_F = {1: 0x70, 2: 0x71, 3: 0x72, 4: 0x73}
        first_menu = path[0] if path else ""
        fkey = None
        if "买入" in first_menu:   fkey = VK_F[1]
        elif "卖出" in first_menu: fkey = VK_F[2]
        elif "撤单" in first_menu: fkey = VK_F[3]
        elif "查询" in first_menu: fkey = VK_F[4]

        try:
            self.close_pop_dialog()
            # 先抢占前台权限再走原始逻辑（鼠标点击菜单）
            self._grab_foreground(self._main.handle)
            super()._switch_left_menus(path, sleep)
        except Exception as e:
            logger.warning(f"菜单切换失败 {path}, 尝试 PostMessage 快捷键补偿...")
            if fkey and self._main:
                self._post_key(self._main.handle, fkey)
                time.sleep(sleep)
            else:
                logger.error(f"无法识别菜单路径对应快捷键: {path}")

    def cancel_all(self):
        """撤销所有待成交的委托单"""
        logger.info("开始执行尝试撤销所有待成交委托...")
        try:
            entrusts = self.today_entrusts
            if not entrusts:
                logger.info("当前无今日委托记录。")
                return {"status": "success", "msg": "no entrusts"}

            cancel_count = 0
            for ent in entrusts:
                status = str(ent.get('状态', ent.get('status', '')))
                # If status is unfulfilled or partially fulfilled
                if '已报' in status or '未成交' in status or '部分成交' in status or '部分撤单' in status:
                    ent_no = ent.get('合同编号', ent.get('entrust_no'))
                    if ent_no:
                        logger.info(f"正在撤销委托单: {ent_no} (状态: {status})")
                        self.cancel_entrust(ent_no)
                        cancel_count += 1
            return {"status": "success", "msg": f"canceled {cancel_count} entrusts"}
        except Exception as e:
            logger.error(f"撤销所有委托时出错: {e}")
            return {"status": "error", "message": str(e)}

def get_patched_trader(broker='ths'):
    """工厂方法：返回打过补丁的交易对象"""
    if broker == 'ths':
        return RobustClientTrader()
    # 可以根据需要扩展其他券商
    return RobustClientTrader()
