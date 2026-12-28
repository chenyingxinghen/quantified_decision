"""会话锁与断线重连回归测试，不访问行情 API 或生产数据库。"""
import ast
import contextlib
import importlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FETCHER_PATH = PROJECT_ROOT / 'core' / 'data' / 'baostock_fetcher.py'


def load_session():
    names = {
        '_acquire_bs_session_lock', '_release_bs_session_lock',
        '_close_bs_socket', 'BaostockFetcher',
    }
    tree = ast.parse(FETCHER_PATH.read_text(encoding='utf-8'))
    nodes = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            node.body = [method for method in node.body
                         if isinstance(method, ast.FunctionDef)
                         and method.name in {'_bs_login', 'logout'}]
    module = types.ModuleType('core.data.session_test')
    module.__package__ = 'core.data'
    module.__dict__.update(
        os=os, time=types.SimpleNamespace(time=Mock(return_value=0), sleep=Mock()),
        bs=types.SimpleNamespace(login=Mock(), logout=Mock()),
        _BS_LOCK_FD=None, _BS_LOCK_PATH='unused', BS_SESSION_LOCK_TIMEOUT=0,
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(FETCHER_PATH), 'exec'),
         module.__dict__)
    module.BaostockFetcher._global_bs_logged_in = False
    return module


def load_eof_guard():
    tree = ast.parse(FETCHER_PATH.read_text(encoding='utf-8'))
    nodes = [node for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef))
             and node.name in {'_EofGuardSocket', '_install_bs_eof_guard'}]
    module = types.ModuleType('baostock_eof_test')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(FETCHER_PATH), 'exec'),
         module.__dict__)
    return module


class BaostockEofTests(unittest.TestCase):
    def setUp(self):
        from baostock.common import context
        from baostock.util import socketutil

        self.module = load_eof_guard()
        self.context = context
        self.sdk = socketutil
        self.addCleanup(setattr, socketutil.SocketUtil, 'connect', socketutil.SocketUtil.connect)
        self.connection = Mock()
        patcher = patch.object(context, 'default_socket', self.connection, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_complete_response_and_socket_operations_pass_through(self):
        from baostock.common import contants
        from baostock.data.messageheader import to_message_header

        guarded = self.module._EofGuardSocket(self.connection)
        self.context.default_socket = guarded
        response = to_message_header(contants.MESSAGE_TYPE_LOGIN_RESPONSE, 8) + 'response'
        self.connection.recv.side_effect = [response.encode('utf-8'), b'<![CDATA[]]>\n']
        self.assertEqual(self.sdk.send_msg('request'), response + '<![CDATA[]]>\n')
        self.connection.send.assert_called_once_with(b'request\n')
        guarded.settimeout(30)
        guarded.close()
        self.connection.settimeout.assert_called_once_with(30)
        self.connection.close.assert_called_once()

    def test_compressed_response_still_uses_sdk_decoder(self):
        from baostock.common import contants
        from baostock.data.messageheader import to_message_header
        import zlib

        body = 'date,code\n2026-11-16,sh.600000'.encode('utf-8')
        compressed = zlib.compress(body)
        header = to_message_header(contants.MESSAGE_TYPE_GETKDATAPLUS_RESPONSE, len(compressed))
        response = header.encode('utf-8') + compressed + b'<![CDATA[]]>\n'
        self.connection.recv.side_effect = [response[:10], response[10:]]
        self.context.default_socket = self.module._EofGuardSocket(self.connection)
        self.assertEqual(self.sdk.send_msg('request'), header + body.decode('utf-8'))

    def test_real_sdk_login_and_logout_return_failure_on_eof(self):
        import baostock as bs
        from baostock.common import contants

        self.connection.recv.return_value = b''
        self.module._install_bs_eof_guard()
        with patch.object(self.sdk.socket, 'socket', return_value=self.connection):
            with patch.object(self.context, 'user_id', 'anonymous', create=True):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(bs.login().error_code, contants.BSERR_RECVSOCK_FAIL)
                    self.assertEqual(bs.logout().error_code, contants.BSERR_RECVSOCK_FAIL)
        self.assertEqual(self.connection.recv.call_count, 2)

    def test_sdk_receive_stops_on_eof_before_or_during_response(self):
        for received in ([b''], [b'partial response', b'']):
            with self.subTest(received=received):
                self.connection.recv.side_effect = received
                self.connection.recv.reset_mock()
                self.context.default_socket = self.module._EofGuardSocket(self.connection)
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertIsNone(self.sdk.send_msg('request'))
                self.assertEqual(self.connection.recv.call_count, len(received))
                self.assertIn('Baostock socket closed', output.getvalue())

    def test_eof_is_connection_error_and_socket_timeout_is_preserved(self):
        guarded = self.module._EofGuardSocket(self.connection)
        self.connection.recv.return_value = b''
        with self.assertRaises(ConnectionError):
            guarded.recv(8192)
        timeout = TimeoutError('receive timed out')
        self.connection.recv.side_effect = timeout
        with self.assertRaises(TimeoutError) as caught:
            guarded.recv(8192)
        self.assertIs(caught.exception, timeout)

    def test_connect_guard_wraps_every_new_login_socket(self):
        connections = [Mock(), Mock()]
        original_connect = Mock(side_effect=lambda _: setattr(
            self.context, 'default_socket', connections.pop(0),
        ))
        self.sdk.SocketUtil.connect = original_connect
        self.module._install_bs_eof_guard()
        for _ in range(2):
            self.sdk.SocketUtil().connect()
            self.assertIsInstance(self.context.default_socket, self.module._EofGuardSocket)
        self.assertEqual(original_connect.call_count, 2)


class BaostockSessionTests(unittest.TestCase):
    def setUp(self):
        self.module = load_session()
        self.base = self.module.BaostockFetcher
        self.child = type('DataManager', (self.base,), {})
        self.module.bs.login.return_value = types.SimpleNamespace(error_code='0')
        self.acquire = patch.object(self.module, '_acquire_bs_session_lock').start()
        self.release = patch.object(self.module, '_release_bs_session_lock').start()
        self.close_socket = patch.object(self.module, '_close_bs_socket').start()
        patch('core.data.baostock_fetcher_methods._register_api_call').start()
        self.addCleanup(patch.stopall)

    def test_subclass_and_base_share_one_login_state(self):
        self.assertTrue(self.child._bs_login())
        self.assertTrue(self.base._global_bs_logged_in)
        self.assertNotIn('_global_bs_logged_in', self.child.__dict__)
        self.assertTrue(self.base._bs_login())
        self.assertTrue(self.child._bs_login())
        self.module.bs.login.assert_called_once()
        self.acquire.assert_called_once()

    def test_subclass_logout_resets_base_and_releases_lock(self):
        self.child._bs_login()
        self.child.logout()
        self.assertFalse(self.base._global_bs_logged_in)
        self.assertFalse(self.child._global_bs_logged_in)
        self.module.bs.logout.assert_called_once()
        self.release.assert_called_once()
        self.close_socket.assert_called_once()

    def test_forced_login_replaces_socket_even_when_marked_logged_in(self):
        self.child._bs_login()
        self.assertTrue(self.base._bs_login(force=True))
        self.assertEqual(self.module.bs.login.call_count, 2)
        self.close_socket.assert_called_once()
        self.module.bs.logout.assert_not_called()
        self.release.assert_not_called()

    def test_failed_reconnect_clears_state_and_releases_lock(self):
        self.child._bs_login()
        self.module.bs.login.return_value = types.SimpleNamespace(
            error_code='1', error_msg='网络接收错误。',
        )
        self.assertFalse(self.base._bs_login(force=True))
        self.assertFalse(self.base._global_bs_logged_in)
        self.release.assert_called_once()

    def test_login_exception_releases_lock(self):
        self.module.bs.login.side_effect = OSError('connection failed')
        with self.assertRaises(OSError):
            self.child._bs_login()
        self.assertFalse(self.base._global_bs_logged_in)
        self.release.assert_called_once()

    def test_logout_exception_still_clears_state_and_releases_lock(self):
        self.child._bs_login()
        self.module.bs.logout.side_effect = OSError('disconnected')
        with self.assertRaises(OSError):
            self.child.logout()
        self.assertFalse(self.base._global_bs_logged_in)
        self.close_socket.assert_called_once()
        self.release.assert_called_once()


class BaostockLockTests(unittest.TestCase):
    def test_existing_process_lock_is_reused_without_opening_another_handle(self):
        module = load_session()
        module._BS_LOCK_FD = 123
        with patch.object(os, 'open', side_effect=AssertionError('duplicate lock handle')):
            self.assertEqual(module._acquire_bs_session_lock(), 123)

    def test_real_lock_excludes_other_process_and_releases_on_logout(self):
        module = load_session()
        with tempfile.TemporaryDirectory() as directory:
            module._BS_LOCK_PATH = str(Path(directory) / 'session.lock')
            descriptor = module._acquire_bs_session_lock()
            self.addCleanup(module._release_bs_session_lock)
            self.assertEqual(module._acquire_bs_session_lock(), descriptor)
            child_code = '''
import os
import sys
descriptor = os.open(sys.argv[1], os.O_RDWR)
try:
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    sys.exit(2)
finally:
    os.close(descriptor)
'''
            blocked = subprocess.run([sys.executable, '-c', child_code, module._BS_LOCK_PATH],
                                     timeout=10, capture_output=True)
            self.assertEqual(blocked.returncode, 2, blocked.stderr)
            module._release_bs_session_lock()
            available = subprocess.run([sys.executable, '-c', child_code, module._BS_LOCK_PATH],
                                       timeout=10, capture_output=True)
            self.assertEqual(available.returncode, 0, available.stderr)

    def test_socket_close_failure_does_not_leave_stale_context(self):
        module = load_session()
        context = importlib.import_module('baostock.common.context')
        connection = Mock()
        connection.close.side_effect = OSError('already closed')
        with patch.object(context, 'default_socket', connection, create=True):
            module._close_bs_socket()
            self.assertIsNone(context.default_socket)


class BaostockReconnectTests(unittest.TestCase):
    def setUp(self):
        from core.data import baostock_fetcher, baostock_fetcher_methods

        self.methods = baostock_fetcher_methods
        self.methods._blacklist_until = 0.0
        self.addCleanup(setattr, self.methods, '_blacklist_until', 0.0)
        self.login = patch.object(baostock_fetcher.BaostockFetcher, '_bs_login',
                                  return_value=True).start()
        patch.object(self.methods, '_register_api_call').start()
        self.sleep = patch.object(self.methods.time, 'sleep').start()
        self.addCleanup(patch.stopall)

    def test_network_error_and_expired_session_force_real_reconnect(self):
        for message in ('网络接收错误。', '用户未登录'):
            with self.subTest(message=message):
                self.login.reset_mock()
                failed = types.SimpleNamespace(error_code='1', error_msg=message)
                success = types.SimpleNamespace(
                    error_code='0', error_msg='', fields=[], next=Mock(return_value=False),
                )
                with patch.object(self.methods.bs, 'query_history_k_data_plus',
                                  side_effect=[failed, success]) as query:
                    result = self.methods._bs_query('query_history_k_data_plus', code='sh.600000')
                self.assertEqual(result.error_code, '0')
                self.assertEqual(query.call_count, 2)
                self.login.assert_called_once_with(force=True)

    def test_socket_exception_forces_real_reconnect(self):
        success = types.SimpleNamespace(
            error_code='0', error_msg='', fields=[], next=Mock(return_value=False),
        )
        with patch.object(self.methods.bs, 'query_history_k_data_plus',
                          side_effect=[OSError('WinError 10054'), success]):
            result = self.methods._bs_query('query_history_k_data_plus')
        self.assertEqual(result.error_code, '0')
        self.login.assert_called_once_with(force=True)

    def test_relogin_is_capped_and_backs_off_on_persistent_network_error(self):
        failed = types.SimpleNamespace(error_code='1', error_msg='网络接收错误。')
        with patch.object(self.methods.bs, 'query_history_k_data_plus',
                          return_value=failed) as query:
            self.assertIsNone(self.methods._bs_query('query_history_k_data_plus', code='sh.600000'))
        self.assertEqual(query.call_count, 3)
        self.assertEqual(self.login.call_count, self.methods._MAX_FORCED_RELOGINS)
        sleeps = [call.args[0] for call in self.sleep.call_args_list]
        self.assertIn(self.methods._RELOGIN_BACKOFF_BASE, sleeps)
        self.assertIn(self.methods._RELOGIN_BACKOFF_BASE * 2, sleeps)


class BaostockBlacklistTests(unittest.TestCase):
    def setUp(self):
        from core.data import baostock_fetcher, baostock_fetcher_methods
        self.fetcher = baostock_fetcher
        self.methods = baostock_fetcher_methods
        self.methods._blacklist_until = 0.0
        self.addCleanup(setattr, self.methods, '_blacklist_until', 0.0)
        patch.object(self.methods, '_register_api_call').start()
        patch.object(self.methods.time, 'sleep').start()
        patch.object(self.fetcher, '_acquire_bs_session_lock').start()
        patch.object(self.fetcher, '_release_bs_session_lock').start()
        patch.object(self.fetcher, '_close_bs_socket').start()
        self.addCleanup(patch.stopall)

    def test_blacklist_login_enters_cooldown_and_short_circuits_queries(self):
        with patch('baostock.login', return_value=types.SimpleNamespace(
                error_code='1', error_msg='黑名单用户，请与管理员联系')):
            self.assertFalse(self.fetcher.BaostockFetcher._bs_login(force=True))
        self.assertTrue(self.methods._blacklist_blocked())
        with patch.object(self.methods.bs, 'query_history_k_data_plus') as query:
            self.assertIsNone(self.methods._bs_query('query_history_k_data_plus', code='sh.600000'))
        query.assert_not_called()


if __name__ == '__main__':
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main()
