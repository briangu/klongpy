import asyncio
import logging
import socket
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

try:
    import aiohttp
    from klongpy.web.sys_fn_web import (
        WebServerHandle,
        _serve,
        eval_sys_fn_create_web_server,
        eval_sys_fn_shutdown_web_server,
    )
    HAS_AIOHTTP = True
except ImportError:
    HAS_AIOHTTP = False

from klongpy.core import KGCall, KGFnWrapper, KGLambda, KGSym
from klongpy.repl import create_repl, cleanup_repl
from tests.backend_compat import requires_strings


@unittest.skipUnless(HAS_AIOHTTP, "requires aiohttp")
class TestSysFnWeb(unittest.TestCase):
    def setUp(self):
        self.klong, self.loops = create_repl()
        (self.ioloop, self.ioloop_thread, self.io_stop,
         self.klongloop, self.klongloop_thread, self.klong_stop) = self.loops
        self.handle = None

    def tearDown(self):
        if self.handle is not None and self.handle.task is not None:
            asyncio.run_coroutine_threadsafe(self.handle.shutdown(), self.ioloop).result()
        cleanup_repl(self.loops)

    def _free_port(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("", 0))
            return s.getsockname()[1]
        except PermissionError as exc:
            raise unittest.SkipTest("socket bind not permitted in this environment") from exc
        finally:
            s.close()

    def test_web_start_logs_cleanly(self):
        errors = []

        class Raising(logging.Handler):
            def emit(self, record):
                try:
                    record.getMessage()
                except Exception as e:
                    errors.append(e)

            def handleError(self, record):
                errors.append(record)

        records = []

        class Collect(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        root = logging.getLogger()
        old_level = root.level
        handlers = [Raising(), Collect()]
        for h in handlers:
            h.setLevel(logging.INFO)
            root.addHandler(h)
        root.setLevel(logging.INFO)
        try:
            ok = KGLambda(lambda x: "ok")
            with patch("klongpy.web.sys_fn_web.asyncio.create_task",
                       side_effect=lambda coro: (coro.close(), object())[1]):
                eval_sys_fn_create_web_server(self.klong, 0, {"/g": ok}, {"/p": ok})
        finally:
            for h in handlers:
                root.removeHandler(h)
            root.setLevel(old_level)
        self.assertEqual(errors, [])
        self.assertTrue(any(m.startswith("GET:") and "/g" in m for m in records), records)
        self.assertTrue(any(m.startswith("POST:") and "/p" in m for m in records), records)

    def test_web_request_and_shutdown_log_cleanly(self):
        errors = []
        records = []

        class Raising(logging.Handler):
            def emit(self, record):
                try:
                    record.getMessage()
                except Exception as e:
                    errors.append(e)

            def handleError(self, record):
                errors.append(record)

        class Collect(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        root = logging.getLogger()
        old_level = root.level
        handlers = [Raising(), Collect()]
        for h in handlers:
            h.setLevel(logging.INFO)
            root.addHandler(h)
        root.setLevel(logging.INFO)
        try:
            bad_arity = KGLambda(lambda: "ok")
            bad_call = KGCall(KGSym("h"), [], 1)
            with patch("klongpy.web.sys_fn_web.asyncio.create_task",
                       side_effect=lambda coro: (coro.close(), object())[1]):
                eval_sys_fn_create_web_server(
                    self.klong,
                    0,
                    {"/bad_arity": bad_arity, "/bad_call": bad_call},
                    {"/bad_arity": bad_arity, "/bad_call": bad_call},
                )

            async def good_post():
                return {"k": "v"}

            async def bad_post():
                raise ValueError("malformed body")

            def fail_handler(_x):
                raise RuntimeError("boom")

            resp_get_200 = asyncio.run_coroutine_threadsafe(
                _serve(
                    self.klong,
                    SimpleNamespace(method="GET"),
                    KGFnWrapper(self.klong, self.klong('{"got:",x?"a"}')),
                    "/g",
                    lambda: {"a": "1"},
                ),
                self.ioloop,
            ).result()
            self.assertEqual(resp_get_200.status, 200)
            self.assertEqual(resp_get_200.text, "got:1")

            resp_post_200 = asyncio.run_coroutine_threadsafe(
                _serve(
                    self.klong,
                    SimpleNamespace(method="POST"),
                    KGFnWrapper(self.klong, self.klong('{x?"k"}')),
                    "/p",
                    good_post,
                    is_post=True,
                ),
                self.ioloop,
            ).result()
            self.assertEqual(resp_post_200.status, 200)
            self.assertEqual(resp_post_200.text, "v")

            resp_post_400 = asyncio.run_coroutine_threadsafe(
                _serve(
                    self.klong,
                    SimpleNamespace(method="POST"),
                    KGFnWrapper(self.klong, self.klong('{"ok"}')),
                    "/p",
                    bad_post,
                    is_post=True,
                ),
                self.ioloop,
            ).result()
            self.assertEqual(resp_post_400.status, 400)

            with patch("klongpy.repl.write_stderr"):
                resp_get_500 = asyncio.run_coroutine_threadsafe(
                    _serve(
                        self.klong,
                        SimpleNamespace(method="GET"),
                        fail_handler,
                        "/err",
                        lambda: {},
                    ),
                    self.ioloop,
                ).result()
            self.assertEqual(resp_get_500.status, 500)

            mock_runner = MagicMock()
            mock_runner.cleanup = AsyncMock()
            mock_task = MagicMock()
            fake_handle = WebServerHandle(None, 0, mock_runner, mock_task)
            self.assertEqual(eval_sys_fn_shutdown_web_server(self.klong, fake_handle), 1)
            mock_task.cancel.assert_called_once()
            mock_runner.cleanup.assert_awaited_once()
        finally:
            for h in handlers:
                root.removeHandler(h)
            root.setLevel(old_level)

        self.assertEqual(errors, [])
        self.assertIn("GET route /bad_arity handler function requires arity 1, got 0", records)
        self.assertIn("GET route /bad_call handler cannot be a function call", records)
        self.assertIn("POST route /bad_arity handler function requires arity 1, got 0", records)
        self.assertIn("POST route /bad_call handler cannot be a function call", records)
        self.assertIn("web POST /p: bad request: malformed body", records)
        self.assertIn("shutting down web server", records)

    @requires_strings
    def test_web_server_start_and_stop(self):
        klong = self.klong
        port = self._free_port()

        klong('.py("klongpy.web")')
        klong('index::{x;"hello"}')
        klong('get:::{}')
        klong('get,"/",index')
        klong('post:::{}')
        handle = klong(f'h::.web({port};get;post)')
        self.handle = handle

        async def fetch():
            async with aiohttp.ClientSession() as session:
                async with session.get(f"http://localhost:{port}/") as resp:
                    return await resp.text()

        response = asyncio.run_coroutine_threadsafe(fetch(), self.ioloop).result()
        self.assertEqual(response, "hello")

        asyncio.run_coroutine_threadsafe(handle.shutdown(), self.ioloop).result()

    def test_web_routes_handle_kgcall_and_wrap(self):
        klong = self.klong
        fn_call = KGCall(KGSym("handler"), [], 1)
        ok_handler = KGLambda(lambda x: "ok")
        get_routes = {"/bad": fn_call, "/ok": ok_handler}
        post_routes = {"/bad": fn_call, "/ok": ok_handler}

        def _close_task(coro):
            coro.close()
            return object()

        with patch("klongpy.web.sys_fn_web.asyncio.create_task", side_effect=_close_task):
            handle = eval_sys_fn_create_web_server(klong, 0, get_routes, post_routes)

        self.assertIsNotNone(handle.task)

    def test_web_rejects_function_calls(self):
        klong = self.klong
        fn_call = KGCall(KGSym("handler"), [], 1)
        get_routes = {"/bad": fn_call}
        post_routes = {"/bad": fn_call}

        def _close_task(coro):
            coro.close()
            return object()

        with patch("klongpy.web.sys_fn_web.asyncio.create_task", side_effect=_close_task):
            eval_sys_fn_create_web_server(klong, 0, get_routes, post_routes)
