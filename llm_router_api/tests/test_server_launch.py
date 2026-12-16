"""
The launch helpers of ``core.server`` and ``rest_api``: the shutdown-hook
installer, the Flask logger hand-off, the three server runners driven behind
fake ``gunicorn``/``waitress`` modules, and ``rest_api``'s dual logging with
its ``__main__`` entry.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import runpy
import signal
import sys
import types

os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

import pytest  # noqa: E402
from flask import Flask  # noqa: E402

import llm_router_api.core.server as server_mod  # noqa: E402
import llm_router_api.rest_api as rest_mod  # noqa: E402
from llm_router_api.base.constants import (  # noqa: E402
    REST_API_LOG_LEVEL,
    SERVER_WORKER_CLASS_DEFAULT,
)


def _restore_signals() -> None:
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)


class TestInstallShutdownHooks:
    def test_signal_stops_the_engine_and_exits(self):
        engine = SimpleNamespace(stop=mock.Mock())
        server_mod.install_shutdown_hooks(engine)
        try:
            handler = signal.getsignal(signal.SIGTERM)
            with pytest.raises(SystemExit) as ei:
                handler(signal.SIGTERM, None)
            assert ei.value.code == 128 + int(signal.SIGTERM)
            engine.stop.assert_called_once()
        finally:
            _restore_signals()

    def test_install_outside_main_thread_is_ignored(self, monkeypatch):
        def _denied(sig, handler):
            raise ValueError("signal only works in main thread")

        monkeypatch.setattr(server_mod.signal, "signal", _denied)
        server_mod.install_shutdown_hooks(
            SimpleNamespace(stop=mock.Mock())
        )  # no raise


class TestWritesTo:
    def test_variants(self, tmp_path):
        target = tmp_path / "app.log"
        same = mock.Mock(baseFilename=str(target))
        none = mock.Mock(baseFilename=None)
        other = mock.Mock(baseFilename=str(tmp_path / "other.log"))
        assert server_mod._writes_to(same, str(target)) is True
        assert server_mod._writes_to(none, str(target)) is False
        assert server_mod._writes_to(other, str(target)) is False

    def test_realpath_failure(self, monkeypatch, tmp_path):
        handler = mock.Mock(baseFilename=str(tmp_path / "x.log"))
        monkeypatch.setattr(
            server_mod.os.path,
            "realpath",
            mock.Mock(side_effect=OSError("nope")),
        )
        assert server_mod._writes_to(handler, "whatever") is False


class TestEnsureFlaskLoggerHandlers:
    def test_app_logger_already_has_a_file_handler(self, tmp_path):
        app = Flask("edges")
        _ = app.logger  # materialise Flask's default handler
        before = len(app.logger.handlers)
        mine = logging.FileHandler(tmp_path / "x.log")
        app.logger.addHandler(mine)
        server_mod._ensure_flask_logger_handlers(app)
        assert len(app.logger.handlers) == before + 1
        # Flask loggers are *named* loggers: the same name is the same
        # logger object, so the handler has to be taken back out
        app.logger.removeHandler(mine)
        mine.close()

    def test_root_handler_writing_there_blocks_a_second(self, monkeypatch, tmp_path):
        log_file = tmp_path / "app.log"
        monkeypatch.setattr(server_mod, "REST_API_LOG_FILE_NAME", str(log_file))
        root = logging.getLogger()
        root_handler = logging.FileHandler(str(log_file))
        root.addHandler(root_handler)
        try:
            app = Flask("edges")
            before = len(app.logger.handlers)
            server_mod._ensure_flask_logger_handlers(app)
            assert len(app.logger.handlers) == before
        finally:
            root.removeHandler(root_handler)
            root_handler.close()

    def test_dedicated_handler_added(self, monkeypatch, tmp_path):
        log_file = tmp_path / "app.log"
        monkeypatch.setattr(server_mod, "REST_API_LOG_FILE_NAME", str(log_file))
        app = Flask("edges")
        before = len(app.logger.handlers)
        server_mod._ensure_flask_logger_handlers(app)
        assert len(app.logger.handlers) == before + 1
        added = app.logger.handlers[-1]
        assert isinstance(added, logging.handlers.RotatingFileHandler)
        app.logger.removeHandler(added)
        added.close()


class _EngineRecorder:
    """A FlaskEngine stand-in that remembers how it was constructed."""

    def __init__(self, monkeypatch, app, run_exc=None):
        self.app = app
        self.engine_cls = mock.Mock()
        engine = mock.MagicMock()
        engine.prepare_flask_app.return_value = app
        self.engine = engine
        self.engine_cls.return_value = engine
        if run_exc is not None:
            app.run.side_effect = run_exc
        monkeypatch.setattr(server_mod, "FlaskEngine", self.engine_cls)

    @property
    def engine_kwargs(self):
        return self.engine_cls.call_args.kwargs


class TestRunFlaskServer:
    def test_runs_and_wraps_runtime_error(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            server_mod, "REST_API_LOG_FILE_NAME", str(tmp_path / "srv.log")
        )
        app = mock.MagicMock()
        rec = _EngineRecorder(monkeypatch, app)
        try:
            server_mod.run_flask_server("127.0.0.1", 9000, debug=True)
            app.run.assert_called_once_with(host="127.0.0.1", port=9000, debug=True)
            assert rec.engine_kwargs["logger_level"] == "DEBUG"

            # a failing run is wrapped, not swallowed
            app2 = mock.MagicMock()
            rec2 = _EngineRecorder(monkeypatch, app2, run_exc=RuntimeError("bind"))
            with pytest.raises(RuntimeError, match="Failed to run flask server"):
                server_mod.run_flask_server("h", 1)
            assert rec2.engine_kwargs["logger_level"] == REST_API_LOG_LEVEL
        finally:
            _restore_signals()


def _fake_gunicorn(monkeypatch, recorded):
    class _FakeCfg:
        settings = {
            "bind": 1,
            "workers": 1,
            "threads": 1,
            "timeout": 1,
            "loglevel": 1,
            "accesslog": 1,
            "errorlog": 1,
            "keepalive": 1,
            "worker_class": 1,
            "max_requests": 1,
            "max_requests_jitter": 1,
            "graceful_timeout": 1,
        }

        def set(self, key, value):
            recorded[key] = value

    class _FakeBaseApplication:
        def __init__(self):
            self.cfg = _FakeCfg()

        def run(self):
            recorded["ran"] = True
            self.load_config()
            recorded["app"] = self.load()

    gunicorn_mod = types.ModuleType("gunicorn")
    app_mod = types.ModuleType("gunicorn.app")
    base_mod = types.ModuleType("gunicorn.app.base")
    base_mod.BaseApplication = _FakeBaseApplication
    gunicorn_mod.app = app_mod
    app_mod.base = base_mod
    monkeypatch.setitem(sys.modules, "gunicorn", gunicorn_mod)
    monkeypatch.setitem(sys.modules, "gunicorn.app", app_mod)
    monkeypatch.setitem(sys.modules, "gunicorn.app.base", base_mod)


class TestRunGunicornServer:
    def test_options_reach_the_config(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            server_mod, "REST_API_LOG_FILE_NAME", str(tmp_path / "srv.log")
        )
        recorded = {}
        _fake_gunicorn(monkeypatch, recorded)
        app = mock.MagicMock()
        rec = _EngineRecorder(monkeypatch, app)
        try:
            server_mod.run_gunicorn_server(
                "0.0.0.0", 8000, workers=3, threads=5, timeout=30
            )
        finally:
            _restore_signals()
        assert recorded["ran"] is True
        assert recorded["app"] is app
        assert recorded["bind"] == "0.0.0.0:8000"
        assert recorded["workers"] == 3
        assert recorded["threads"] == 5
        assert recorded["timeout"] == 30
        assert recorded["worker_class"] == SERVER_WORKER_CLASS_DEFAULT
        assert rec.engine_kwargs["logger_level"] == REST_API_LOG_LEVEL

    def test_worker_class_and_debug_level(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            server_mod, "REST_API_LOG_FILE_NAME", str(tmp_path / "srv.log")
        )
        recorded = {}
        _fake_gunicorn(monkeypatch, recorded)
        try:
            server_mod.run_gunicorn_server(
                "h", 1, worker_class="gevent", log_level="debug"
            )
            assert recorded["worker_class"] == "gevent"
            rec = mock.Mock()
            # a blank worker class falls back to the threaded default
            recorded.clear()
            server_mod.run_gunicorn_server(
                "h", 1, worker_class="   ", log_level="DEBUG"
            )
            assert recorded["worker_class"] == SERVER_WORKER_CLASS_DEFAULT
        finally:
            _restore_signals()

    def test_missing_gunicorn(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "gunicorn", None)
        with pytest.raises(ImportError, match="Gunicorn is not installed"):
            server_mod.run_gunicorn_server("h", 1)


class TestRunWaitressServer:
    def test_serves(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            server_mod, "REST_API_LOG_FILE_NAME", str(tmp_path / "srv.log")
        )
        app = mock.MagicMock()
        rec = _EngineRecorder(monkeypatch, app)
        serve = mock.Mock()
        waitress_mod = types.ModuleType("waitress")
        waitress_mod.serve = serve
        monkeypatch.setitem(sys.modules, "waitress", waitress_mod)
        try:
            server_mod.run_waitress_server("0.0.0.0", 8000, threads=7)
        finally:
            _restore_signals()
        serve.assert_called_once_with(
            app, host="0.0.0.0", port=8000, threads=7, channel_timeout=300
        )
        assert rec.engine_kwargs["logger_level"] == REST_API_LOG_LEVEL

    def test_missing_waitress(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "waitress", None)
        with pytest.raises(ImportError, match="Waitress is not installed"):
            server_mod.run_waitress_server("h", 1)


class TestSetupDualLogging:
    def _run_with_bare_root(self, monkeypatch, tmp_path, log_to_file):
        monkeypatch.setattr(rest_mod, "LOG_TO_FILE", log_to_file)
        monkeypatch.setattr(
            rest_mod, "REST_API_LOG_FILE_NAME", str(tmp_path / "api.log")
        )
        root = logging.getLogger()
        saved = root.handlers[:]
        saved_level = root.level
        root.handlers.clear()
        try:
            rest_mod._setup_dual_logging()
            return root.handlers[:]
        finally:
            for handler in root.handlers:
                if handler not in saved:
                    handler.close()
            root.handlers[:] = saved
            root.setLevel(saved_level)

    def test_console_and_file(self, monkeypatch, tmp_path):
        handlers = self._run_with_bare_root(monkeypatch, tmp_path, True)
        kinds = [type(h) for h in handlers]
        assert logging.StreamHandler in kinds
        assert logging.handlers.RotatingFileHandler in kinds

    def test_console_only(self, monkeypatch, tmp_path):
        handlers = self._run_with_bare_root(monkeypatch, tmp_path, False)
        kinds = [type(h) for h in handlers]
        assert logging.StreamHandler in kinds
        assert logging.handlers.RotatingFileHandler not in kinds

    def test_existing_handlers_are_not_duplicated(self, monkeypatch):
        root = logging.getLogger()
        saved = root.handlers[:]
        saved_level = root.level
        try:
            rest_mod._setup_dual_logging()
            # pytest's own handlers are the root's: untouched
            assert root.handlers == saved
            assert root.level == getattr(
                logging,
                rest_mod.REST_API_LOG_LEVEL.upper(),
                logging.INFO,
            )
        finally:
            root.handlers[:] = saved
            root.setLevel(saved_level)

    def test_main_entry(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["rest_api.py", "--help"])
        with pytest.raises(SystemExit) as ei:
            runpy.run_module("llm_router_api.rest_api", run_name="__main__")
        assert ei.value.code == 0
