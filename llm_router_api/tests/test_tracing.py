"""
Tests for the request id: ``llm_router_api.core.request_context`` and
``llm_router_api.core.tracing``.

Covers id generation and sanitising, the Flask hooks (adoption, echo,
``flask.g``), the log filter and the handler formatter.  No external services.
"""

from __future__ import annotations

import logging
import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

import pytest  # noqa: E402
from flask import Flask, g  # noqa: E402

from llm_router_api.core import request_context  # noqa: E402
from llm_router_api.core import tracing  # noqa: E402
from llm_router_api.core.request_context import (  # noqa: E402
    REQUEST_ID_MAX_LENGTH,
    current_request_id,
    new_request_id,
    sanitize_request_id,
    start_request_id,
)


@pytest.fixture(autouse=True)
def _clean_request_id():
    """Leave no id behind for the next test."""
    request_context.request_id.set(None)
    yield
    request_context.request_id.set(None)


def _app(routes=True):
    app = Flask(__name__)
    tracing.install_request_context(
        app, root_logger=logging.getLogger("test-tracing")
    )
    if routes:

        @app.route("/ping")
        def ping():
            return {"ok": True}

        @app.route("/boom")
        def boom():
            from flask import abort

            abort(500)

    return app


class TestNewRequestId:
    def test_is_32_hex_chars(self):
        assert len(new_request_id()) == 32
        assert int(new_request_id(), 16) >= 0

    def test_unique(self):
        assert new_request_id() != new_request_id()


class TestSanitizeRequestId:
    @pytest.mark.parametrize(
        "value",
        [
            "abc-123",
            "abc_123",
            "abc.123",
            "a" * REQUEST_ID_MAX_LENGTH,
            "  trimmed  ",
            "0",
        ],
    )
    def test_accepted(self, value):
        assert sanitize_request_id(value) == value.strip()

    @pytest.mark.parametrize(
        "value",
        [
            None,
            "",
            "   ",
            1234,
            ["abc"],
            "a" * (REQUEST_ID_MAX_LENGTH + 1),
            " leading space is fine, trailing too",
            "-starts-with-dash",
            ".starts-with-dot",
            "injected\nX-Other: 1",
            "tab\tseparated",
            "colon:separated",
        ],
    )
    def test_rejected(self, value):
        assert sanitize_request_id(value) is None


class TestStartRequestId:
    def test_generates_when_absent(self):
        ident = start_request_id()
        assert len(ident) == 32
        assert current_request_id() == ident

    def test_adopts_a_client_id(self):
        assert start_request_id("req-42") == "req-42"
        assert current_request_id() == "req-42"

    def test_replaces_an_unusable_id(self):
        ident = start_request_id("bad\nid")
        assert ident != "bad\nid"
        assert current_request_id() == ident

    def test_default_is_none_outside_a_request(self):
        assert current_request_id() is None


class TestRequestIdFromHeaders:
    def test_none_headers(self):
        assert tracing.request_id_from_headers(None) is None

    def test_absent(self):
        assert tracing.request_id_from_headers({}) is None

    def test_reads_the_header(self):
        assert tracing.request_id_from_headers({"X-Request-ID": "req-1"}) == "req-1"

    def test_correlation_alias(self):
        assert (
            tracing.request_id_from_headers({"X-Correlation-Id": "corr-1"})
            == "corr-1"
        )

    def test_request_id_wins_over_the_alias(self):
        headers = {"X-Request-ID": "req-1", "X-Correlation-Id": "corr-1"}
        assert tracing.request_id_from_headers(headers) == "req-1"

    def test_garbage_falls_through_to_the_next(self):
        headers = {"X-Request-ID": "bad id", "X-Correlation-Id": "corr-2"}
        assert tracing.request_id_from_headers(headers) == "corr-2"

    def test_object_without_get(self):
        assert tracing.request_id_from_headers(object()) is None

    def test_flask_headers(self):
        app = _app(routes=False)
        with app.test_request_context("/ping", headers={"X-Request-ID": "req-9"}):
            from flask import request

            assert tracing.request_id_from_headers(request.headers) == "req-9"


class TestRequestIdFilter:
    def test_stamps_a_record_inside_a_request(self):
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "hi", (), None)
        request_context.start_request_id("req-log")
        assert tracing.RequestIdFilter().filter(record) is True
        assert record.request_id == "req-log"

    def test_renders_a_placeholder_outside_a_request(self):
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "hi", (), None)
        tracing.RequestIdFilter().filter(record)
        assert record.request_id == tracing.NO_REQUEST_ID

    def test_a_formatter_can_use_it(self):
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "hi", (), None)
        record.request_id = "req-fmt"
        text = logging.Formatter("%(message)s %(request_id)s").format(record)
        assert text == "hi req-fmt"


class _CollectingHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(self.format(record))


class TestInstallRequestContext:
    def test_response_carries_the_generated_id(self):
        client = _app().test_client()
        response = client.get("/ping")
        ident = response.headers.get(tracing.REQUEST_ID_HEADER)
        assert ident and len(ident) == 32

    def test_a_client_id_is_echoed(self):
        client = _app().test_client()
        response = client.get("/ping", headers={"X-Request-ID": "req-echo"})
        assert response.headers[tracing.REQUEST_ID_HEADER] == "req-echo"

    def test_an_injected_id_is_replaced(self):
        client = _app().test_client()
        response = client.get("/ping", headers={"X-Request-ID": "req echo"})
        assert response.headers[tracing.REQUEST_ID_HEADER] != "req echo"
        assert len(response.headers[tracing.REQUEST_ID_HEADER]) == 32

    def test_g_carries_the_id(self):
        app = _app(routes=False)

        @app.route("/g")
        def read_g():
            return {"request_id": g.request_id}

        response = app.test_client().get("/g", headers={"X-Request-ID": "req-g"})
        assert response.get_json()["request_id"] == "req-g"

    def test_error_responses_carry_it_too(self):
        """A 500 leaves through the same ``after_request``."""
        client = _app().test_client()
        response = client.get("/boom", headers={"X-Request-ID": "req-500"})
        assert response.status_code == 500
        assert response.headers[tracing.REQUEST_ID_HEADER] == "req-500"

    def test_two_requests_do_not_share_an_id(self):
        client = _app().test_client()
        first = client.get("/ping").headers[tracing.REQUEST_ID_HEADER]
        second = client.get("/ping").headers[tracing.REQUEST_ID_HEADER]
        assert first != second

    def test_log_lines_carry_the_id(self, caplog):
        handler = _CollectingHandler()
        handler.setFormatter(logging.Formatter("%(message)s %(request_id)s"))
        root = logging.getLogger()
        root.handlers = [handler]
        root.filters = []
        try:
            tracing.install_request_context(Flask(__name__), root_logger=root)
            app = _app()
            with caplog.at_level(logging.INFO, logger="test-tracing-lines"):
                app.test_client().get("/ping", headers={"X-Request-ID": "req-line"})
                logging.getLogger("test-tracing-lines").info("inside")
        finally:
            root.handlers = []
        assert any("inside req-line" in line for line in handler.lines)

    def test_the_filter_is_installed_once(self):
        root = logging.getLogger("test-tracing-idempotent")
        root.handlers = [_CollectingHandler()]
        root.filters = []
        try:
            tracing.install_request_context(Flask(__name__), root_logger=root)
            tracing.install_request_context(Flask(__name__), root_logger=root)
            assert len(root.filters) == 1
            assert len(root.handlers[0].filters) == 1
        finally:
            root.handlers = []
            root.filters = []

    def test_a_format_that_already_has_the_id_is_left_alone(self):
        handler = _CollectingHandler()
        handler.setFormatter(logging.Formatter("%(name)s %(request_id)s"))
        tracing.install_request_context(
            Flask(__name__), root_logger=logging.getLogger("test-tracing-fmt-1")
        )
        tracing._formatter_with_request_id(handler)
        assert handler.formatter._fmt == "%(name)s %(request_id)s"

        handler.setFormatter(logging.Formatter("%(message)s"))
        tracing._formatter_with_request_id(handler)
        assert "request_id" in handler.formatter._fmt
        assert handler.formatter._fmt == "%(message)s [request_id=%(request_id)s]"

    def test_log_format_can_be_turned_off(self):
        handler = _CollectingHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        root = logging.getLogger("test-tracing-off")
        root.handlers = [handler]
        try:
            tracing.install_request_context(
                Flask(__name__), log_format=False, root_logger=root
            )
            assert handler.formatter._fmt == "%(message)s"
        finally:
            root.handlers = []


class TestEngineWiring:
    def test_the_engine_installs_it(self, monkeypatch):
        """
        ``prepare_flask_app`` is the only place the hooks get installed.

        Without this a stray edit to the engine would leave every response
        unlabelled and the wiring untested — the hooks are invisible until a
        request goes through a real app.
        """
        from pathlib import Path

        from llm_router_api.core import engine as engine_mod
        from llm_router_api.core.engine import FlaskEngine

        installed = []
        original = tracing.install_request_context

        def _spy(app, **kwargs):
            installed.append(app)
            return original(app, **kwargs)

        monkeypatch.setattr(tracing, "install_request_context", _spy)
        engine = FlaskEngine(
            prompts_dir="resources/prompts",
            models_config_path=str(
                Path(__file__).resolve().parents[2]
                / "resources"
                / "configs"
                / "models-config.json"
            ),
        )
        app = engine.prepare_flask_app()
        assert installed == [app]

        client = app.test_client()
        echoed = client.get("/v1/models", headers={"X-Request-ID": "engine-1"})
        assert echoed.headers[tracing.REQUEST_ID_HEADER] == "engine-1"
