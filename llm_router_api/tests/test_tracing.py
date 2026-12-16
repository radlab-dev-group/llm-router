"""
Tests for the request id: ``llm_router_api.core.request_context`` and
``llm_router_api.core.tracing``.

Covers id generation and sanitising, the Flask hooks (adoption, echo,
``flask.g``), the log filter and the handler formatter.  No external services.
"""

from __future__ import annotations

import logging
import os
import sys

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

    def test_the_engine_boots_tracing_when_it_is_on(self, monkeypatch):
        """
        ``prepare_flask_app`` is where a provider would be installed.

        ``LLM_ROUTER_TRACING`` is off by default, so the call is what matters
        here, not whether a provider ends up installed.
        """
        from pathlib import Path

        from llm_router_api.core.engine import FlaskEngine

        calls = []
        monkeypatch.setattr(
            tracing,
            "init_tracing",
            lambda *args, **kwargs: calls.append(args) or False,
        )
        engine = FlaskEngine(
            prompts_dir="resources/prompts",
            models_config_path=str(
                Path(__file__).resolve().parents[2]
                / "resources"
                / "configs"
                / "models-config.json"
            ),
        )
        engine.prepare_flask_app()
        assert calls == [()]


# -- The trace: traceparent, and OpenTelemetry -------------------------------

VALID_TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
VALID_TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
VALID_PARENT_ID = "00f067aa0ba902b7"


def _global_provider():
    """
    Return the tracer provider installed process-wide, or ``None``.

    ``get_tracer_provider()`` answers with a proxy when nothing is installed,
    so the module global is read instead.
    """
    import opentelemetry.trace as otel_trace

    return otel_trace.set_tracer_provider.__globals__["_TRACER_PROVIDER"]


@pytest.fixture
def _otel_provider_slot():
    """
    Hand each test its own slot for the global tracer provider.

    ``set_tracer_provider`` is a one-shot: the second call in a process is
    refused with a warning, so without re-arming it every ``init_tracing``
    test after the first would keep the first one's provider.
    """
    import opentelemetry.trace as otel_trace

    module = otel_trace.set_tracer_provider.__globals__
    saved_provider = module["_TRACER_PROVIDER"]
    saved_done = module["_TRACER_PROVIDER_SET_ONCE"]._done
    module["_TRACER_PROVIDER"] = None
    module["_TRACER_PROVIDER_SET_ONCE"]._done = False
    yield
    module["_TRACER_PROVIDER"] = saved_provider
    module["_TRACER_PROVIDER_SET_ONCE"]._done = saved_done


class TestParseTraceparent:
    @pytest.mark.parametrize(
        "value,trace_id,parent_id",
        [
            (VALID_TRACEPARENT, VALID_TRACE_ID, VALID_PARENT_ID),
            (VALID_TRACEPARENT.upper(), VALID_TRACE_ID, VALID_PARENT_ID),
            (f"  {VALID_TRACEPARENT}  ", VALID_TRACE_ID, VALID_PARENT_ID),
            (
                "ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00",
                VALID_TRACE_ID,
                VALID_PARENT_ID,
            ),
            (
                "00-00000000000000000000000000000001-00f067aa0ba902b7-01",
                "0" * 31 + "1",
                VALID_PARENT_ID,
            ),
        ],
    )
    def test_accepted(self, value, trace_id, parent_id):
        version, parsed_trace, parsed_parent, flags = tracing.parse_traceparent(
            value
        )
        assert (version, parsed_trace, parsed_parent, flags) == (
            value.strip()[:2].lower(),
            trace_id,
            parent_id,
            value.strip()[-2:].lower(),
        )

    @pytest.mark.parametrize(
        "value",
        [
            None,
            "",
            42,
            ["00"],
            VALID_TRACEPARENT[:-3],
            "4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e47-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-0z",
            "00-" + "0" * 32 + "-00f067aa0ba902b7-01",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-" + "0" * 16 + "-01",
            f"{VALID_TRACEPARENT} extra",
            f"traceparent={VALID_TRACEPARENT}",
        ],
    )
    def test_rejected(self, value):
        assert tracing.parse_traceparent(value) is None

    def test_a_lowercase_header_is_normalised(self):
        assert tracing.parse_traceparent(VALID_TRACEPARENT.upper()) == (
            "00",
            VALID_TRACE_ID,
            VALID_PARENT_ID,
            "01",
        )


class TestTraceparentFromHeaders:
    def test_dict(self):
        headers = {tracing.TRACEPARENT_HEADER: VALID_TRACEPARENT}
        assert tracing.traceparent_from_headers(headers) == (
            "00",
            VALID_TRACE_ID,
            VALID_PARENT_ID,
            "01",
        )

    def test_flask_headers(self):
        app = _app()
        with app.test_request_context(headers={"traceparent": VALID_TRACEPARENT}):
            from flask import request

            assert tracing.traceparent_from_headers(request.headers) == (
                "00",
                VALID_TRACE_ID,
                VALID_PARENT_ID,
                "01",
            )

    def test_absent(self):
        assert tracing.traceparent_from_headers({"X-Request-ID": "abc"}) is None

    def test_none_headers(self):
        assert tracing.traceparent_from_headers(None) is None

    def test_object_without_get(self):
        assert tracing.traceparent_from_headers(object()) is None


class TestTraceContext:
    def test_no_headers(self):
        assert tracing.trace_context(None) is None

    def test_headers_without_a_traceparent(self):
        assert tracing.trace_context({"X-Request-ID": "abc"}) is None

    def test_object_without_get(self):
        assert tracing.trace_context(object()) is None

    def test_a_valid_header_yields_the_callers_span(self):
        import opentelemetry.trace as otel_trace

        context = tracing.trace_context(
            {tracing.TRACEPARENT_HEADER: VALID_TRACEPARENT}
        )
        assert context is not None
        span_context = otel_trace.get_current_span(context).get_span_context()
        assert span_context.trace_id == int(VALID_TRACE_ID, 16)
        assert span_context.span_id == int(VALID_PARENT_ID, 16)
        assert span_context.is_remote


class _FakeTracer:
    """Records what was asked for, and whether the span was closed again."""

    def __init__(self):
        self.calls = []
        self.span = object()
        self.closed = False

    def start_as_current_span(self, name, attributes=None, context=None):
        from contextlib import contextmanager

        self.calls.append((name, attributes, context))
        tracer = self

        @contextmanager
        def _span():
            try:
                yield tracer.span
            finally:
                tracer.closed = True

        return _span()


class TestStartSpan:
    def test_yields_the_span(self, monkeypatch):
        tracer = _FakeTracer()
        monkeypatch.setattr(tracing, "_tracer", lambda: tracer)
        with tracing.start_span("llm-router.chat", {"model": "gpt-4o"}) as span:
            assert span is tracer.span
        assert tracer.calls == [("llm-router.chat", {"model": "gpt-4o"}, None)]
        assert tracer.closed

    def test_the_context_is_passed_on(self, monkeypatch):
        tracer = _FakeTracer()
        monkeypatch.setattr(tracing, "_tracer", lambda: tracer)
        with tracing.start_span("chat", context="CTX") as span:
            assert span is tracer.span
        assert tracer.calls == [("chat", {}, "CTX")]

    def test_no_tracer_yields_none(self, monkeypatch):
        monkeypatch.setattr(tracing, "_tracer", lambda: None)
        with tracing.start_span("chat") as span:
            assert span is None

    def test_an_exception_keeps_propagating(self, monkeypatch):
        tracer = _FakeTracer()
        monkeypatch.setattr(tracing, "_tracer", lambda: tracer)
        with pytest.raises(ValueError):
            with tracing.start_span("chat"):
                raise ValueError("boom")
        assert tracer.closed

    def test_without_a_provider_the_span_is_invalid(self):
        with tracing.start_span("chat") as span:
            assert span is not None
            assert span.get_span_context().is_valid is False


class TestInitTracing:
    def test_off_by_default(self, _otel_provider_slot):
        """``init_tracing()`` with no arguments follows the environment."""
        assert tracing.init_tracing() is False

    def test_disabled_returns_false(self, _otel_provider_slot):
        assert tracing.init_tracing(enabled=False) is False
        assert _global_provider() is None

    def test_enabled_without_an_exporter_installs_a_provider(
        self, _otel_provider_slot
    ):
        assert (
            tracing.init_tracing(enabled=True, exporter="none", service_name="svc")
            is True
        )
        provider = _global_provider()
        assert provider is not None
        assert provider.resource.attributes["service.name"] == "svc"
        with tracing.start_span("chat") as span:
            assert span.get_span_context().is_valid is True

    def test_the_service_name_comes_from_the_environment(
        self, _otel_provider_slot, monkeypatch
    ):
        from llm_router_api.base import constants as constants_mod

        monkeypatch.setattr(constants_mod, "TRACING_SERVICE_NAME", "from-env")
        assert tracing.init_tracing(enabled=True, exporter="none") is True
        provider = _global_provider()
        assert provider.resource.attributes["service.name"] == "from-env"

    def test_a_console_exporter(self, _otel_provider_slot):
        assert (
            tracing.init_tracing(
                enabled=True, exporter="CONSOLE", service_name="console-svc"
            )
            is True
        )
        with tracing.start_span("chat", {"a": 1}) as span:
            assert span.get_span_context().is_valid is True
        # Flush now rather than at interpreter exit, once stdout is closed.
        _global_provider().shutdown()

    def test_the_otlp_exporter_is_optional(
        self, _otel_provider_slot, monkeypatch, caplog
    ):
        """
        The OTLP exporter ships in its own distribution.

        Missing it must not cost the spans: the provider is installed and the
        warning says why nothing is exported.
        """
        caplog.set_level(logging.INFO, logger="llm_router_api.core.tracing")
        monkeypatch.setitem(sys.modules, "opentelemetry.exporter", None)
        monkeypatch.setitem(
            sys.modules,
            "opentelemetry.exporter.otlp.proto.http.trace_exporter",
            None,
        )
        assert (
            tracing.init_tracing(
                enabled=True,
                exporter="otlp",
                endpoint="http://collector:4318/v1/traces",
            )
            is True
        )
        assert _global_provider() is not None
        assert any(
            "otlp exporter unavailable" in record.message
            for record in caplog.records
        )

    def test_an_unknown_exporter_records_without_exporting(
        self, _otel_provider_slot, caplog
    ):
        caplog.set_level(logging.WARNING, logger="llm_router_api.core.tracing")
        assert tracing.init_tracing(enabled=True, exporter="jaeger") is True
        assert any(
            "Unknown jaeger exporter" in record.message for record in caplog.records
        )

    def test_a_missing_sdk_is_not_an_error(
        self, _otel_provider_slot, monkeypatch, caplog
    ):
        """
        OpenTelemetry is not a dependency, so the SDK may be absent.

        Then tracing is off in all but name: the request id, the log stamps and
        the ``traceparent`` continuation still work, and the log says which.
        """
        caplog.set_level(logging.INFO, logger="llm_router_api.core.tracing")
        monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace", None)
        assert tracing.init_tracing(enabled=True) is False
        assert any(
            "opentelemetry-sdk is not" in record.message for record in caplog.records
        )

    def test_spans_are_recorded_and_exported(self, _otel_provider_slot, monkeypatch):
        """
        A provider that exports is the point of the whole thing.

        The processor is swapped for an in-memory one so the assertion is on
        the recorded span rather than on a collector somewhere.
        """
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        exporter = InMemorySpanExporter()
        monkeypatch.setattr(
            tracing,
            "_span_processor",
            lambda kind, endpoint: BatchSpanProcessor(exporter),
        )
        assert tracing.init_tracing(enabled=True, exporter="otlp") is True
        with tracing.start_span("llm-router.chat", {"llm.model": "gpt-4o"}) as span:
            assert span.get_span_context().is_valid is True
        provider = _global_provider()
        provider.shutdown()

        finished = exporter.get_finished_spans()
        assert [item.name for item in finished] == ["llm-router.chat"]
        assert finished[0].attributes["llm.model"] == "gpt-4o"
        assert provider.resource.attributes["service.name"] == "llm-router"


class TestTraceparentInFlask:
    """The parsed ``traceparent`` lands on ``flask.g`` for the endpoints."""

    @staticmethod
    def _trace_app():
        app = _app()

        @app.route("/trace")
        def trace_route():
            traceparent = getattr(g, "traceparent", None)
            return {"traceparent": list(traceparent) if traceparent else None}

        return app

    def test_a_valid_header_is_stashed_on_g(self):
        client = self._trace_app().test_client()
        response = client.get("/trace", headers={"traceparent": VALID_TRACEPARENT})
        assert response.get_json()["traceparent"] == [
            "00",
            VALID_TRACE_ID,
            VALID_PARENT_ID,
            "01",
        ]

    def test_the_id_survives_alongside_it(self):
        client = self._trace_app().test_client()
        response = client.get(
            "/trace",
            headers={"traceparent": VALID_TRACEPARENT, "X-Request-ID": "both"},
        )
        assert response.headers[tracing.REQUEST_ID_HEADER] == "both"
        assert response.get_json()["traceparent"][1] == VALID_TRACE_ID

    def test_absent(self):
        client = self._trace_app().test_client()
        response = client.get("/trace")
        assert response.get_json()["traceparent"] is None

    def test_a_malformed_header_is_ignored(self):
        client = self._trace_app().test_client()
        response = client.get("/trace", headers={"traceparent": "nonsense"})
        assert response.get_json()["traceparent"] is None


class TestTraceContextFallbacks:
    def test_missing_opentelemetry_degrades_to_none(self, monkeypatch):
        """No SDK installed → the extraction answers None instead of raising."""
        monkeypatch.setitem(sys.modules, "opentelemetry", None)
        assert (
            tracing.trace_context({tracing.TRACEPARENT_HEADER: VALID_TRACEPARENT})
            is None
        )

    def test_broken_extraction_degrades_to_none(self, monkeypatch):
        """An exploding ``propagate.extract`` is logged and swallowed."""
        from unittest import mock

        from opentelemetry import propagate

        monkeypatch.setattr(
            propagate, "extract", mock.Mock(side_effect=RuntimeError("boom"))
        )
        assert (
            tracing.trace_context({tracing.TRACEPARENT_HEADER: VALID_TRACEPARENT})
            is None
        )


class TestOtlpSpanProcessorWithFakeExporter:
    def test_otlp_exporter_is_used_when_present(self, monkeypatch):
        """The exporter ships separately; a stubbed module proves the wiring."""
        import types
        from unittest import mock as _mock

        package = "opentelemetry.exporter"
        created = []

        def _stub(name):
            module = types.ModuleType(name)
            created.append(name)
            monkeypatch.setitem(sys.modules, name, module)
            return module

        for name in (
            package,
            f"{package}.otlp",
            f"{package}.otlp.proto",
            f"{package}.otlp.proto.http",
        ):
            _stub(name)
        exporter_mod = _stub(f"{package}.otlp.proto.http.trace_exporter")

        def _make_exporter(endpoint=None):
            return _mock.Mock()

        exporter_mod.OTLPSpanExporter = _make_exporter

        processor = tracing._span_processor("otlp", "http://x")
        assert processor is not None


class TestTracerFallback:
    def test_missing_opentelemetry_degrades_to_none(self, monkeypatch):
        """Without the SDK the tracer is None; correlation still works."""
        monkeypatch.setitem(sys.modules, "opentelemetry", None)
        assert tracing._tracer() is None
