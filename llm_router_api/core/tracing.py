"""
llm_router_api.core.tracing

Request correlation: the id a request is known by, and the trace it belongs to.

A request that fails somewhere inside the router is only traceable if the same
identifier appears in the client's hands, in the logs of every component it
passed through, and — when a tracer is configured — in the spans of the whole
call graph.  None of that existed: an endpoint object is built once and shared
by every concurrent request, so a per-request value on ``self`` belongs to
whichever request wrote it last, and nothing else named a request at all.

Three things, in the order they happen:

1. **The id.** :func:`install_request_context` takes ``X-Request-ID`` off the
   incoming request (or mints one), puts it in the
   :mod:`~llm_router_api.core.request_context` context variable and echoes it
   on the response.  A client that sent its own gets it back; one that did not
   learns the handle to quote next time.
2. **The logs.** :class:`RequestIdFilter` stamps every log record with the id
   of the request in flight, and the install splices ``%(request_id)s`` into
   the handlers that do not carry it yet — so one grep by id returns the whole
   request.
3. **The trace.** A W3C ``traceparent`` is parsed and continued, so the router
    joins the trace of whoever called it instead of starting a new one.  With
    `OpenTelemetry <https://opentelemetry.io>`_ installed and
    ``LLM_ROUTER_TRACING`` on, :func:`init_tracing` boots a provider and
    :func:`start_span` records spans into it; without it, everything here still
    works and the trace context is only carried, not created.
"""

from __future__ import annotations

import re
import logging

from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional, Tuple

from llm_router_api.core import request_context

logger = logging.getLogger(__name__)

#: Header the router reads a request id from, and the one it writes back.
REQUEST_ID_HEADER = "X-Request-ID"

#: Aliases accepted on the way in, in the order they are preferred.  Clients
#: behind an API gateway often name the id whatever their gateway calls it.
REQUEST_ID_HEADERS = (REQUEST_ID_HEADER, "X-Correlation-Id", "X-Request-Id")

#: W3C ``traceparent`` — ``version-trace_id-parent_id-flags``.
TRACEPARENT_HEADER = "traceparent"

#: W3C ``tracestate``, carried along with ``traceparent``.
TRACESTATE_HEADER = "tracestate"

#: A parsed ``traceparent``: version, trace id, parent (span) id, flags.
TraceParent = Tuple[str, str, str, str]

_TRACEPARENT_PATTERN = re.compile(
    r"^(?P<version>[0-9a-f]{2})"
    r"-(?P<trace_id>[0-9a-f]{32})"
    r"-(?P<parent_id>[0-9a-f]{16})"
    r"-(?P<flags>[0-9a-f]{2})$"
)

#: How the request id is rendered when there is no request in flight.
NO_REQUEST_ID = "-"


class RequestIdFilter(logging.Filter):
    """
    Stamp every log record with the id of the request in flight.

    A filter, not a formatter: the record is produced deep inside the router,
    long before a handler decides how to write it, and the id is only known
    from the context variable.  The attribute is set unconditionally (to
    :data:`NO_REQUEST_ID` outside a request), which is what lets a formatter
    use ``%(request_id)s`` without blowing up on a background thread.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """
        Attach ``record.request_id`` and always let the record through.

        Parameters
        ----------
        record : logging.LogRecord
            The record about to be handled.

        Returns
        -------
        bool
            Always ``True`` — this filter never drops anything.
        """

        record.request_id = request_context.current_request_id() or NO_REQUEST_ID
        return True


def request_id_from_headers(headers: Any) -> Optional[str]:
    """
    Return the request id a client sent, if any.

    Parameters
    ----------
    headers : Any
        Anything with ``.get()`` — a Flask ``EnvironHeaders``, a dict.

    Returns
    -------
    Optional[str]
        The first usable id among :data:`REQUEST_ID_HEADERS`, or ``None``.
    """
    if headers is None:
        return None
    get = getattr(headers, "get", None)
    if get is None:
        return None
    for name in REQUEST_ID_HEADERS:
        ident = request_context.sanitize_request_id(get(name))
        if ident is not None:
            return ident
    return None


def parse_traceparent(value: Optional[str]) -> Optional[TraceParent]:
    """
    Parse a W3C ``traceparent`` header.

    Both id fields are checked for "not all zeroes" the way the specification
    requires, so a malformed header from a broken proxy continues nothing
    instead of joining an invalid trace.

    Parameters
    ----------
    value : Optional[str]
        Header value, e.g. ``00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01``.

    Returns
    -------
    Optional[TraceParent]
        ``(version, trace_id, parent_id, flags)``, or ``None``.
    """
    if not value or not isinstance(value, str):
        return None
    match = _TRACEPARENT_PATTERN.match(value.strip().lower())
    if match is None:
        return None
    version, trace_id, parent_id, flags = match.group(
        "version", "trace_id", "parent_id", "flags"
    )
    if trace_id == "0" * 32 or parent_id == "0" * 16:
        return None
    return version, trace_id, parent_id, flags


def traceparent_from_headers(headers: Any) -> Optional[TraceParent]:
    """
    Return the ``traceparent`` a caller sent, parsed.

    Parameters
    ----------
    headers : Any
        Anything with ``.get()``.

    Returns
    -------
    Optional[TraceParent]
        The parsed header, or ``None`` when absent or malformed.
    """
    if headers is None:
        return None
    get = getattr(headers, "get", None)
    if get is None:
        return None
    return parse_traceparent(get(TRACEPARENT_HEADER))


def trace_context(headers: Any) -> Optional[Any]:
    """
    Return the OpenTelemetry context *headers* describe.

    This is what makes the router join the caller's trace rather than start a
    second one: the context is handed to :func:`start_span`, which then parents
    its span under the caller's.  ``None`` when OpenTelemetry is not installed
    or the headers carry no usable ``traceparent``.

    Parameters
    ----------
    headers : Any
        Anything with ``.get()`` — the incoming request headers.

    Returns
    -------
    Optional[Any]
        An OpenTelemetry ``Context``, or ``None``.
    """
    if traceparent_from_headers(headers) is None:
        return None
    try:
        from opentelemetry import propagate
    except Exception:
        return None
    try:
        return propagate.extract(dict(headers))
    except Exception:
        logger.debug("[tracing] traceparent extraction failed", exc_info=True)
        return None


def _formatter_with_request_id(handler: logging.Handler) -> logging.Handler:
    """
    Give *handler* a formatter that prints the request id.

    The existing format is kept and the id appended; a handler that already
    prints it is left alone.  ``defaults`` fills the field for records that
    never went through :class:`RequestIdFilter` (a startup message, say).

    Parameters
    ----------
    handler : logging.Handler
        A handler of the root logger.

    Returns
    -------
    logging.Handler
        The same handler, with a new formatter when one was needed.
    """
    current = handler.formatter
    fmt = getattr(current, "_fmt", None)
    if fmt is None or "request_id" in fmt:
        return handler
    try:
        handler.setFormatter(
            logging.Formatter(
                fmt=f"{fmt} [request_id=%(request_id)s]",
                datefmt=getattr(current, "datefmt", None),
                defaults={"request_id": NO_REQUEST_ID},
            )
        )
    except TypeError:  # pragma: no cover - Python without ``defaults``
        pass
    return handler


def install_request_context(
    flask_app: Any,
    log_format: bool = True,
    root_logger: Optional[logging.Logger] = None,
) -> Any:
    """
    Correlate every request with an id, on the wire and in the logs.

    Installed once at startup, ahead of the other ``before_request`` hooks so
    that an auth failure is already stamped with the id that answers it.

    Parameters
    ----------
    flask_app : Any
        The Flask application to instrument.
    log_format : bool, default True
        Splice ``%(request_id)s`` into the root handlers' formats.
    root_logger : Optional[logging.Logger], default None
        Logger whose handlers get the filter; ``logging.getLogger()`` by
        default — which is where ``prepare_logger(use_default_config=True)``
        puts the console and file handlers.

    Returns
    -------
    Any
        The Flask application.
    """
    from flask import g, request

    root = root_logger or logging.getLogger()
    if not any(isinstance(found, RequestIdFilter) for found in root.filters):
        root.addFilter(RequestIdFilter())
    for handler in root.handlers:
        if not any(isinstance(found, RequestIdFilter) for found in handler.filters):
            handler.addFilter(RequestIdFilter())
        if log_format:
            _formatter_with_request_id(handler)

    @flask_app.before_request
    def _start_request_id() -> None:  # pragma: no cover - exercised through the app
        ident = request_context.start_request_id(
            request_id_from_headers(request.headers)
        )
        g.request_id = ident
        trace = traceparent_from_headers(request.headers)
        if trace is not None:
            g.traceparent = trace
        return None

    @flask_app.after_request
    def _echo_request_id(
        response: Any,
    ) -> Any:  # pragma: no cover - exercised through the app
        ident = request_context.current_request_id()
        if ident:
            # Echo what the client sent, or tell it what we called the request.
            response.headers[REQUEST_ID_HEADER] = ident
        return response

    return flask_app


# -- OpenTelemetry (optional) ------------------------------------------------


def init_tracing(
    enabled: Optional[bool] = None,
    service_name: Optional[str] = None,
    exporter: Optional[str] = None,
    endpoint: Optional[str] = None,
) -> bool:
    """
    Boot an OpenTelemetry ``TracerProvider``, when one can be.

    Called at startup when ``LLM_ROUTER_TRACING`` is on.  OpenTelemetry is not
    a dependency, so a missing SDK is not an error: the request id, the log
    stamps and the ``traceparent`` continuation all work without it, and only
    the spans are missing.  Running under ``opentelemetry-instrument`` (or
    setting a provider yourself) is the other way to get spans, and
    ``TRACING_EXPORTER=none`` leaves such a provider alone.

    Parameters
    ----------
    enabled : Optional[bool], default None
        Overrides ``LLM_ROUTER_TRACING``; defaults to it.
    service_name : Optional[str], default None
        ``service.name`` of the resource; defaults to
        ``LLM_ROUTER_TRACING_SERVICE_NAME``.
    exporter : Optional[str], default None
        ``otlp`` / ``console`` / ``none``; defaults to ``LLM_ROUTER_TRACING_EXPORTER``.
    endpoint : Optional[str], default None
        OTLP/HTTP endpoint; defaults to ``LLM_ROUTER_TRACING_OTLP_ENDPOINT``.

    Returns
    -------
    bool
        ``True`` when a provider is now installed.
    """
    from llm_router_api.base import constants as _constants

    if enabled is None:
        enabled = bool(getattr(_constants, "TRACING_ENABLED", False))
    if not enabled:
        return False
    # Every setting below is read with a default and then used as text, so a
    # variable set to None in the environment reads as the default rather than
    # as a crash three frames later.
    declared_service = service_name or getattr(
        _constants, "TRACING_SERVICE_NAME", "llm-router"
    )
    service = str(declared_service or "")
    declared_kind = exporter or getattr(_constants, "TRACING_EXPORTER", "otlp")
    kind = str(declared_kind or "").strip().lower()
    url = str(endpoint or getattr(_constants, "TRACING_OTLP_ENDPOINT", "") or "")

    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry import trace as otel_trace
    except Exception as exc:
        logger.info(
            "[tracing] LLM_ROUTER_TRACING is on but opentelemetry-sdk is not "
            "installed (%s) — request ids and traceparent continuation still "
            "work, no spans are recorded",
            exc,
        )
        return False

    if kind != "none":
        try:
            processor = _span_processor(kind, url)
        except Exception as exc:
            logger.warning(
                "[tracing] %s exporter unavailable (%s) — spans are recorded "
                "but not exported",
                kind,
                exc,
            )
            processor = None
    else:
        processor = None

    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    if processor is not None:
        provider.add_span_processor(processor)
    otel_trace.set_tracer_provider(provider)
    logger.info(
        "[tracing] OpenTelemetry tracing enabled (service=%s exporter=%s)",
        service,
        kind,
    )
    return True


def _span_processor(kind: str, endpoint: str) -> Optional[Any]:
    """
    Build the span processor for *kind*.

    Parameters
    ----------
    kind : str
        ``otlp`` or ``console``.
    endpoint : str
        OTLP/HTTP endpoint, for ``otlp``.

    Returns
    -------
    Optional[Any]
        A ``SpanProcessor``, or ``None`` when the exporter cannot be built.
    """
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    if kind == "console":
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter

        return BatchSpanProcessor(ConsoleSpanExporter())
    if kind == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor as _BSP

        return _BSP(OTLPSpanExporter(endpoint=endpoint))
    logger.warning("[tracing] Unknown %s exporter; spans are not exported", kind)
    return None


@contextmanager
def start_span(
    name: str,
    attributes: Optional[Dict[str, Any]] = None,
    context: Optional[Any] = None,
) -> Iterator[Optional[Any]]:
    """
    Record a span, when a tracer is configured.

    A no-op without OpenTelemetry: the body runs either way and yields ``None``,
    so callers never check whether tracing is on.

    The tracer is the **global** one, so running under ``opentelemetry-instrument``
    is enough — no bootstrapping here.  ``context`` is what
    :func:`trace_context` returns, and it is what parents this span under the
    caller's instead of starting a new trace.

    An exception raised in the body is recorded on the span by OpenTelemetry
    itself and keeps propagating, so the caller's own error handling is
    untouched.

    Parameters
    ----------
    name : str
        Span name.
    attributes : Optional[Dict[str, Any]], default None
        Attributes to set on the span.
    context : Optional[Any], default None
        OpenTelemetry context to continue (see :func:`trace_context`).

    Yields
    -------
    Optional[Any]
        The ``Span``, or ``None`` when no tracer is configured.
    """
    tracer = _tracer()
    if tracer is None:
        yield None
        return
    kwargs = {"attributes": attributes or {}}
    if context is not None:
        kwargs["context"] = context
    with tracer.start_as_current_span(name, **kwargs) as span:
        yield span


def _tracer() -> Optional[Any]:
    """
    Return the global tracer, or ``None`` when OpenTelemetry is absent.

    Resolved lazily and not cached: the provider may be installed after the
    first request, and ``get_tracer`` is a lookup once it is.

    Returns
    -------
    Optional[Any]
        ``opentelemetry.trace.get_tracer(__name__)``, or ``None``.
    """
    try:
        from opentelemetry import trace as otel_trace
    except Exception:
        return None  # not installed — correlation still works
    return otel_trace.get_tracer(__name__)
