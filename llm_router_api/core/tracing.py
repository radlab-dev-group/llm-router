"""
llm_router_api.core.tracing

Request correlation: the id a request is known by.

A request that fails somewhere inside the router is only traceable if the same
identifier appears in the client's hands, in the logs of every component it
passed through, and — when a tracer is configured — in the spans of the whole
call graph.  None of that existed: an endpoint object is built once and shared
by every concurrent request, so a per-request value on ``self`` belongs to
whichever request wrote it last, and nothing else named a request at all.

Two things, in the order they happen:

1. **The id.** :func:`install_request_context` takes ``X-Request-ID`` off the
   incoming request (or mints one), puts it in the
   :mod:`~llm_router_api.core.request_context` context variable and echoes it
   on the response.  A client that sent its own gets it back; one that did not
   learns the handle to quote next time.
2. **The logs.** :class:`RequestIdFilter` stamps every log record with the id
   of the request in flight, and the install splices ``%(request_id)s`` into
   the handlers that do not carry it yet — so one grep by id returns the whole
   request.
"""

from __future__ import annotations

import logging

from typing import Any, Optional

from llm_router_api.core import request_context

logger = logging.getLogger(__name__)

#: Header the router reads a request id from, and the one it writes back.
REQUEST_ID_HEADER = "X-Request-ID"

#: Aliases accepted on the way in, in the order they are preferred.  Clients
#: behind an API gateway often name the id whatever their gateway calls it.
REQUEST_ID_HEADERS = (REQUEST_ID_HEADER, "X-Correlation-Id", "X-Request-Id")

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
    def _start_request_id():  # pragma: no cover - exercised through the app
        ident = request_context.start_request_id(
            request_id_from_headers(request.headers)
        )
        g.request_id = ident
        return None

    @flask_app.after_request
    def _echo_request_id(response):  # pragma: no cover - exercised through the app
        ident = request_context.current_request_id()
        if ident:
            # Echo what the client sent, or tell it what we called the request.
            response.headers[REQUEST_ID_HEADER] = ident
        return response

    return flask_app
