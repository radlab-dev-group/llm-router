"""
Per-request context shared across the request pipeline.

The endpoint object is instantiated once at startup and shared by every
concurrent request, so any per-request value kept on ``self`` belongs to
whichever request wrote it last.  A ``ContextVar`` gives each request
(thread / greenlet) its own value, which is what the readers want.

This module is deliberately dependency-free: both
:mod:`llm_router_api.endpoints.endpoint_i` (which starts the clock) and
:mod:`llm_router_api.endpoints.http_dispatch` (which reads it to bound
failover) import it, so it must not import either of them.
"""

import contextvars
import re
import time
import uuid

from typing import Optional

# Per-request wall-clock start, in ``time.time()`` seconds.  ``None`` means
# "this context has not handled a request attempt yet" - readers must treat it
# as "unknown", never as "zero".
request_start_time: "contextvars.ContextVar[Optional[float]]" = (
    contextvars.ContextVar("llm_router_request_start_time", default=None)
)

#: Id of the request in flight, so that a log line, a metric label and a
#: support ticket can all be pointed at the same request.
request_id: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar(
    "llm_router_request_id", default=None
)

#: Longest accepted request id, in characters.  Generous next to a UUID, and
#: short enough that a client cannot pad a log line with one.
REQUEST_ID_MAX_LENGTH = 128

#: What a request id may be made of.  A client-supplied id ends up in log
#: lines and back out of a response header, so it is *matched*, not trusted:
#: whitespace, a colon or a control character means the id is ours, not
#: theirs.
REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]{0,127}\Z")


def new_request_id() -> str:
    """
    Return a fresh request id.

    Returns
    -------
    str
        32 lowercase hex characters — a UUID without the dashes, which keeps
        ids readable when pasted into a log search.
    """

    return uuid.uuid4().hex


def sanitize_request_id(value: Optional[object]) -> Optional[str]:
    """
    Return *value* when it is a usable request id, else ``None``.

    Parameters
    ----------
    value : Optional[object]
        Whatever a client or a caller handed in.

    Returns
    -------
    Optional[str]
        The stripped id when it is a string within
        :data:`REQUEST_ID_MAX_LENGTH` and matches
        :data:`REQUEST_ID_PATTERN`, else ``None``.
    """

    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or len(candidate) > REQUEST_ID_MAX_LENGTH:
        return None
    if REQUEST_ID_PATTERN.match(candidate) is None:
        return None
    return candidate


def start_request_id(value: Optional[object] = None) -> str:
    """
    Put *value* — or a fresh id — into the request context.

    A client that sends its own id gets it back, which is the point: the
    identifier of a request is only useful if the system that started it can
    find its way through the router's logs too.

    Parameters
    ----------
    value : Optional[object], default None
        Client-supplied id, already sanitized or not; anything unusable is
        replaced by :func:`new_request_id`.

    Returns
    -------
    str
        The id now in the context.
    """

    ident = sanitize_request_id(value) or new_request_id()
    request_id.set(ident)
    return ident


def current_request_id() -> Optional[str]:
    """
    Return the id of the request in flight, or ``None``.

    ``None`` means "no request context" — a background job, a warm-up, a
    test — and callers must render it as such rather than as an empty string.

    Returns
    -------
    Optional[str]
        The request id, or ``None``.
    """

    return request_id.get()


def start_request(now: Optional[float] = None) -> float:
    """
    Mark the beginning of a request and return the timestamp that was set.

    Called once per incoming request.  A provider failover re-enters the
    endpoint pipeline, and the deadline (like ``generation_time``) has to span
    the whole request - the retries of one request are not new requests - so
    re-entering must not reset the clock.
    """
    started = time.time() if now is None else now
    request_start_time.set(started)
    return started


def elapsed_since_request_start() -> Optional[float]:
    """
    Seconds since :func:`start_request`, or ``None`` when no start is known.

    ``None`` is kept distinct from ``0.0`` on purpose: callers that enforce a
    budget must not mistake "unknown" for "just started".
    """
    start = request_start_time.get()
    if start is None:
        return None
    return time.time() - start


def request_deadline_exceeded(
    deadline_seconds: float, now: Optional[float] = None
) -> bool:
    """
    Return ``True`` when the whole-request budget of *deadline_seconds* is spent.

    Fail-open by design: an unknown start (``None``) or a non-positive
    *deadline_seconds* never blocks a retry, so the guard can only shorten a
    request that is already pathologically long, never reject a normal one.
    """
    if deadline_seconds is None or deadline_seconds <= 0:
        return False
    start = request_start_time.get()
    if start is None:
        return False
    return (time.time() if now is None else now) - start >= deadline_seconds
