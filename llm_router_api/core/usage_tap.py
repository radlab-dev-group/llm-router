"""
llm_router_api.core.usage_tap
=============================

Token usage of a **streamed** response.

The non‑streaming path already reads ``usage`` off the parsed body
(:meth:`~llm_router_api.endpoints.http_dispatch.HttpDispatch._record_usage_tokens`).
A stream does not: the body is a sequence of chunks, and by the time the last
one reaches the client the response object is gone.  Two problems follow, and
this module solves both.

**Asking for it.**  OpenAI‑compatible servers and vLLM omit ``usage`` from a
stream unless the request says ``stream_options.include_usage``.  The tap adds
it, for the api types that understand the field.

**Reading it.**  The tap sits on the **raw provider bytes**, before any
converter, and sniffs the usage out of them.  Raw bytes are the right place for
two reasons: every conversion path (``*_to_openai``, ``*_to_ollama``,
passthrough) is covered by a single insertion point instead of a dozen, and a
converter that re‑emits ``usage`` for the client cannot make the counter fire
twice.

Formats understood (each provider reports usage differently):

===================  ====================================================
OpenAI / vLLM        ``usage.prompt_tokens`` / ``usage.completion_tokens``
Anthropic            ``message_start.usage.input_tokens`` **plus**
                     ``message_delta.usage.output_tokens`` (two events)
Vertex AI (Gemini)   ``usageMetadata.promptTokenCount`` /
                     ``candidatesTokenCount``
Bedrock              ``metadata.usage.{input,output,total}Tokens``
Ollama / LM Studio   ``prompt_eval_count`` / ``eval_count``
===================  ====================================================

The **cached** part of a prompt rides along where the vendor reports it:
``prompt_tokens_details.cached_tokens`` on the OpenAI shape (llama.cpp and
vLLM included), ``input_tokens_details.cached_tokens`` on the Responses API,
``cachedTokensCount`` on Gemini and ``cacheReadInputTokens`` on Bedrock.
Anthropic is the shape that needs care: its ``cache_read_input_tokens``
sits *beside* ``input_tokens`` rather than inside it, so there the prompt
is the sum of the three usage numbers.  Cached tokens are a **subset** of
the prompt wherever the router counts them — they split the input, they
do not add to it.

Values are treated as **cumulative**: the largest number seen per direction
wins, which is what a provider that repeats ``usageMetadata`` in every chunk
means and costs nothing for the providers that report once.  A stream that
reports only a total has it attributed to the output direction — losing the
number entirely would be worse than a coarse split.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterator, Optional, Tuple

logger = logging.getLogger(__name__)

#: Substrings that mark a line as worth parsing.  Checked before ``json.loads``
#: so the common case costs one substring test per line.
USAGE_MARKERS = (b'"usage"', b'"usageMetadata"', b'"prompt_eval_count"')

#: Payload field that asks an OpenAI‑compatible provider for stream usage.
STREAM_OPTIONS_KEY = "stream_options"

#: api types that understand ``stream_options.include_usage`` on Chat
#: Completions.  Anything else (Ollama, LM Studio, Bedrock's signed body,
#: Anthropic, Vertex) either reports usage on its own or would reject the
#: unknown field.
STREAM_USAGE_API_TYPES = frozenset({"openai", "vllm", "azure_openai", "llama.cpp"})

#: A single line longer than this is dropped instead of buffered: a provider
#: that never sends a newline must not grow the tap without bound.
MAX_BUFFER_BYTES = 1 << 20


def _as_int(value: Any) -> Optional[int]:
    """
    Coerce a usage field to a non‑negative int, or ``None``.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def extract_usage(
    obj: Any,
) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
    """
    Pull the token counts out of one decoded provider object.

    Parameters
    ----------
    obj : Any
        A decoded JSON object from the provider stream.

    Returns
    -------
    Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]
        ``(prompt_tokens, completion_tokens, total_tokens, cached_tokens)``;
        every element is ``None`` when the object does not carry it.
        ``cached_tokens`` is the part of the prompt served from the
        provider's prefix cache — a subset of ``prompt_tokens`` on every
        shape, Anthropic included: its ``input_tokens`` excludes the cached
        part, so the cached numbers are added back into the prompt here
        rather than left out of it.
    """
    if not isinstance(obj, dict):
        return (None, None, None, None)

    prompt: Optional[int] = None
    completion: Optional[int] = None
    total: Optional[int] = None
    cached: Optional[int] = None

    usage = obj.get("usage")
    if not isinstance(usage, dict):
        # OpenAI Responses API SSE events (``response.completed``,
        # ``response.incomplete``, ``response.done``) carry ``usage`` nested
        # under ``obj["response"]`` instead of at the top level.
        nested_response = obj.get("response")
        if isinstance(nested_response, dict):
            usage = nested_response.get("usage")
    if not isinstance(usage, dict):
        # Anthropic's ``message_start`` carries the input counts under
        # ``message``, while ``message_delta`` carries the output ones at the
        # top level — the two events are absorbed into the same totals.
        message = obj.get("message")
        if isinstance(message, dict):
            usage = message.get("usage")
    if isinstance(usage, dict):
        prompt = _as_int(usage.get("prompt_tokens"))
        if prompt is None:
            prompt = _as_int(usage.get("input_tokens"))
        if prompt is None:
            prompt = _as_int(usage.get("inputTokens"))
        completion = _as_int(usage.get("completion_tokens"))
        if completion is None:
            completion = _as_int(usage.get("output_tokens"))
        if completion is None:
            completion = _as_int(usage.get("outputTokens"))
        total = _as_int(usage.get("total_tokens"))
        if total is None:
            total = _as_int(usage.get("totalTokens"))
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict):
            cached = _as_int(details.get("cached_tokens"))
        if cached is None:
            details = usage.get("input_tokens_details")
            if isinstance(details, dict):
                cached = _as_int(details.get("cached_tokens"))
        cache_read = _as_int(usage.get("cache_read_input_tokens"))
        cache_creation = _as_int(usage.get("cache_creation_input_tokens"))
        if cache_read is not None or cache_creation is not None:
            # Anthropic reports the cache split *beside* ``input_tokens``,
            # not inside it: the prompt is the sum of the three, and the
            # cached part of it is what the read tokens were.
            if prompt is not None:
                prompt += (cache_read or 0) + (cache_creation or 0)
            if cache_read is not None:
                cached = cache_read
        if cached is None:
            # Bedrock Converse names its cache field in camel case.
            cached = _as_int(usage.get("cacheReadInputTokens"))

    metadata = obj.get("usageMetadata")
    if isinstance(metadata, dict):
        prompt = _as_int(metadata.get("promptTokenCount"))
        completion = _as_int(metadata.get("candidatesTokenCount"))
        total = _as_int(metadata.get("totalTokenCount"))
        cached = _as_int(metadata.get("cachedTokensCount"))

    if prompt is None and obj.get("prompt_eval_count") is not None:
        # Ollama NDJSON: the final object carries the counters.
        prompt = _as_int(obj.get("prompt_eval_count"))
        completion = _as_int(obj.get("eval_count"))

    return (prompt, completion, total, cached)


class _TappedResponse:
    """
    Transport proxy that relays a stream through a :class:`UsageTap`.

    Everything the generators use (``status_code``, ``text``, ``url``,
    ``close``, the context manager protocol) is forwarded to the wrapped
    :class:`requests.Response`; only the two iteration helpers are intercepted,
    because those are the only places the bytes pass through.
    """

    def __init__(self, response: Any, tap: "UsageTap") -> None:
        """
        Wrap *response*.

        Parameters
        ----------
        response : Any
            The provider response returned by ``requests``.
        tap : UsageTap
            Tap fed with every byte read from it.
        """
        self._response = response
        self._tap = tap

    def __enter__(self) -> "_TappedResponse":
        """
        Enter the context manager and report the usage on the way out.
        """
        self._response.__enter__()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """
        Close the response and flush whatever the tap accumulated.
        """
        try:
            self._response.__exit__(*exc_info)
        finally:
            self._tap.close()

    def __iter__(self) -> Iterator[bytes]:
        """
        Iterate the raw body, feeding the tap.
        """
        for chunk in self._response:
            self._tap.feed(chunk)
            yield chunk

    def iter_lines(self, **kwargs: Any) -> Iterator[Any]:
        """
        Iterate lines, feeding the tap.
        """
        for line in self._response.iter_lines(**kwargs):
            self._tap.feed(line if isinstance(line, bytes) else str(line).encode())
            yield line

    def iter_content(self, **kwargs: Any) -> Iterator[bytes]:
        """
        Iterate content chunks, feeding the tap.
        """
        for chunk in self._response.iter_content(**kwargs):
            self._tap.feed(chunk)
            yield chunk

    def __getattr__(self, name: str) -> Any:
        """
        Forward everything else to the wrapped response.
        """
        return getattr(self._response, name)


class UsageTap:
    """
    Sniffs token usage out of one streamed provider response.
    """

    def __init__(
        self,
        reporter: Any,
        api_type: str = "",
        inject_usage: bool = False,
    ) -> None:
        """
        Create a tap.

        Parameters
        ----------
        reporter : UsageReporter
            Receives the counts once, when the stream ends.
        api_type : str
            ``api_type`` of the provider, used to decide whether the request
            may carry ``stream_options``.
        inject_usage : bool
            Add ``stream_options.include_usage`` to a streaming payload.
        """
        self._reporter = reporter
        self._api_type = api_type or ""
        self._inject = inject_usage
        self._buffer = b""
        self._overflow = False
        self._prompt: Optional[int] = None
        self._completion: Optional[int] = None
        self._total: Optional[int] = None
        self._cached: Optional[int] = None
        self._closed = False

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @staticmethod
    def build(
        endpoint: Any, api_model_provider: Optional[Any]
    ) -> Optional["UsageTap"]:
        """
        Build a tap for one provider, or ``None`` when tracking is off.

        Parameters
        ----------
        endpoint : Any
            The endpoint that owns the request (it exposes the metrics).
        api_model_provider : Optional[Any]
            The provider that will answer.

        Called while the request is still being served, so the key id can be
        read from ``flask.g`` — the tap outlives the request context.

        Returns
        -------
        Optional[UsageTap]
            ``None`` when ``LLM_ROUTER_USAGE_TRACKING`` is off, when no
            provider was resolved, or when the reporter could not be built.
        """
        from llm_router_api.base.constants import (
            STREAM_INCLUDE_USAGE,
            USAGE_TRACKING,
        )

        from llm_router_api.core.usage import (
            UsageReporter,
            current_key_id,
            current_reservation,
        )

        if not USAGE_TRACKING or api_model_provider is None:
            return None
        try:
            metrics = endpoint._get_router_metrics()
        except Exception:  # pylint: disable=protected-access
            metrics = None
        # The key id is captured **here**, not at report time: ``close()`` runs
        # when the stream ends, which is after the view returned and therefore
        # often after Flask popped the request context — ``flask.g`` would be
        # gone and every stream would land in the anonymous bucket.
        # The budget hold is captured for the same reason.
        reporter = UsageReporter(
            metrics=metrics,
            provider=api_model_provider,
            key_id=current_key_id(),
            reservation=current_reservation(),
        )
        api_type = str(getattr(api_model_provider, "api_type", "") or "")
        provider_options = (
            getattr(api_model_provider, "provider_options", None) or {}
        )
        # A provider that rejects the unknown field can opt out on its own:
        # ``provider_options.stream_options: false`` in models-config.
        opted_out = provider_options.get(STREAM_OPTIONS_KEY) is False
        # Responses API (``/responses``, ``/v1/responses``) emits usage on
        # ``response.completed`` natively and does not accept
        # ``stream_options.include_usage``.
        endpoint_name = str(getattr(endpoint, "name", "") or "").lower()
        is_responses_ep = "responses" in endpoint_name
        return UsageTap(
            reporter=reporter,
            api_type=api_type,
            inject_usage=bool(
                STREAM_INCLUDE_USAGE
                and api_type in STREAM_USAGE_API_TYPES
                and not opted_out
                and not is_responses_ep
            ),
        )

    # ------------------------------------------------------------------ #
    # Request side
    # ------------------------------------------------------------------ #
    def prepare_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Return the payload to send, with ``stream_options`` added if needed.

        The caller's dict is never mutated — a failover replay re‑uses it.

        Parameters
        ----------
        payload : Dict[str, Any]
            Outgoing request payload.

        Returns
        -------
        Dict[str, Any]
            The payload (a copy when the field was added).
        """
        if not self._inject or not payload.get("stream"):
            return payload
        if STREAM_OPTIONS_KEY in payload:
            return payload
        if "input" in payload and "messages" not in payload:
            return payload
        prepared = dict(payload)
        prepared[STREAM_OPTIONS_KEY] = {"include_usage": True}
        return prepared

    def wrap(self, response: Any) -> Any:
        """
        Return *response*, tapped.

        Parameters
        ----------
        response : Any
            The provider response.

        Returns
        -------
        Any
            A :class:`_TappedResponse`, or *response* when there is no tap.
        """
        if response is None:
            return response
        return _TappedResponse(response, self)

    # ------------------------------------------------------------------ #
    # Stream side
    # ------------------------------------------------------------------ #
    def feed(self, chunk: Any) -> None:
        """
        Feed raw bytes (a line or a content chunk) to the tap.
        """
        if self._closed or not chunk:
            return
        if not isinstance(chunk, bytes):
            chunk = str(chunk).encode("utf-8", "replace")

        self._buffer += chunk
        while True:
            index = self._buffer.find(b"\n")
            if index < 0:
                break
            line, self._buffer = self._buffer[:index], self._buffer[index + 1 :]
            self._scan(line)

        if len(self._buffer) > MAX_BUFFER_BYTES:
            # A provider that never sends a newline: keep going, drop the
            # half‑line rather than buffering a whole response.
            self._buffer = b""
            self._overflow = True

    def feed_event(self, event_type: str, event: Any) -> None:
        """
        Feed an already parsed provider frame (Bedrock's binary event stream).

        Parameters
        ----------
        event_type : str
            Bedrock event name, e.g. ``"metadata"``.
        event : Any
            Decoded event payload.
        """
        if self._closed or event_type != "metadata":
            return
        self._absorb(event)

    def _scan(self, line: bytes) -> None:
        """
        Parse and absorb one line, when it looks like it carries usage.
        """
        if self._closed:
            return
        stripped = line.strip()
        if not stripped:
            return
        if not any(marker in stripped for marker in USAGE_MARKERS):
            return
        if stripped.startswith(b"data:"):
            stripped = stripped[5:].strip()
        # NDJSON streams separate objects with a trailing comma.
        if stripped.endswith(b","):
            stripped = stripped[:-1].strip()
        if not stripped.startswith(b"{"):
            return
        try:
            obj = json.loads(stripped)
        except (ValueError, TypeError):
            return
        self._absorb(obj)

    def _absorb(self, obj: Any) -> None:
        """
        Merge the usage of one decoded object into the running totals.
        """
        prompt, completion, total, cached = extract_usage(obj)
        if prompt is not None:
            self._prompt = (
                prompt if self._prompt is None else max(self._prompt, prompt)
            )
        if completion is not None:
            self._completion = (
                completion
                if self._completion is None
                else max(self._completion, completion)
            )
        if total is not None:
            self._total = total if self._total is None else max(self._total, total)
        if cached is not None:
            self._cached = (
                cached if self._cached is None else max(self._cached, cached)
            )

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #
    @property
    def totals(
        self,
    ) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
        """
        Return what the tap has accumulated: ``(prompt, completion, total,
        cached)``.
        """
        return (self._prompt, self._completion, self._total, self._cached)

    def close(self) -> None:
        """
        Report the accumulated usage once, and mark the tap closed.

        Called from ``_TappedResponse.__exit__``, so a stream that ends
        cleanly, one that fails mid‑way and one the client abandons all
        report exactly once.  An attempt that produced nothing (the provider
        failed before the first chunk and the request was replayed elsewhere)
        reports nothing.
        """
        if self._closed:
            return
        if self._buffer:
            self._scan(self._buffer)
            self._buffer = b""
        self._closed = True

        prompt, completion, total, cached = self.totals
        if prompt is None and completion is None:
            if total is None:
                return
            completion = total
        try:
            self._reporter.record(prompt or 0, completion or 0, cached or 0)
        except Exception as exc:  # a broken reporter must not break the stream
            logger.debug("[usage] stream report failed: %s", exc)
