"""
llm_router_api.core.api_types.mock
==================================

The provider that lives inside the router.

Every other api type describes a **host**: a path to append, a header to sign,
a protocol to translate.  A ``mock`` provider has none of those — it answers
from the router itself, which is what makes the whole thing testable end to end
without an LLM behind it: routing, the load-balancing strategies, the auth
policies, the token ledger, the cost estimate and the streaming path can all be
exercised against a provider that is always up, always answers in a known shape
and reports usage it decided in advance.

The type answers two questions the rest of the router asks of a provider:

* :meth:`MockApiType.answers_locally` — ``True``, so
  :class:`~llm_router_api.endpoints.httprequest.HttpRequestExecutor` builds no
  URL, signs no header and opens no socket;
* :meth:`MockApiType.respond` — the answer: an OpenAI-compatible completion, a
  stream of its chunks, or an embedding vector.

What it says is configured per provider, under ``provider_options.mock``:

=======================  ============  =================================================
``reply``                str           the answer; by default the prompt, echoed
``prompt_tokens``        int           the exact input count; estimated otherwise
``completion_tokens``    int           the exact output count; estimated otherwise
``chunks``               int           how many streamed deltas the reply is cut into
``latency_ms``           number        think time, spread over the frames (capped)
``dimensions``           int           length of an embedding vector
=======================  ============  =================================================

Every one of them is optional — a provider with no ``mock`` block at all still
answers.  Counts that are not declared are **estimated** at four characters per
token, the way every rough counter starts: the point is a number that moves
with the text, so the ledger, the budget and the cost of a request all have
something real to chew on rather than a constant.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
import uuid

from collections.abc import Mapping
from typing import Any, Dict, Iterator, List, Optional

from llm_router_api.core.api_types.types_i import ApiTypesI

logger = logging.getLogger(__name__)

#: The ``api_type`` identifier of a provider that answers from the router.
MOCK_API_TYPE = "mock"

#: Where the answer's knobs live, inside ``provider_options``.
MOCK_OPTIONS_KEY = "mock"

#: Characters per token, the rough ratio every heuristic counter starts from.
CHARS_PER_TOKEN = 4

#: Deltas a streamed reply is split into when the provider does not say.
DEFAULT_CHUNKS = 4

#: Length of an embedding vector when the provider does not say.
DEFAULT_EMBEDDING_DIMENSIONS = 16

#: Longest think time one provider may declare, in milliseconds.  A config typo
#: (``600000`` instead of ``600``) must not hang a worker, not hang the router.
MAX_LATENCY_MS = 60_000

#: What the answer says when there was nothing to echo.
FALLBACK_REPLY = "[mock] nothing to answer"

#: A word together with the whitespace that follows it, or a run of whitespace
#: on its own — the pieces a streamed reply is cut into are built from these,
#: which is what keeps the space between two words from being lost.
_WORD_TOKENS = re.compile(r"\S+\s*|\s+")

#: ``system_fingerprint`` of every answer, so a client can tell where it came from.
SYSTEM_FINGERPRINT = "llm-router-mock"

#: The token of a call that is never made, for the headers a log or a monitor reads.
MOCK_TOKEN = "mock"  # nosec B105 - a placeholder, never a credential


def _field(provider: Any, name: str, default: Any = None) -> Any:
    """
    Read *name* off a provider descriptor of either shape.

    Parameters
    ----------
    provider : Any
        An :class:`~llm_router_api.core.model_handler.ApiModel` or a
        configuration mapping; anything else yields *default*.
    name : str
        Attribute or key to read.
    default : Any, default None
        Returned when the descriptor has no such field, or holds ``None``.

    Returns
    -------
    Any
        The value that was read.
    """
    if provider is None:
        return default
    if isinstance(provider, Mapping):
        value = provider.get(name, default)
        return default if value is None else value
    return getattr(provider, name, default)


def mock_options(provider: Any) -> Dict[str, Any]:
    """
    Return the ``mock`` block of *provider*.

    Parameters
    ----------
    provider : Any
        A provider descriptor — an :class:`~llm_router_api.core.model_handler.ApiModel`
        or the configuration mapping it was built from.

    Returns
    -------
    Dict[str, Any]
        The declared knobs, or an empty mapping when the provider declares none.
        Never the caller's own dict.
    """
    options = _field(provider, "provider_options") or {}
    block = options.get(MOCK_OPTIONS_KEY) if isinstance(options, dict) else None
    return dict(block) if isinstance(block, dict) else {}


def estimate_tokens(text: str) -> int:
    """
    Estimate the token count of *text* at four characters per token.

    Parameters
    ----------
    text : str
        The text to count.

    Returns
    -------
    int
        At least ``1`` — a provider always bills the turn, even an empty one.
    """
    return max(1, math.ceil(len(text or "") / CHARS_PER_TOKEN))


def _declared_count(value: Any) -> Optional[int]:
    """
    Read a declared token count, which a config may spell as a string.

    Parameters
    ----------
    value : Any
        The declared value.

    Returns
    -------
    Optional[int]
        A non-negative integer, or ``None`` when nothing usable was declared.
    """
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def prompt_text(
    params: Optional[Dict[str, Any]], prompt_str: Optional[str] = None
) -> str:
    """
    Return the text the caller asked about.

    The last ``user`` message is what an echo answers; the resolved system
    prompt (:func:`prompt_str` of the endpoint) and a bare ``prompt`` field
    follow, so a caller of any shape gets something to echo.

    Parameters
    ----------
    params : Optional[Dict[str, Any]]
        The request payload.
    prompt_str : Optional[str], default None
        The prompt the endpoint resolved, when it resolved one.

    Returns
    -------
    str
        The text, or an empty string when the request carried none.
    """
    payload = params if isinstance(params, dict) else {}
    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if not isinstance(message, dict):
                continue
            if str(message.get("role", "")).lower() != "user":
                continue
            content = message.get("content")
            if isinstance(content, str) and content:
                return content
            if isinstance(content, list):
                # A multimodal turn: the text parts, in order.
                parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("text")
                ]
                if parts:
                    return "\n".join(parts)
    for candidate in (prompt_str, payload.get("prompt")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return ""


def reply_text(
    params: Optional[Dict[str, Any]],
    prompt_str: Optional[str] = None,
    options: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Return what the mock provider says.

    Parameters
    ----------
    params : Optional[Dict[str, Any]]
        The request payload.
    prompt_str : Optional[str], default None
        The prompt the endpoint resolved, when it resolved one.
    options : Optional[Dict[str, Any]], default None
        The ``provider_options.mock`` block; ``reply`` overrides the echo.

    Returns
    -------
    str
        The declared reply, the echoed prompt, or :data:`FALLBACK_REPLY`.
    """
    declared = (options or {}).get("reply")
    if isinstance(declared, str) and declared:
        return declared
    echoed = prompt_text(params, prompt_str)
    return echoed or FALLBACK_REPLY


def split_reply(text: str, chunks: Optional[int] = None) -> List[str]:
    """
    Cut *text* into the deltas of a streamed answer.

    Cut on word boundaries, and each piece keeps the whitespace that followed
    it, so the concatenation of the deltas **is** the reply — a client that
    appends what it receives sees one text, not one with the spaces missing —
    and no word arrives in two pieces.

    Parameters
    ----------
    text : str
        The reply to split.
    chunks : Optional[int], default None
        How many deltas are wanted; defaults to :data:`DEFAULT_CHUNKS`.

    Returns
    -------
    List[str]
        The pieces, never empty, and never more of them than there is text.
    """
    if not text:
        return [""]
    wanted = _declared_count(chunks) or DEFAULT_CHUNKS
    wanted = max(1, min(wanted, len(text)))
    tokens = _WORD_TOKENS.findall(text)
    per_token = max(1, math.ceil(len(tokens) / wanted))
    pieces = [
        "".join(tokens[start : start + per_token])
        for start in range(0, len(tokens), per_token)
    ]
    pieces = [piece for piece in pieces if piece]
    return pieces or [text]


def embedding_vector(text: str, dimensions: Optional[int] = None) -> List[float]:
    """
    Return the deterministic embedding vector of *text*.

    Derived from the text rather than random, so the same input always yields
    the same vector and two different inputs differ — which is all a caller
    computing a similarity (or a semantic route) needs from a mock.  The vector
    has unit length.

    Parameters
    ----------
    text : str
        The text to embed.
    dimensions : Optional[int], default None
        Vector length; defaults to :data:`DEFAULT_EMBEDDING_DIMENSIONS`.

    Returns
    -------
    List[float]
        *dimensions* values in ``[-1, 1)``, normalised to length 1.
    """
    length = _declared_count(dimensions) or DEFAULT_EMBEDDING_DIMENSIONS
    length = max(1, length)
    raw = bytearray()
    seed = hashlib.sha256((text or "").encode("utf-8", "replace")).digest()
    counter = 0
    while len(raw) < length:
        raw.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    values = [(byte - 128) / 128.0 for byte in raw[:length]]
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        return values
    return [round(value / norm, 6) for value in values]


class MockApiType(ApiTypesI):
    """
    Concrete API descriptor for a provider with no host.

    The endpoint descriptors are the OpenAI paths, because the wire format the
    mock speaks *is* OpenAI's: a caller that cannot tell a mock provider from a
    real OpenAI-compatible one is the point.  Everything else it overrides is
    the pair that says "no socket is involved" — :meth:`answers_locally` and
    :meth:`respond` — plus the header and the ping path of a provider that has
    neither.
    """

    # ------------------------------------------------------------------ #
    # Endpoint descriptors (the OpenAI paths, never dialled)
    # ------------------------------------------------------------------ #
    def chat_ep(self) -> str:
        """
        Return the URL path of the chat completions endpoint.
        """
        return "v1/chat/completions"

    def completions_ep(self) -> str:
        """
        Return the URL path of the completions endpoint.
        """
        return self.chat_ep()

    def responses_ep(self) -> str:
        """
        Return the URL path of the responses endpoint.
        """
        return "v1/responses"

    def embeddings_ep(self) -> str:
        """
        Return the URL path of the embeddings endpoint.
        """
        return "v1/embeddings"

    # ------------------------------------------------------------------ #
    # The two hooks that say "this provider has no host"
    # ------------------------------------------------------------------ #
    def answers_locally(self) -> bool:
        """
        Whether this type answers without a host.

        Returns
        -------
        bool
            ``True`` — :meth:`respond` answers in process.
        """
        return True

    def respond(
        self,
        provider: Any,
        params: Optional[Dict[str, Any]] = None,
        prompt_str: Optional[str] = None,
        stream: bool = False,
    ) -> Optional[Any]:
        """
        Answer a request for *provider*, without a host.

        Parameters
        ----------
        provider : Any
            The provider descriptor; its ``provider_options.mock`` block and
            its ``is_embedding`` flag decide the shape of the answer.
        params : Optional[Dict[str, Any]], default None
            The request payload (``messages`` and friends).
        prompt_str : Optional[str], default None
            The prompt the endpoint resolved, when it resolved one.
        stream : bool, default False
            Whether the caller wants the streamed form.

        Returns
        -------
        Optional[Any]
            An OpenAI-compatible completion, an iterator of SSE frames, or an
            embeddings response.
        """
        options = mock_options(provider)
        model = self._provider_field(
            provider, "model_path", ""
        ) or self._provider_field(provider, "name", "")
        asked = prompt_text(params, prompt_str)
        if _is_embedding(provider):
            return self._embedding_response(model, asked, options)
        answer = reply_text(params, prompt_str, options)
        if stream:
            return self._stream_response(
                model, asked, answer, options, provider=provider
            )
        return self._completion_response(model, asked, answer, options)

    # ------------------------------------------------------------------ #
    # The shapes
    # ------------------------------------------------------------------ #
    @staticmethod
    def _completion_response(
        model: str,
        asked: str,
        answer: str,
        options: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Build an OpenAI-compatible ``chat.completion`` body.
        """
        completion = _declared_count(options.get("completion_tokens"))
        if completion is None:
            completion = estimate_tokens(answer)
        prompt = _declared_count(options.get("prompt_tokens"))
        if prompt is None:
            prompt = estimate_tokens(asked)
        return {
            "id": f"chatcmpl-{_response_id()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "system_fingerprint": SYSTEM_FINGERPRINT,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        }

    @staticmethod
    def _stream_response(
        model: str,
        asked: str,
        answer: str,
        options: Dict[str, Any],
        provider: Any = None,
    ) -> Iterator[bytes]:
        """
        Yield the answer as OpenAI-compatible SSE frames.

        The usage is the **last** frame's, which is exactly where a real
        provider that was asked for it (``stream_options.include_usage``) puts
        it — so the usage tap that reads the raw bytes of a stream finds it
        without knowing the answer came from the router.
        """
        chunks = split_reply(answer, options.get("chunks"))
        frames: List[Dict[str, Any]] = []
        for index, piece in enumerate(chunks):
            frames.append(
                {
                    "id": None,
                    "delta": {"content": piece},
                    "finish_reason": None,
                }
                if index
                else {
                    "id": None,
                    "delta": {"role": "assistant", "content": piece},
                    "finish_reason": None,
                }
            )
        completion = _declared_count(options.get("completion_tokens"))
        if completion is None:
            completion = estimate_tokens(answer)
        prompt = _declared_count(options.get("prompt_tokens"))
        if prompt is None:
            prompt = estimate_tokens(asked)
        delay = _frame_delay(options, len(chunks) + 2)
        return _sse_frames(model, frames, prompt, completion, delay)

    @staticmethod
    def _embedding_response(
        model: str, asked: str, options: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Build an OpenAI-compatible embeddings body.
        """
        vector = embedding_vector(asked, options.get("dimensions"))
        prompt = _declared_count(options.get("prompt_tokens"))
        if prompt is None:
            prompt = estimate_tokens(asked)
        return {
            "id": f"emb-{_response_id()}",
            "object": "list",
            "model": model,
            "system_fingerprint": SYSTEM_FINGERPRINT,
            "data": [{"object": "embedding", "index": 0, "embedding": vector}],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": 0,
                "total_tokens": prompt,
            },
        }

    # ------------------------------------------------------------------ #
    # Headers and the health check of a provider with no host
    # ------------------------------------------------------------------ #
    def request_headers(self, provider: Any) -> Dict[str, str]:
        """
        Return the headers of the call that is never made.

        Nothing is sent, but the monitor and the request log read them, and a
        header that looked like nothing was sent would read like a bug.
        """
        token = self._provider_field(provider, "api_token", "") or MOCK_TOKEN
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }

    def ping_path(self, provider: Any) -> Optional[str]:
        """
        Return the health-check path of this provider type.

        Returns
        -------
        Optional[str]
            ``None`` — there is no host to ping, so the monitor must treat a
            provider of this type as healthy without asking.
        """
        return None


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #
def _is_embedding(provider: Any) -> bool:
    """
    Whether *provider* is configured as an embedding model.
    """
    return bool(_field(provider, "is_embedding", False))


def _response_id() -> str:
    """
    Return the random tail of a response id.
    """
    return uuid.uuid4().hex[:24]


def _frame_delay(options: Dict[str, Any], frames: int) -> float:
    """
    Return the think time between two frames, in seconds.

    Parameters
    ----------
    options : Dict[str, Any]
        The ``provider_options.mock`` block.
    frames : int
        How many frames the answer has, so the declared total is spread over
        them instead of applied to each one.

    Returns
    -------
    float
        Seconds to sleep before each frame; ``0`` when nothing was declared.
    """
    declared = options.get("latency_ms")
    if isinstance(declared, bool) or declared is None:
        return 0.0
    try:
        milliseconds = float(declared)
    except (TypeError, ValueError):
        return 0.0
    if milliseconds <= 0:
        return 0.0
    return min(milliseconds, MAX_LATENCY_MS) / 1000.0 / max(1, frames)


def _sse_frames(
    model: str,
    frames: List[Dict[str, Any]],
    prompt_tokens: int,
    completion_tokens: int,
    delay: float,
) -> Iterator[bytes]:
    """
    Yield *frames* as SSE bytes, then the usage frame, then ``[DONE]``.

    Parameters
    ----------
    model : str
        Model name reported on every frame.
    frames : List[Dict[str, Any]]
        The content deltas, as ``{"delta", "finish_reason"}`` mappings.
    prompt_tokens : int
        Input count of the usage frame.
    completion_tokens : int
        Output count of the usage frame.
    delay : float
        Seconds to sleep before each frame.

    Yields
    ------
    bytes
        One ``data: …`` frame per delta, the ``finish_reason`` frame, the
        usage frame and the ``[DONE]`` sentinel.
    """
    created = int(time.time())
    response_id = f"chatcmpl-{_response_id()}"

    def _frame(delta: Dict[str, Any], finish_reason: Optional[str]) -> bytes:
        payload = {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "system_fingerprint": SYSTEM_FINGERPRINT,
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": finish_reason}
            ],
        }
        return _encode(payload)

    for frame in frames:
        if delay:
            time.sleep(delay)
        yield _frame(frame["delta"], frame["finish_reason"])
    yield _frame({}, "stop")

    if delay:
        time.sleep(delay)
    usage = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "system_fingerprint": SYSTEM_FINGERPRINT,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    yield _encode(usage)
    if delay:
        time.sleep(delay)
    yield b"data: [DONE]\n\n"


def _encode(payload: Dict[str, Any]) -> bytes:
    """
    Encode one SSE frame.
    """
    line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"data: {line}\n\n".encode("utf-8")
