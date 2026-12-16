"""
llm_router_api.core.usage
=========================

Token accounting: where the numbers end up.

Two destinations, on purpose:

* **Prometheus** (``llm_router_tokens_total`` / ``llm_router_cost_usd_total``)
  carries the aggregates — per model, provider and direction.  ``key_id`` is
  deliberately *not* a label: keys are created and rotated per tenant, so such
  a label would be unbounded cardinality.
* **this module** carries the per‑key ledger, in Redis when one is configured
  and in process memory otherwise.  It answers "how much has this key spent
  this month", which is what the two monthly budgets are enforced against —
  ``budget_monthly_tokens`` and ``budget_monthly_cost_usd`` — and what
  ``/api/usage`` serves.

The ledger window is part of the key name (``…:{key_id}:{YYYY-MM}``), so a
month rolls over by itself — no reset job, and the counters of an old period
expire on ``LLM_ROUTER_USAGE_RETENTION_DAYS``.

Five kinds of buckets live under the prefix, and every record writes three of
them — four when the answering provider is known: the key's own bucket
(``llm-router:usage:{key_id}:{YYYY-MM}``), the model's fleet‑wide roll‑up
(``…:model:{slug}:{YYYY-MM}``), the key's breakdown for that model
(``…:keymodel:{key_id}:{slug}:{YYYY-MM}``) and the model's roll‑up for the
provider that answered (``…:provider:{slug}:{provider_slug}:{YYYY-MM}``);
the fifth kind holds the in‑flight budget reservations.  ``snapshot`` answers
*what has this key spent*, ``keys_snapshot`` answers *what has each key spent,
on what*, and ``clear`` deletes the buckets of one period — or of every period
— and reports what went with them.

Costs are stored as **micro‑currency integers** (:data:`MICRO_UNITS`), because
``HINCRBY`` only counts integers and a float accumulated over a month of
requests would drift.  Every bucket carries the cost of each direction beside
the total — what the input tokens cost and what the output tokens cost —
because a provider's ``pricing`` block is priced per direction and a total
alone cannot be checked against it.

Every bucket also carries ``cached_tokens``: the part of the input the
provider served from its prefix cache.  It is a **subset** of the input
tokens, not an addition to them — the total stays ``input + output`` — so
a report can show the cache doing its work without a second family of
counters.  The money half of the split rides beside it as
``cached_cost_micro``: what the cached part cost on its own, a subset of
the input cost the same way the count is a subset of the input tokens.
A bucket written before the fields existed simply does not carry them and
reads ``0``.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: Redis key prefix of the usage ledger.
USAGE_KEY_PREFIX = "llm-router:usage"

#: Ledger bucket used when no key authenticated the request (auth disabled).
ANONYMOUS_KEY_ID = "anonymous"

#: Cost is stored with this many decimals of precision (1 USD = 1e6 units).
MICRO_UNITS = 1_000_000

#: Hash fields of one ledger bucket.
FIELD_REQUESTS = "requests"
FIELD_INPUT = "input_tokens"
FIELD_OUTPUT = "output_tokens"
#: The part of :data:`FIELD_INPUT` the provider served from its prefix cache
#: — a **subset** of the input tokens, not an addition to them, so the total
#: stays ``input + output`` and the budget gate keeps reading the same number.
#: A bucket written before the field existed does not carry it and reads ``0``.
FIELD_CACHED = "cached_tokens"
FIELD_COST = "cost_micro"
#: The cost of each direction on its own, beside the total: a total alone
#: cannot be checked against a price set per direction.  A bucket written
#: before the split existed simply does not carry the fields, and its
#: rows read ``0.0`` for the split rather than failing.
FIELD_INPUT_COST = "input_cost_micro"
FIELD_OUTPUT_COST = "output_cost_micro"
#: What :data:`FIELD_CACHED` cost on its own, at the ``cache`` price — a
#: **subset** of :data:`FIELD_INPUT_COST`, the same way the count is a subset
#: of the input tokens.  A bucket written before the field existed does not
#: carry it and reads ``0``.
FIELD_CACHED_COST = "cached_cost_micro"

#: Hash field of a **model** roll‑up bucket: the name the model is
#: known by.  The bucket's own key carries the model's slug (no ``:``,
#: no ``/``) and a slug cannot be read back — ``mock/echo`` and
#: ``mock_echo`` slug to the same key — so the name travels with the
#: numbers instead of being guessed out of the key.
FIELD_MODEL_NAME = "model_name"

#: Hash field of a **provider** roll‑up bucket: the provider's id, as the
#: model config names it (e.g. ``qwen3.4:35b‑a3b‑…‑70:7000``).  The bucket
#: key carries its slug, and a slug cannot be read back — the id travels
#: with the numbers, the same way the model's name does.
FIELD_PROVIDER_ID = "provider_id"

#: The fields whose value is text, not a counter: a roll‑up's model name and
#: a provider roll‑up's provider id.  Everything else is counted, and read
#: back as an int.
_TEXT_FIELDS = (FIELD_MODEL_NAME, FIELD_PROVIDER_ID)

#: Prefix of the **reservation** buckets — the holds of the requests that are
#: in flight, kept apart from the settled history on purpose.  A hold is not
#: usage: it has to disappear when the answer settles, and a worker that dies
#: between the two must not hold a key's budget for the whole retention
#: window.  A short TTL on this bucket is what makes that self‑healing, which
#: is why the holds do not live in the bucket the counters do.
RESERVE_KEY_PREFIX = "llm-router:usage:res"

#: Hash field of one reservation bucket.
FIELD_RESERVED = "reserved_tokens"

#: Prefix of the per‑(key, model) breakdown buckets — what one key spent on
#: one model.  The key bucket answers "what has this key spent", the model
#: roll‑up answers "what has this model cost the fleet", and neither can be
#: read back into the other: the breakdown is a third set of buckets, written
#: beside them by :meth:`TokenUsageLedger.record`.  Buckets written before the
#: breakdown existed simply have no rows, and the per‑key view degrades to the
#: key's totals instead of failing.
KEYMODEL_KEY_PREFIX = "llm-router:usage:keymodel"

#: Prefix of the per‑(model, provider) roll‑up buckets — what one of a
#: model's providers served.  The model roll‑up answers "what has this model
#: cost the fleet"; these split that answer across the ``id`` of the
#: providers that served it, as the model config names them.  Both the
#: model and the provider slug are colon‑free, so the two can be told
#: apart with one split.
PROVIDER_KEY_PREFIX = "llm-router:usage:provider"

#: How long an unsettled hold survives.  Long enough that a slow stream is not
#: released from under itself, short enough that a crashed worker stops
#: holding the budget the same hour.
RESERVE_TTL_SECONDS = 3600

#: Reserve one key's budget atomically.  ``KEYS[1]`` is the settled bucket,
#: ``KEYS[2]`` the reservation bucket; ``ARGV`` is the amount, the budget and
#: the TTL.  Returns ``{allowed, held_after}``.
#:
#: The two reads and the write have to be one script: checking the total and
#: adding to it as two round trips is exactly the race the reservation exists
#: to close.
_RESERVE_LUA = """
    local used = tonumber(redis.call('hget', KEYS[1], 'input_tokens') or '0')
                 + tonumber(redis.call('hget', KEYS[1], 'output_tokens') or '0')
    local held = tonumber(redis.call('hget', KEYS[2], 'reserved_tokens') or '0')
    local amount = tonumber(ARGV[1])
    if used + held + amount > tonumber(ARGV[2]) then
        return {0, used + held}
    end
    redis.call('hincrby', KEYS[2], 'reserved_tokens', amount)
    redis.call('expire', KEYS[2], ARGV[3])
    return {1, used + held + amount}
"""

#: Release one hold, returning what is still held.  ``HINCRBY`` on a bucket
#: that already expired would resurrect it, so a hold that lands on zero is
#: deleted — Redis drops a hash whose last field went away.
_RELEASE_LUA = """
    local left = tonumber(
        redis.call('hincrby', KEYS[1], 'reserved_tokens', -tonumber(ARGV[1]))
    )
    if left <= 0 then
        redis.call('hdel', KEYS[1], 'reserved_tokens')
        return 0
    end
    return left
"""

#: Socket timeouts, in seconds — a down Redis must not stall a request.
CONNECT_TIMEOUT_SECONDS = 1
READ_TIMEOUT_SECONDS = 2


def current_period(now: Optional[float] = None) -> str:
    """
    Return the ledger period (calendar month, UTC) as ``YYYY-MM``.

    Parameters
    ----------
    now : Optional[float]
        ``time.time()`` value to format; the current time when omitted.

    Returns
    -------
    str
        Period label, e.g. ``"2026-12"``.
    """
    moment = datetime.fromtimestamp(
        float(time.time() if now is None else now), tz=timezone.utc
    )
    return moment.strftime("%Y-%m")


def current_key_id() -> str:
    """
    Return the key that authenticated the running request.

    ``g.api_key_id`` is set by the auth middleware; outside a request (CLI, a
    worker thread, auth disabled) there is nothing to attribute the usage to,
    and the :data:`ANONYMOUS_KEY_ID` bucket is used instead.

    Returns
    -------
    str
        Key id, or :data:`ANONYMOUS_KEY_ID`.
    """
    try:
        from flask import g, has_request_context

        if has_request_context():
            key_id = getattr(g, "api_key_id", None)
            if key_id:
                return str(key_id)
    except Exception:  # flask missing / no request context
        pass
    return ANONYMOUS_KEY_ID


def current_reservation() -> Optional["BudgetReservation"]:
    """
    Return the budget hold the running request took, or ``None``.

    The auth middleware reserves before it authorizes and stashes the hold on
    ``flask.g``; the reporter that accounts the answer releases it.  Read
    **while the request is being served** — a stream outlives the request
    context, which is why :meth:`UsageReporter.__init__` asks once, up front,
    exactly like it asks for the key id.

    Returns
    -------
    Optional[BudgetReservation]
        The hold, or ``None`` when the key has no token budget, the request did
        not fit, or reservation is off.
    """
    try:
        from flask import g, has_request_context

        if has_request_context():
            reservation = getattr(g, "api_key_reservation", None)
            if isinstance(reservation, BudgetReservation):
                return reservation
    except Exception:  # flask missing / no request context
        pass
    return None


def _build_redis_client() -> Optional[Any]:
    """
    Build a Redis client for the ledger, or ``None``.

    Reuses the *auth* Redis endpoint (``LLM_ROUTER_AUTH_REDIS_*``) — the same
    store the rate limiter and the worker‑slot leases already share, so one
    Redis serves every cross‑process counter of the router.

    Returns
    -------
    Optional[Any]
        Client, or ``None`` when Redis is not installed, not configured, or
        cannot be constructed.
    """
    try:
        import redis  # noqa: F401

        from llm_router_api.base.constants import (
            LLM_ROUTER_AUTH_REDIS_DB,
            LLM_ROUTER_AUTH_REDIS_HOST,
            LLM_ROUTER_AUTH_REDIS_PASSWORD,
            LLM_ROUTER_AUTH_REDIS_PORT,
            LLM_ROUTER_AUTH_REDIS_PROTOCOL,
        )
    except Exception:  # redis not installed / constants unavailable
        return None

    if not LLM_ROUTER_AUTH_REDIS_HOST:
        return None

    try:
        return redis.Redis(
            host=LLM_ROUTER_AUTH_REDIS_HOST,
            port=LLM_ROUTER_AUTH_REDIS_PORT,
            db=LLM_ROUTER_AUTH_REDIS_DB,
            password=LLM_ROUTER_AUTH_REDIS_PASSWORD,
            protocol=LLM_ROUTER_AUTH_REDIS_PROTOCOL,
            socket_connect_timeout=CONNECT_TIMEOUT_SECONDS,
            socket_timeout=READ_TIMEOUT_SECONDS,
        )
    except Exception:  # pragma: no cover - defensive
        return None


def _decode(value: Any) -> str:
    """
    Return *value* as text (Redis clients without ``decode_responses``).
    """
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _model_slug(model_name: str) -> str:
    """
    Return a model name made safe for a Redis key (no ``:`` and no ``/``).
    """
    return model_name.replace(":", "_").replace("/", "_")


def bucket_key(key_id: str, period: Optional[str] = None) -> str:
    """
    Return the Redis key of one per‑key ledger bucket.

    Parameters
    ----------
    key_id : str
        Key id (or :data:`ANONYMOUS_KEY_ID`).
    period : Optional[str]
        ``YYYY-MM``; the current period when omitted.

    Returns
    -------
    str
        Full Redis key, e.g. ``"llm-router:usage:key-1:2026-12"``.
    """
    return f"{USAGE_KEY_PREFIX}:{key_id}:{period or current_period()}"


def model_bucket_key(model_name: str, period: Optional[str] = None) -> str:
    """
    Return the Redis key of a per‑model roll‑up bucket.

    Model buckets are **not** split per key — they answer "what does this
    model cost the fleet", which is a different question from the per‑key
    budget and stays one bucket per model per month.

    Parameters
    ----------
    model_name : str
        Name of the model that served the request.
    period : Optional[str]
        ``YYYY-MM``; the current period when omitted.

    Returns
    -------
    str
        Full Redis key, e.g.
        ``"llm-router:usage:model:google_gemma-3:2026-12"``.
    """
    return (
        f"{USAGE_KEY_PREFIX}:model:{_model_slug(model_name)}:"
        f"{period or current_period()}"
    )


def key_model_bucket_key(
    key_id: str, model_name: str, period: Optional[str] = None
) -> str:
    """
    Return the Redis key of one key's breakdown for one model.

    Parameters
    ----------
    key_id : str
        Key that authenticated the request.
    model_name : str
        Model that served it; the key carries its slug, and the bucket carries
        the name beside the numbers exactly like a model roll‑up does.
    period : Optional[str]
        ``YYYY-MM``; the current period when omitted.

    Returns
    -------
    str
        Full Redis key, e.g.
        ``"llm-router:usage:keymodel:key-abc:claude-4-opus:2026-12"``.
    """
    return (
        f"{KEYMODEL_KEY_PREFIX}:{key_id or ANONYMOUS_KEY_ID}:"
        f"{_model_slug(model_name)}:{period or current_period()}"
    )


def provider_bucket_key(
    model_name: str, provider_id: str, period: Optional[str] = None
) -> str:
    """
    Return the Redis key of one model's roll‑up for one provider.

    Parameters
    ----------
    model_name : str
        Model the provider belongs to; the bucket carries its slug, and the
        name beside the numbers exactly like a model roll‑up does.
    provider_id : str
        The answering provider's id, as the config names it.
    period : Optional[str]
        ``YYYY-MM``; the current period when omitted.

    Returns
    -------
    str
        Full Redis key, e.g.
        ``"llm-router:usage:provider:qwen_Qwen4:qwen3.4_host_7000:2026-12"``.
    """
    return (
        f"{PROVIDER_KEY_PREFIX}:{_model_slug(model_name)}:"
        f"{_model_slug(provider_id)}:{period or current_period()}"
    )


def reserve_bucket_key(key_id: str, period: Optional[str] = None) -> str:
    """
    Return the Redis key that holds one key's in‑flight budget reservations.

    Parameters
    ----------
    key_id : str
        Key whose reservations these are.
    period : Optional[str]
        ``YYYY-MM``; the current period when omitted.

    Returns
    -------
    str
        Reservation bucket key, e.g.
        ``"llm-router:usage:res:key-abc:2026-12"``.
    """
    label = period or current_period()
    return f"{RESERVE_KEY_PREFIX}:{key_id or ANONYMOUS_KEY_ID}:{label}"


@dataclass
class BudgetReservation:
    """
    One in‑flight hold on a key's monthly token budget.

    Created by :meth:`TokenUsageLedger.reserve_budget` while the request is
    still being authorized, and released by
    :meth:`~llm_router_api.core.usage.UsageReporter.record` when the answer
    reports what it used.  A hold that is never released (the worker died, the
    provider never answered) expires with its bucket instead of holding the
    budget forever.

    Attributes
    ----------
    ledger : TokenUsageLedger
        Ledger the hold lives in.
    key_id : str
        Key whose budget is drawn on.
    period : str
        ``YYYY-MM`` the hold was taken in.
    amount : int
        Tokens held.
    allowed : bool
        ``False`` when the request did not fit — nothing was reserved, so
        there is nothing to release.
    held : int
        What the ledger holds for this key after the reserve (or after the
        last release).
    settled : bool
        Whether the hold has already been handed back.
    """

    ledger: "TokenUsageLedger"
    key_id: str
    period: str
    amount: int = 0
    allowed: bool = False
    held: int = 0
    settled: bool = False

    def settle(self, actual_tokens: int = 0) -> int:
        """
        Hand this hold back; the real usage is recorded separately.

        Parameters
        ----------
        actual_tokens : int
            Kept for the caller's readability — the release only needs
            :attr:`amount`, because the hold and the usage are two different
            fields of two different buckets.

        Returns
        -------
        int
            Tokens this key still holds from its other in‑flight requests.
        """
        return self.ledger.release(self)

    def __bool__(self) -> bool:
        """
        Return ``True`` when the request actually fit the budget.
        """
        return self.allowed


class TokenUsageLedger:
    """
    Per‑key token and cost counters.

    Every method degrades instead of raising: a broken or missing Redis means
    an in‑memory ledger (per worker), and an in‑memory ledger means the numbers
    are still useful.  Callers never have to guard a ``record``.
    """

    def __init__(
        self,
        redis_client: Optional[Any] = None,
        *,
        retention_days: Optional[int] = None,
        enabled: bool = True,
    ) -> None:
        """
        Create a ledger.

        Parameters
        ----------
        redis_client : Optional[Any]
            Redis client to accumulate into; ``None`` builds one from the
            ``LLM_ROUTER_AUTH_REDIS_*`` environment.
        retention_days : Optional[int]
            Lifetime of a bucket; defaults to ``LLM_ROUTER_USAGE_RETENTION_DAYS``
            (40 days — the current month plus the previous one, so a report
            read on the 2nd still sees the month that just ended).
        enabled : bool
            ``False`` turns the ledger off; Prometheus keeps working.
        """
        from llm_router_api.base.constants import USAGE_RETENTION_DAYS

        self._lock = threading.Lock()
        self._memory: Dict[str, Dict[str, Any]] = {}
        self._retention_seconds = (
            max(1, int(retention_days or USAGE_RETENTION_DAYS)) * 86400
        )
        self._enabled = enabled
        self._reserve_lua: Optional[Any] = None
        self._release_lua: Optional[Any] = None
        self._redis = (
            redis_client if redis_client is not None else _build_redis_client()
        )
        self._redis_broken = self._redis is None

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def backend(self) -> str:
        """
        Return the active backend: ``"redis"`` or ``"memory"``.
        """
        return (
            "redis"
            if self._redis is not None and not self._redis_broken
            else "memory"
        )

    @property
    def enabled(self) -> bool:
        """
        Return ``True`` when the ledger accumulates.
        """
        return self._enabled

    # ------------------------------------------------------------------ #
    # Write
    # ------------------------------------------------------------------ #
    def record(
        self,
        key_id: str,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float = 0.0,
        input_cost_usd: float = 0.0,
        output_cost_usd: float = 0.0,
        cached_cost_usd: float = 0.0,
        cached_tokens: int = 0,
        provider_id: str = "",
        period: Optional[str] = None,
    ) -> None:
        """
        Add one response to the key's bucket, to the model's roll‑up, to the
        key's per‑model breakdown for that model and — when the answering
        provider is known — to the model's roll‑up for that provider.

        Parameters
        ----------
        key_id : str
            Key that authenticated the request.
        model_name : str
            Model that served it.
        prompt_tokens : int
            Prompt tokens reported by the provider.
        completion_tokens : int
            Completion tokens reported by the provider.
        cost_usd : float
            Estimated cost; ``0.0`` when the model has no price configured.
        input_cost_usd : float
            What the prompt tokens cost on their own, from the input price.
        output_cost_usd : float
            What the completion tokens cost on their own, from the output
            price.  Both stay ``0.0`` when a caller knows only the total —
            the split then reads as zero, like a bucket written before the
            split existed.
        cached_cost_usd : float
            What the cached tokens cost on their own, at the ``cache`` price
            — a subset of *input_cost_usd*, the same way *cached_tokens* is
            a subset of the prompt.
        cached_tokens : int
            The part of the prompt served from the provider's prefix cache —
            a subset of *prompt_tokens*, counted beside it rather than added
            to it.
        provider_id : str
            Id of the provider that answered, as the config names it; the
            model's roll‑up for it is written beside the others.  Empty
            writes no provider bucket.
        period : Optional[str]
            ``YYYY-MM``; the current period when omitted.
        """
        if not self._enabled:
            return
        prompt_tokens = int(prompt_tokens or 0)
        completion_tokens = int(completion_tokens or 0)
        if not prompt_tokens and not completion_tokens:
            return

        label = period or current_period()
        increments: Dict[str, int] = {
            FIELD_REQUESTS: 1,
            FIELD_INPUT: prompt_tokens,
            FIELD_OUTPUT: completion_tokens,
            FIELD_CACHED: max(0, int(cached_tokens or 0)),
            FIELD_CACHED_COST: int(round(max(0.0, cached_cost_usd) * MICRO_UNITS)),
            FIELD_COST: int(round(max(0.0, cost_usd) * MICRO_UNITS)),
            FIELD_INPUT_COST: int(round(max(0.0, input_cost_usd) * MICRO_UNITS)),
            FIELD_OUTPUT_COST: int(round(max(0.0, output_cost_usd) * MICRO_UNITS)),
        }

        buckets: List[Tuple[str, str, str]] = [
            (bucket_key(key_id or ANONYMOUS_KEY_ID, label), "", "")
        ]
        if model_name:
            buckets.append((model_bucket_key(model_name, label), model_name, ""))
            buckets.append(
                (
                    key_model_bucket_key(
                        key_id or ANONYMOUS_KEY_ID, model_name, label
                    ),
                    model_name,
                    "",
                )
            )
            if provider_id:
                buckets.append(
                    (
                        provider_bucket_key(model_name, provider_id, label),
                        model_name,
                        provider_id,
                    )
                )

        if self._record_redis(buckets, increments):
            return
        for bucket, name, provider in buckets:
            self._record_memory(
                bucket, increments, model_name=name, provider_id=provider
            )

    def _record_redis(
        self,
        buckets: List[Tuple[str, str, str]],
        increments: Dict[str, int],
    ) -> bool:
        """
        Write the increments to Redis; return ``False`` to fall back.

        Each bucket comes with the name it belongs to — empty for a key's own
        bucket, the model's name for a roll‑up, whose key only carries the
        slug — and, for a provider roll‑up, the provider's id.
        """
        if self._redis is None:
            return False
        try:
            pipe = self._redis.pipeline()
            for bucket, name, provider in buckets:
                for field, value in increments.items():
                    pipe.hincrby(bucket, field, value)
                if name:
                    pipe.hset(bucket, FIELD_MODEL_NAME, name)
                if provider:
                    pipe.hset(bucket, FIELD_PROVIDER_ID, provider)
                pipe.expire(bucket, self._retention_seconds)
            pipe.execute()
            return True
        except Exception as exc:  # a down Redis must not break the request
            logger.debug("[usage] Redis ledger write failed: %s", exc)
            self._redis_broken = True
            return False

    def _record_memory(
        self,
        bucket: str,
        increments: Dict[str, int],
        model_name: str = "",
        provider_id: str = "",
    ) -> None:
        """
        Add the increments to the in‑memory ledger, and the name of a
        roll‑up's model — and, for a provider roll‑up, the provider's id —
        beside them.

        The store holds ``Any`` rather than ``int`` because of those names:
        the counters are ints, and the fields that are not counters are
        text — which is also how ``_read_bucket`` reads a bucket back.
        """
        with self._lock:
            entry = self._memory.setdefault(bucket, {})
            for field, value in increments.items():
                entry[field] = entry.get(field, 0) + value
            if model_name:
                entry[FIELD_MODEL_NAME] = model_name
            if provider_id:
                entry[FIELD_PROVIDER_ID] = provider_id

    # ------------------------------------------------------------------ #
    # Read
    # ------------------------------------------------------------------ #
    def used_tokens(self, key_id: str, period: Optional[str] = None) -> int:
        """
        Return the tokens (input + output) the key used in *period*.

        This is the number the monthly token budget is checked against.

        Parameters
        ----------
        key_id : str
            Key id.
        period : Optional[str]
            ``YYYY-MM``; the current period when omitted.

        Returns
        -------
        int
            Total tokens, ``0`` when nothing was recorded yet.
        """
        snapshot = self.snapshot(key_id=key_id, period=period, with_models=False)
        return int(snapshot.get("total_tokens") or 0)

    def used_totals(
        self, key_id: str, period: Optional[str] = None
    ) -> Tuple[int, float]:
        """
        Return the tokens *and* the cost the key used in *period*.

        This is the **gate's** view: settled tokens *plus* what the key's
        in‑flight requests are holding, so a burst of concurrent requests sees
        each other instead of all passing the same check.  :meth:`snapshot`
        deliberately stays the settled history — a report that counted holds
        would show a number that goes down again.

        Parameters
        ----------
        key_id : str
            Key id.
        period : Optional[str]
            ``YYYY-MM``; the current period when omitted.

        Returns
        -------
        Tuple[int, float]
            ``(tokens_used, cost_usd)``.  The token count includes the holds,
            the cost is settled only — a hold is denominated in tokens, because
            the price of the provider that will answer is not known yet.
        """
        snapshot = self.snapshot(key_id=key_id, period=period, with_models=False)
        return (
            int(snapshot.get("total_tokens") or 0)
            + self.reserved_tokens(key_id, period),
            float(snapshot.get("cost_usd") or 0.0),
        )

    def snapshot(
        self,
        key_id: Optional[str] = None,
        period: Optional[str] = None,
        with_models: bool = True,
        with_providers: bool = False,
    ) -> Dict[str, Any]:
        """
        Return the usage of one key — or of every key — for one period.

        Parameters
        ----------
        key_id : Optional[str]
            Key to read; every recorded key when omitted.
        period : Optional[str]
            ``YYYY-MM``; the current period when omitted.
        with_models : bool
            Also read the fleet‑wide per‑model roll‑ups.
        with_providers : bool
            Also read the per‑(model, provider) roll‑ups and attach them to
            the ``by_model`` rows as ``by_provider`` — the providers a model
            was served by, and what each of them served.  A model recorded
            before the provider buckets existed carries an empty list.

        Returns
        -------
        Dict[str, Any]
            ``{"period", "key_id", "requests", "input_tokens",
            "cached_tokens", "output_tokens", "total_tokens",
            "input_cost_usd", "cached_cost_usd", "output_cost_usd",
            "cost_usd", "backend"}``,
            plus ``"by_model"``
            when *with_models* — each row carrying ``"by_provider"`` when
            *with_providers*.
        """
        label = period or current_period()
        keys: List[str] = [key_id] if key_id else self._list_key_ids(label)

        totals: Dict[str, int] = {
            FIELD_REQUESTS: 0,
            FIELD_INPUT: 0,
            FIELD_OUTPUT: 0,
            FIELD_CACHED: 0,
            FIELD_COST: 0,
            FIELD_INPUT_COST: 0,
            FIELD_OUTPUT_COST: 0,
            FIELD_CACHED_COST: 0,
        }
        for found in keys:
            data = self._read_bucket(bucket_key(found, label))
            for field in totals:
                totals[field] += int(data.get(field) or 0)

        result: Dict[str, Any] = {
            "period": label,
            "key_id": key_id or "*",
            "requests": totals[FIELD_REQUESTS],
            "input_tokens": totals[FIELD_INPUT],
            "cached_tokens": totals[FIELD_CACHED],
            "output_tokens": totals[FIELD_OUTPUT],
            "total_tokens": totals[FIELD_INPUT] + totals[FIELD_OUTPUT],
            "input_cost_usd": round(totals[FIELD_INPUT_COST] / MICRO_UNITS, 6),
            "cached_cost_usd": round(totals[FIELD_CACHED_COST] / MICRO_UNITS, 6),
            "output_cost_usd": round(totals[FIELD_OUTPUT_COST] / MICRO_UNITS, 6),
            "cost_usd": round(totals[FIELD_COST] / MICRO_UNITS, 6),
            "backend": self.backend,
        }
        if with_models:
            result["by_model"] = self._model_rows(label)
            if with_providers:
                grouped = self._provider_rows(label)
                for row in result["by_model"]:
                    row["by_provider"] = grouped.get(_model_slug(row["model"]), [])
        return result

    def _model_rows(self, label: str) -> List[Dict[str, Any]]:
        """
        Return the per‑model roll‑up rows recorded in *label*.

        The names come from the buckets, not from their keys: a key holds the
        slug, and a bucket written before the name was stored has nothing
        better to show than that slug.
        """
        rows: List[Dict[str, Any]] = []
        for slug in self._list_models(label):
            data = self._read_bucket(model_bucket_key(slug, label))
            if not data:
                continue
            model_name = str(data.get(FIELD_MODEL_NAME) or slug)
            prompt = int(data.get(FIELD_INPUT) or 0)
            completion = int(data.get(FIELD_OUTPUT) or 0)
            rows.append(
                {
                    "model": model_name,
                    "requests": int(data.get(FIELD_REQUESTS) or 0),
                    "input_tokens": prompt,
                    "cached_tokens": int(data.get(FIELD_CACHED) or 0),
                    "output_tokens": completion,
                    "total_tokens": prompt + completion,
                    "input_cost_usd": round(
                        int(data.get(FIELD_INPUT_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "cached_cost_usd": round(
                        int(data.get(FIELD_CACHED_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "output_cost_usd": round(
                        int(data.get(FIELD_OUTPUT_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "cost_usd": round(
                        int(data.get(FIELD_COST) or 0) / MICRO_UNITS, 6
                    ),
                }
            )
        return rows

    def keys_snapshot(
        self,
        key_id: Optional[str] = None,
        period: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Return the usage of **every key** — each with its per‑model breakdown.

        This is the view ``usage show --by-key`` renders: :meth:`snapshot`
        sums every key into one report, which answers "what did the fleet
        spend" but not "what did *this* key spend, and on what".  The
        breakdown rows come from the per‑(key, model) buckets, so a bucket
        written before the breakdown existed contributes a key with empty
        ``by_model`` rows rather than disappearing from the report.

        Parameters
        ----------
        key_id : Optional[str]
            Key to read; every recorded key when omitted.
        period : Optional[str]
            ``YYYY-MM``; the current period when omitted.

        Returns
        -------
        Dict[str, Any]
            ``{"period", "backend", "keys"}``, where each row of ``keys``
            carries the key's totals plus its ``by_model`` rows, sorted by
            tokens spent (most first) and then by key id.
        """
        label = period or current_period()
        breakdown = self._key_model_rows(label)
        if key_id:
            found_keys = [key_id]
        else:
            found_keys = sorted(set(self._list_key_ids(label)) | set(breakdown))

        rows: List[Dict[str, Any]] = []
        for found in found_keys:
            data = self._read_bucket(bucket_key(found, label))
            prompt = int(data.get(FIELD_INPUT) or 0)
            completion = int(data.get(FIELD_OUTPUT) or 0)
            rows.append(
                {
                    "key_id": found,
                    "requests": int(data.get(FIELD_REQUESTS) or 0),
                    "input_tokens": prompt,
                    "cached_tokens": int(data.get(FIELD_CACHED) or 0),
                    "output_tokens": completion,
                    "total_tokens": prompt + completion,
                    "input_cost_usd": round(
                        int(data.get(FIELD_INPUT_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "cached_cost_usd": round(
                        int(data.get(FIELD_CACHED_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "output_cost_usd": round(
                        int(data.get(FIELD_OUTPUT_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "cost_usd": round(
                        int(data.get(FIELD_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "by_model": breakdown.get(found, []),
                }
            )
        rows.sort(key=lambda row: (-row["total_tokens"], row["key_id"]))
        return {"period": label, "backend": self.backend, "keys": rows}

    def _key_model_rows(self, label: str) -> Dict[str, List[Dict[str, Any]]]:
        """
        Return the per‑(key, model) breakdown rows recorded in *label*.

        Grouped by key id.  The bucket key carries ``keymodel:{key}:{slug}:
        {period}``, and both the slug and the period are colon‑free, so the
        owner is read back with right‑anchored splits — a key id that itself
        contains a colon stays intact.
        """
        prefix = f"{KEYMODEL_KEY_PREFIX}:"
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for bucket in self._scan(f"{prefix}*:{label}"):
            if not bucket.startswith(prefix):
                continue
            rest = bucket[len(prefix) :].rsplit(f":{label}", 1)[0]
            owner, _, slug = rest.rpartition(":")
            if not owner or not slug:
                continue
            data = self._read_bucket(bucket)
            if not data:
                continue
            prompt = int(data.get(FIELD_INPUT) or 0)
            completion = int(data.get(FIELD_OUTPUT) or 0)
            grouped.setdefault(owner, []).append(
                {
                    "model": str(data.get(FIELD_MODEL_NAME) or slug),
                    "requests": int(data.get(FIELD_REQUESTS) or 0),
                    "input_tokens": prompt,
                    "cached_tokens": int(data.get(FIELD_CACHED) or 0),
                    "output_tokens": completion,
                    "total_tokens": prompt + completion,
                    "input_cost_usd": round(
                        int(data.get(FIELD_INPUT_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "cached_cost_usd": round(
                        int(data.get(FIELD_CACHED_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "output_cost_usd": round(
                        int(data.get(FIELD_OUTPUT_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "cost_usd": round(
                        int(data.get(FIELD_COST) or 0) / MICRO_UNITS, 6
                    ),
                }
            )
        for rows in grouped.values():
            rows.sort(key=lambda row: (-row["total_tokens"], row["model"]))
        return grouped

    def _provider_rows(self, label: str) -> Dict[str, List[Dict[str, Any]]]:
        """
        Return the per‑(model, provider) roll‑ups recorded in *label*.

        Grouped by the model's slug, the way ``by_provider`` hangs off a
        roll‑up row.  The bucket key carries both slugs and the period, and
        a slug is colon‑free, so the two are read back with one right‑
        anchored split; the provider's id travels in the bucket as text,
        because the slug it came from cannot be read back.
        """
        prefix = f"{PROVIDER_KEY_PREFIX}:"
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for bucket in self._scan(f"{prefix}*:{label}"):
            if not bucket.startswith(prefix):
                continue
            rest = bucket[len(prefix) :].rsplit(f":{label}", 1)[0]
            model_slug, _, provider_slug = rest.rpartition(":")
            if not model_slug or not provider_slug:
                continue
            data = self._read_bucket(bucket)
            if not data:
                continue
            prompt = int(data.get(FIELD_INPUT) or 0)
            completion = int(data.get(FIELD_OUTPUT) or 0)
            grouped.setdefault(model_slug, []).append(
                {
                    "model": str(data.get(FIELD_MODEL_NAME) or model_slug),
                    "provider_id": str(data.get(FIELD_PROVIDER_ID) or provider_slug),
                    "requests": int(data.get(FIELD_REQUESTS) or 0),
                    "input_tokens": prompt,
                    "cached_tokens": int(data.get(FIELD_CACHED) or 0),
                    "output_tokens": completion,
                    "total_tokens": prompt + completion,
                    "input_cost_usd": round(
                        int(data.get(FIELD_INPUT_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "cached_cost_usd": round(
                        int(data.get(FIELD_CACHED_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "output_cost_usd": round(
                        int(data.get(FIELD_OUTPUT_COST) or 0) / MICRO_UNITS, 6
                    ),
                    "cost_usd": round(
                        int(data.get(FIELD_COST) or 0) / MICRO_UNITS, 6
                    ),
                }
            )
        for rows in grouped.values():
            rows.sort(key=lambda row: (-row["total_tokens"], row["provider_id"]))
        return grouped

    def _scan(self, pattern: str) -> List[str]:
        """
        Return the decoded keys matching *pattern*.
        """
        if self._redis is not None and not self._redis_broken:
            try:
                return [
                    _decode(key)
                    for key in self._redis.scan_iter(match=pattern, count=200)
                ]
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("[usage] Redis scan failed: %s", exc)
                self._redis_broken = True
        with self._lock:
            return [key for key in self._memory if _memory_match(key, pattern)]

    def _list_key_ids(self, label: str) -> List[str]:
        """
        Return the key ids that have a bucket in *label*.
        """
        found = set()
        for key in self._scan(f"{USAGE_KEY_PREFIX}:*:{label}"):
            parts = key.split(":")
            # llm-router:usage:<key_id>:<period>.  The model roll‑ups and the
            # reservation buckets are four/five parts deep and land here too —
            # the length test is what keeps them out of the key list.
            if len(parts) == 4 and parts[0] == "llm-router":
                found.add(parts[2])
        return sorted(found)

    def _list_models(self, label: str) -> List[str]:
        """
        Return the model names that have a roll‑up in *label*.
        """
        prefix = f"{USAGE_KEY_PREFIX}:model:"
        found = set()
        for key in self._scan(f"{prefix}*:{label}"):
            if not key.startswith(prefix):
                continue
            name = key[len(prefix) :].rsplit(f":{label}", 1)[0]
            if name:
                found.add(name)
        return sorted(found)

    def _read_bucket(self, bucket: str) -> Dict[str, Any]:
        """
        Read one bucket, from Redis first and memory as the fallback.

        Counters come back as ints; the fields that are not counters — a
        roll‑up bucket's model name, a provider roll‑up's provider id — come
        back as the text they were written as.
        """
        if self._redis is not None and not self._redis_broken:
            try:
                raw = self._redis.hgetall(bucket) or {}
                if raw:
                    data: Dict[str, Any] = {}
                    for field, value in raw.items():
                        name = _decode(field)
                        data[name] = (
                            str(_decode(value))
                            if name in _TEXT_FIELDS
                            else int(value or 0)
                        )
                    return data
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("[usage] Redis read failed: %s", exc)
                self._redis_broken = True
        with self._lock:
            return dict(self._memory.get(bucket, {}))

    # ------------------------------------------------------------------ #
    # Clear
    # ------------------------------------------------------------------ #
    def clear(
        self,
        period: Optional[str] = None,
        all_periods: bool = False,
    ) -> Dict[str, Any]:
        """
        Delete the ledger buckets and report what went with them.

        One period, or every recorded one: a bucket is deleted when its own
        period matches (every bucket key ends with its ``YYYY-MM``), so the
        key buckets, the model roll‑ups, the per‑(key, model) breakdown and
        the reservation buckets of that period all go together — a month that
        is cleared without its holds would let the next request re‑add a hold
        on top of a counter the cleared holds no longer balance.

        The freed totals are summed from the **key** buckets only: the model
        roll‑ups and the breakdown buckets restate the same numbers per model,
        and summing them too would count every token three times.

        Prometheus counters are not touched — they are monotonic by design
        and a dashboard reads them with ``rate()`` — so a clear resets the
        ledger, the budget gate's settled history and ``/api/usage``, not the
        metrics feed.

        Parameters
        ----------
        period : Optional[str]
            ``YYYY-MM`` to clear; the current period when omitted.
        all_periods : bool
            Clear every recorded period instead of one.

        Returns
        -------
        Dict[str, Any]
            ``{"period", "all_periods", "backend", "buckets", "keys",
            "models", "key_models", "providers", "reservations", "tokens",
            "reserved_tokens", "cost_usd"}`` — what was deleted, counted by
            bucket kind, and what it had added up to.
        """
        label = None if all_periods else (period or current_period())
        pattern = (
            f"{USAGE_KEY_PREFIX}:*"
            if all_periods
            else f"{USAGE_KEY_PREFIX}:*:{label}"
        )
        summary: Dict[str, Any] = {
            "period": label or "*",
            "all_periods": bool(all_periods),
            "buckets": 0,
            "keys": 0,
            "models": 0,
            "key_models": 0,
            "providers": 0,
            "reservations": 0,
            "tokens": 0,
            "reserved_tokens": 0,
            "cost_usd": 0.0,
        }
        doomed: List[str] = []
        for bucket in sorted(self._scan(pattern)):
            kind = _classify_usage_bucket(bucket)
            data = self._read_bucket(bucket)
            if kind == "key":
                summary["keys"] += 1
                summary["tokens"] += int(data.get(FIELD_INPUT) or 0) + int(
                    data.get(FIELD_OUTPUT) or 0
                )
                summary["cost_usd"] += int(data.get(FIELD_COST) or 0)
            elif kind == "model":
                summary["models"] += 1
            elif kind == "keymodel":
                summary["key_models"] += 1
            elif kind == "provider":
                summary["providers"] += 1
            elif kind == "reservation":
                summary["reservations"] += 1
                summary["reserved_tokens"] += int(data.get(FIELD_RESERVED) or 0)
            doomed.append(bucket)

        summary["buckets"] = len(doomed)
        summary["cost_usd"] = round(summary["cost_usd"] / MICRO_UNITS, 6)
        # Read *after* the scan: a Redis that died under the clear has already
        # flipped the ledger to its memory backend, and the summary has to
        # name the backend the buckets were actually read from and deleted in.
        summary["backend"] = self.backend
        if doomed:
            self._delete_buckets(doomed)
        return summary

    def _delete_buckets(self, buckets: List[str]) -> None:
        """
        Delete *buckets* from the active backend, degrading like every write.
        """
        if self._redis is not None and not self._redis_broken:
            try:
                pipe = self._redis.pipeline()
                for bucket in buckets:
                    pipe.delete(bucket)
                pipe.execute()
                return
            except Exception as exc:  # a down Redis must not break the clear
                logger.debug("[usage] Redis delete failed: %s", exc)
                self._redis_broken = True
        with self._lock:
            for bucket in buckets:
                self._memory.pop(bucket, None)

    # ------------------------------------------------------------------ #
    # Reservations
    # ------------------------------------------------------------------ #
    def reserved_tokens(self, key_id: str, period: Optional[str] = None) -> int:
        """
        Return the tokens *key_id* has reserved but not settled yet.

        Parameters
        ----------
        key_id : str
            Key id.
        period : Optional[str]
            ``YYYY-MM``; the current period when omitted.

        Returns
        -------
        int
            Tokens held by the requests of this key that are still in flight.
        """
        data = self._read_bucket(reserve_bucket_key(key_id, period))
        return int(data.get(FIELD_RESERVED) or 0)

    def reserve_budget(
        self,
        key_id: str,
        budget: int,
        amount: int,
        period: Optional[str] = None,
    ) -> Optional[BudgetReservation]:
        """
        Hold *amount* tokens of a key's monthly budget for one request.

        The hold is what closes the overshoot a budget gate leaves open: the
        check reads the ledger *before* the request is served, so N concurrent
        requests all see the same total and all pass.  A hold is visible to the
        next request immediately, and :meth:`release` hands it back when the
        answer reports what it really used.

        Parameters
        ----------
        key_id : str
            Key whose budget is drawn on.
        budget : int
            Monthly token budget the hold is checked against.
        amount : int
            Tokens this request holds until it settles.
        period : Optional[str]
            ``YYYY-MM``; the current period when omitted.

        Returns
        -------
        Optional[BudgetReservation]
            The hold — ``allowed`` is ``False`` when even this request does not
            fit, in which case nothing was reserved and ``settle`` is a no‑op.
            ``None`` when there is nothing to hold: no estimate, or an estimate
            at least as large as the whole monthly budget — a hold that big
            could never be admitted, and the settled check has already decided.
        """
        label = period or current_period()
        amount = max(0, int(amount or 0))
        budget = int(budget or 0)
        if not self._enabled:
            return None
        if amount <= 0 or amount >= budget:
            return None
        settled, held = self._settled_and_held(key_id, label)

        redis_ok = self._redis is not None and not self._redis_broken
        if redis_ok:
            try:
                allowed, held_after = self._reserve_script()(
                    keys=[
                        bucket_key(key_id, label),
                        reserve_bucket_key(key_id, label),
                    ],
                    args=[amount, budget, RESERVE_TTL_SECONDS],
                )
                allowed = int(allowed) == 1
                held = int(held_after or 0)
                redis_ok = True
            except Exception as exc:  # a down Redis must not block auth
                logger.debug("[usage] Budget reserve failed: %s", exc)
                self._redis_broken = True
                redis_ok = False
        if not redis_ok:
            # Memory degradation — also the path a *failing script* takes:
            # without it ``allowed`` would be unbound and the hold would
            # crash the request instead of degrading.
            allowed = settled + held + amount <= budget
            if allowed:
                held += amount
                self._record_memory(
                    reserve_bucket_key(key_id, label), {FIELD_RESERVED: amount}
                )

        return BudgetReservation(
            ledger=self,
            key_id=key_id or ANONYMOUS_KEY_ID,
            period=label,
            amount=amount,
            allowed=allowed,
            held=held,
        )

    def release(self, reservation: BudgetReservation) -> int:
        """
        Hand one hold back and return what that key still holds.

        Parameters
        ----------
        reservation : BudgetReservation
            Hold to release; ignored when it was never allowed or already
            released.

        Returns
        -------
        int
            Tokens still held by this key's other in‑flight requests.
        """
        if reservation is None or not reservation.allowed or reservation.settled:
            return reservation.held if reservation is not None else 0
        reservation.settled = True
        bucket = reserve_bucket_key(reservation.key_id, reservation.period)
        if self._redis is not None and not self._redis_broken:
            try:
                left = int(
                    self._release_script()(keys=[bucket], args=[reservation.amount])
                    or 0
                )
                reservation.held = left
                return left
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("[usage] Budget release failed: %s", exc)
                self._redis_broken = True
        with self._lock:
            entry = self._memory.get(bucket, {})
            left = max(0, int(entry.get(FIELD_RESERVED) or 0) - reservation.amount)
            if left:
                entry[FIELD_RESERVED] = left
            else:
                entry.pop(FIELD_RESERVED, None)
            reservation.held = left
        return left

    def _settled_and_held(self, key_id: str, label: str) -> Tuple[int, int]:
        """
        Return ``(settled tokens, held tokens)`` for one key and period.
        """
        bucket = self._read_bucket(bucket_key(key_id, label))
        settled = int(bucket.get(FIELD_INPUT) or 0) + int(
            bucket.get(FIELD_OUTPUT) or 0
        )
        held = self.reserved_tokens(key_id, label)
        return settled, held

    def _reserve_script(self) -> Any:
        """
        Return the registered reserve script, building it once.
        """
        script = getattr(self, "_reserve_lua", None)
        if script is None and self._redis is not None:
            script = self._redis.register_script(_RESERVE_LUA)
            self._reserve_lua = script
        return script

    def _release_script(self) -> Any:
        """
        Return the registered release script, building it once.
        """
        script = getattr(self, "_release_lua", None)
        if script is None and self._redis is not None:
            script = self._redis.register_script(_RELEASE_LUA)
            self._release_lua = script
        return script


def _memory_match(key: str, pattern: str) -> bool:
    """
    Match an in‑memory bucket key against a Redis ``SCAN`` pattern.
    """
    import fnmatch

    return fnmatch.fnmatch(key, pattern)


def _classify_usage_bucket(key: str) -> str:
    """
    Return the kind of one ledger bucket: key, model, keymodel, provider or
    reservation.

    The kinds are told apart by the prefix segment **and** the depth of the
    key, because a key may be named ``model``, ``res`` or ``provider``:
    ``usage:res:2026-12`` (four parts) is a key's bucket, while
    ``usage:res:key:2026-12`` (five) is a reservation — a hold bucket always
    carries its key id after the prefix, and a roll‑up always carries a
    non‑empty slug.
    """
    parts = key.split(":")
    if len(parts) < 4 or parts[0] != "llm-router" or parts[1] != "usage":
        return "other"
    kind = parts[2]
    if kind == "res":
        return "reservation" if len(parts) >= 5 else "key"
    if kind == "model":
        return "model" if len(parts) >= 5 else "key"
    if kind == "keymodel":
        return "keymodel" if len(parts) >= 6 else "key"
    if kind == "provider":
        return "provider" if len(parts) >= 6 else "key"
    return "key"


class UsageReporter:
    """
    Reports the token usage of **one request** to every destination.

    The dispatcher builds one for a non‑streaming answer and
    :mod:`~llm_router_api.core.usage_tap` one per stream attempt, so
    :meth:`record` runs once per successful provider answer.
    """

    def __init__(
        self,
        metrics: Optional[Any] = None,
        provider: Optional[Any] = None,
        key_id: Optional[str] = None,
        ledger: Optional[TokenUsageLedger] = None,
        reservation: Optional[BudgetReservation] = None,
    ) -> None:
        """
        Create a reporter.

        Parameters
        ----------
        metrics : Optional[Any]
            :class:`~llm_router_api.core.router_metrics.RouterMetrics`, or
            ``None`` when Prometheus is off.
        provider : Optional[Any]
            The :class:`~llm_router_api.core.model_handler.ApiModel` that
            answered; it carries ``name``, ``api_type``, ``id`` and ``pricing``.
        key_id : Optional[str]
            Key that authenticated the request; read from ``flask.g`` when
            omitted.
        ledger : Optional[TokenUsageLedger]
            Ledger to accumulate into; the process‑wide one when omitted.
        reservation : Optional[BudgetReservation]
            Budget hold this request took while it was being authorized,
            released once the counts are in.  Read from ``flask.g`` when
            omitted, which is why it has to be resolved here and not when the
            stream ends.
        """
        self._metrics = metrics
        self._provider = provider
        self._key_id = key_id
        self._ledger = ledger if ledger is not None else get_usage_ledger()
        self._reservation = (
            reservation if reservation is not None else current_reservation()
        )
        self.recorded = False

    @property
    def reservation(self) -> Optional[BudgetReservation]:
        """
        Return the budget hold this reporter will release, if any.
        """
        return self._reservation

    @property
    def key_id(self) -> str:
        """
        Return the key id this reporter attributes usage to.
        """
        return self._key_id or current_key_id()

    def record(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> None:
        """
        Record one response.

        Parameters
        ----------
        prompt_tokens : int
            Prompt tokens reported by the provider.
        completion_tokens : int
            Completion tokens reported by the provider.
        cached_tokens : int
            The part of the prompt served from the provider's prefix cache —
            a subset of *prompt_tokens*, clamped to it.  It is priced at the
            ``cache`` price when the provider's block carries one and at the
            input price when it does not, and it is counted on its own beside
            the two directions in Prometheus — its cost rides along the same
            way, a subset of the input cost.
        """
        prompt_tokens = int(prompt_tokens or 0)
        completion_tokens = int(completion_tokens or 0)
        cached_tokens = max(0, min(int(cached_tokens or 0), prompt_tokens))
        if not prompt_tokens and not completion_tokens:
            # Nothing to count — but the hold still has to go back, or an
            # empty answer would tie up the budget until the bucket expires.
            if self._reservation is not None:
                _safe_release(self._reservation, 0)
            return

        provider = self._provider
        model_name = getattr(provider, "name", "") or ""
        provider_type = getattr(provider, "api_type", "") or "unknown"
        provider_id = getattr(provider, "id", "") or ""
        pricing = getattr(provider, "pricing", None)

        input_cost = 0.0
        cached_cost = 0.0
        output_cost = 0.0
        if pricing is not None and pricing.is_known():
            input_cost = pricing.cost_usd(prompt_tokens, 0, cached_tokens)
            cached_cost = pricing.cached_cost_usd(cached_tokens)
            output_cost = pricing.cost_usd(0, completion_tokens)
        cost_usd = input_cost + output_cost

        metrics = self._metrics
        if metrics is not None:
            if prompt_tokens:
                _safe_record(
                    metrics.record_tokens,
                    model_name=model_name,
                    direction="input",
                    count=prompt_tokens,
                    provider_type=provider_type,
                )
            if cached_tokens:
                # A subset of the input direction, not a third share of it:
                # summing the directions still double‑counts the cached part,
                # the same way input + output is the total, not a third.
                _safe_record(
                    metrics.record_tokens,
                    model_name=model_name,
                    direction="cached",
                    count=cached_tokens,
                    provider_type=provider_type,
                )
            if completion_tokens:
                _safe_record(
                    metrics.record_tokens,
                    model_name=model_name,
                    direction="output",
                    count=completion_tokens,
                    provider_type=provider_type,
                )
            for direction, usd in (
                ("input", input_cost),
                ("cached", cached_cost),
                ("output", output_cost),
            ):
                if usd:
                    _safe_record(
                        metrics.record_cost,
                        model_name=model_name,
                        direction=direction,
                        usd=round(usd, 8),
                        provider_type=provider_type,
                        provider_id=provider_id,
                    )

        self._ledger.record(
            key_id=self.key_id,
            model_name=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            input_cost_usd=input_cost,
            output_cost_usd=output_cost,
            cached_cost_usd=cached_cost,
            cached_tokens=cached_tokens,
            provider_id=provider_id,
        )
        self.recorded = True

        # The hold is handed back *after* the real usage is in, so the key is
        # never briefly under‑counted: for that one moment the budget counts
        # both the hold and the answer, which errs high, not low.  A request
        # that never gets here (every provider failed, the worker died) simply
        # keeps its hold until the reservation bucket expires.
        if self._reservation is not None:
            _safe_release(self._reservation, prompt_tokens + completion_tokens)


def _safe_release(reservation: BudgetReservation, actual_tokens: int) -> None:
    """
    Release a budget hold without letting it break the request that reports.

    Parameters
    ----------
    reservation : BudgetReservation
        Hold to release.
    actual_tokens : int
        Tokens the answer used; the release itself only needs the hold.
    """
    try:
        reservation.settle(actual_tokens)
    except Exception as exc:  # a broken release must not break accounting
        logger.debug("[usage] Budget release failed: %s", exc)


def _safe_record(func: Any, **kwargs: Any) -> None:
    """
    Call a metrics recorder without letting it break the request.
    """
    try:
        func(**kwargs)
    except Exception:  # pylint: disable=broad-exception-caught
        pass  # metrics must never break the request


_LEDGER: Optional[TokenUsageLedger] = None
_LEDGER_LOCK = threading.Lock()


def get_usage_ledger() -> TokenUsageLedger:
    """
    Return the process‑wide ledger, built on first use.
    """
    global _LEDGER  # pylint: disable=global-statement
    if _LEDGER is None:
        with _LEDGER_LOCK:
            if _LEDGER is None:
                from llm_router_api.base.constants import USAGE_TRACKING

                _LEDGER = TokenUsageLedger(enabled=USAGE_TRACKING)
    return _LEDGER
