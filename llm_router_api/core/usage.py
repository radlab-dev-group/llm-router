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

Costs are stored as **micro‑currency integers** (:data:`MICRO_UNITS`), because
``HINCRBY`` only counts integers and a float accumulated over a month of
requests would drift.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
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
FIELD_COST = "cost_micro"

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
        self._memory: Dict[str, Dict[str, int]] = {}
        self._retention_seconds = (
            max(1, int(retention_days or USAGE_RETENTION_DAYS)) * 86400
        )
        self._enabled = enabled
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
        period: Optional[str] = None,
    ) -> None:
        """
        Add one response to the key's bucket (and to the model's roll‑up).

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
            FIELD_COST: int(round(max(0.0, cost_usd) * MICRO_UNITS)),
        }

        buckets = [bucket_key(key_id or ANONYMOUS_KEY_ID, label)]
        if model_name:
            buckets.append(model_bucket_key(model_name, label))

        if self._record_redis(buckets, increments):
            return
        for bucket in buckets:
            self._record_memory(bucket, increments)

    def _record_redis(self, buckets: List[str], increments: Dict[str, int]) -> bool:
        """
        Write the increments to Redis; return ``False`` to fall back.
        """
        if self._redis is None:
            return False
        try:
            pipe = self._redis.pipeline()
            for bucket in buckets:
                for field, value in increments.items():
                    pipe.hincrby(bucket, field, value)
                pipe.expire(bucket, self._retention_seconds)
            pipe.execute()
            return True
        except Exception as exc:  # a down Redis must not break the request
            logger.debug("[usage] Redis ledger write failed: %s", exc)
            self._redis_broken = True
            return False

    def _record_memory(self, bucket: str, increments: Dict[str, int]) -> None:
        """
        Add the increments to the in‑memory ledger.
        """
        with self._lock:
            entry = self._memory.setdefault(bucket, {})
            for field, value in increments.items():
                entry[field] = entry.get(field, 0) + value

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

        One read for both numbers: the budget gate needs the pair, and reading
        the bucket twice would only ever widen the window between the two
        halves of the check.

        Parameters
        ----------
        key_id : str
            Key id.
        period : Optional[str]
            ``YYYY-MM``; the current period when omitted.

        Returns
        -------
        Tuple[int, float]
            ``(total_tokens, cost_usd)``, both ``0`` when nothing was recorded.
        """
        snapshot = self.snapshot(key_id=key_id, period=period, with_models=False)
        return (
            int(snapshot.get("total_tokens") or 0),
            float(snapshot.get("cost_usd") or 0.0),
        )

    def snapshot(
        self,
        key_id: Optional[str] = None,
        period: Optional[str] = None,
        with_models: bool = True,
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

        Returns
        -------
        Dict[str, Any]
            ``{"period", "key_id", "requests", "input_tokens",
            "output_tokens", "total_tokens", "cost_usd", "backend"}``, plus
            ``"by_model"`` when *with_models*.
        """
        label = period or current_period()
        keys: List[str] = [key_id] if key_id else self._list_key_ids(label)

        totals: Dict[str, int] = {
            FIELD_REQUESTS: 0,
            FIELD_INPUT: 0,
            FIELD_OUTPUT: 0,
            FIELD_COST: 0,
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
            "output_tokens": totals[FIELD_OUTPUT],
            "total_tokens": totals[FIELD_INPUT] + totals[FIELD_OUTPUT],
            "cost_usd": round(totals[FIELD_COST] / MICRO_UNITS, 6),
            "backend": self.backend,
        }
        if with_models:
            result["by_model"] = self._model_rows(label)
        return result

    def _model_rows(self, label: str) -> List[Dict[str, Any]]:
        """
        Return the per‑model roll‑up rows recorded in *label*.
        """
        rows: List[Dict[str, Any]] = []
        for model_name in self._list_models(label):
            data = self._read_bucket(model_bucket_key(model_name, label))
            if not data:
                continue
            prompt = int(data.get(FIELD_INPUT) or 0)
            completion = int(data.get(FIELD_OUTPUT) or 0)
            rows.append(
                {
                    "model": model_name,
                    "requests": int(data.get(FIELD_REQUESTS) or 0),
                    "input_tokens": prompt,
                    "output_tokens": completion,
                    "total_tokens": prompt + completion,
                    "cost_usd": round(
                        int(data.get(FIELD_COST) or 0) / MICRO_UNITS, 6
                    ),
                }
            )
        return rows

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
            # llm-router:usage:<key_id>:<period>  (model buckets have one more)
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

    def _read_bucket(self, bucket: str) -> Dict[str, int]:
        """
        Read one bucket, from Redis first and memory as the fallback.
        """
        if self._redis is not None and not self._redis_broken:
            try:
                raw = self._redis.hgetall(bucket) or {}
                if raw:
                    return {
                        _decode(field): int(value or 0)
                        for field, value in raw.items()
                    }
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("[usage] Redis read failed: %s", exc)
                self._redis_broken = True
        with self._lock:
            return dict(self._memory.get(bucket, {}))


def _memory_match(key: str, pattern: str) -> bool:
    """
    Match an in‑memory bucket key against a Redis ``SCAN`` pattern.
    """
    import fnmatch

    return fnmatch.fnmatch(key, pattern)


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
        """
        self._metrics = metrics
        self._provider = provider
        self._key_id = key_id
        self._ledger = ledger if ledger is not None else get_usage_ledger()
        self.recorded = False

    @property
    def key_id(self) -> str:
        """
        Return the key id this reporter attributes usage to.
        """
        return self._key_id or current_key_id()

    def record(self, prompt_tokens: int, completion_tokens: int) -> None:
        """
        Record one response.

        Parameters
        ----------
        prompt_tokens : int
            Prompt tokens reported by the provider.
        completion_tokens : int
            Completion tokens reported by the provider.
        """
        prompt_tokens = int(prompt_tokens or 0)
        completion_tokens = int(completion_tokens or 0)
        if not prompt_tokens and not completion_tokens:
            return

        provider = self._provider
        model_name = getattr(provider, "name", "") or ""
        provider_type = getattr(provider, "api_type", "") or "unknown"
        provider_id = getattr(provider, "id", "") or ""
        pricing = getattr(provider, "pricing", None)

        input_cost = 0.0
        output_cost = 0.0
        if pricing is not None and pricing.is_known():
            input_cost = pricing.cost_usd(prompt_tokens, 0)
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
            if completion_tokens:
                _safe_record(
                    metrics.record_tokens,
                    model_name=model_name,
                    direction="output",
                    count=completion_tokens,
                    provider_type=provider_type,
                )
            for direction, usd in (("input", input_cost), ("output", output_cost)):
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
        )
        self.recorded = True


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
