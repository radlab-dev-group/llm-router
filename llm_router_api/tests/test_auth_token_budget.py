"""
Tests for the *token budget* wiring: the ledger feeds the auth gate, and the
gate publishes what it knows for ``/api/usage``.

Three seams are covered, because a budget that is only half wired is worse
than none — it would deny keys while showing nobody what they spent:

* :class:`PermissionEngine` refuses a key whose ledger total reached
  ``budget_monthly_tokens``, and falls back to the stored counter when the
  caller did not look.
* :class:`AuthMiddleware` reads the ledger with the **real** key id, degrades
  to "not looked up" when the ledger is off or broken, and stashes the limit
  on ``g`` plus the gauge for ``key_budget_usage_tokens``.
* ``get:/api/usage`` is in the endpoint map, so a ``builtin`` key can actually
  read its own report (default-deny would otherwise answer 403).
"""

from __future__ import annotations

import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

from flask import Flask, g  # noqa: E402
from prometheus_client import CollectorRegistry  # noqa: E402

import llm_router_api.core.usage as usage_module  # noqa: E402
from llm_router_api.core.auth.metrics import AuthMetrics  # noqa: E402
from llm_router_api.core.auth.middleware import AuthMiddleware  # noqa: E402
from llm_router_api.core.auth.policies.engine import PermissionEngine  # noqa: E402
from llm_router_api.core.auth.policies.model import (  # noqa: E402
    EndpointPermission,
    EndpointPolicy,
)
from llm_router_api.core.auth.rate_limiter import RedisRateLimiter  # noqa: E402
from llm_router_api.core.usage import TokenUsageLedger  # noqa: E402
from llm_router_api.core.usage import UsageReporter  # noqa: E402
from llm_router_api.tests.test_auth_middleware import (  # noqa: E402
    FakeRequest,
    FakeStore,
    _active_record,
    _bearer,
)
from llm_router_api.tests.test_rate_limiter import FakeRedis  # noqa: E402

CHAT_PATH = "/v1/chat/completions"
CHAT = "post:/v1/chat/completions"
USAGE = "get:/api/usage"


def _policy(**kwargs: Any) -> EndpointPolicy:
    """Return a full‑access policy with the given extra fields."""
    data: Dict[str, Any] = {
        "can_access": True,
        "allowed_types": ("chat", "builtin"),
    }
    data.update(kwargs)
    return EndpointPolicy(**data)


def _engine(policy: EndpointPolicy) -> PermissionEngine:
    """Return an engine with *policy* registered as ``metered``."""
    return PermissionEngine(custom_policies={"metered": policy})


def _record(**overrides: Any) -> dict:
    """Return an active key record on the ``metered`` policy."""
    record = _active_record(policy_name="metered")
    record.update(overrides)
    return record


def _resolve(tokens_used: Optional[int], policy: Optional[EndpointPolicy] = None):
    """Resolve one chat request and return the permission."""
    engine = _engine(
        policy if policy is not None else _policy(budget_monthly_tokens=1000)
    )
    return engine.resolve(
        key_record=_record(),
        endpoint_key=CHAT,
        model_name="gpt-4o",
        client_ip="203.0.113.10",
        tokens_used=tokens_used,
    )


class TestPermissionModel:
    """The two new fields on :class:`EndpointPermission`."""

    def test_defaults_are_none(self):
        permission = EndpointPermission()
        assert permission.budget_monthly_tokens is None
        assert permission.tokens_used is None


class TestEngineBudgetGate:
    """The engine compares the passed total against the policy limit."""

    def test_under_budget_is_allowed(self):
        permission = _resolve(10)
        assert permission.allowed is True
        assert permission.budget_monthly_tokens == 1000
        assert permission.tokens_used == 10

    def test_at_the_limit_is_denied(self):
        assert _resolve(1000).allowed is False

    def test_over_the_limit_is_denied(self):
        assert _resolve(5000).allowed is False

    def test_zero_used_is_allowed(self):
        assert _resolve(0).allowed is True

    def test_none_falls_back_to_the_stored_counter(self):
        policy = _policy(budget_monthly_tokens=1000, budget_tokens_used=999)
        assert _resolve(None, policy).allowed is True

    def test_none_falls_back_and_denies(self):
        policy = _policy(budget_monthly_tokens=1000, budget_tokens_used=1000)
        assert _resolve(None, policy).allowed is False

    def test_passed_value_wins_over_the_stored_counter(self):
        """The ledger is authoritative; the stored field is a legacy fallback."""
        policy = _policy(budget_monthly_tokens=1000, budget_tokens_used=1000)
        assert _resolve(1, policy).allowed is True

    def test_a_policy_without_a_budget_ignores_the_total(self):
        permission = _resolve(10**12, _policy(budget_monthly_tokens=None))
        assert permission.allowed is True
        assert permission.budget_monthly_tokens is None

    def test_a_zero_budget_denies(self):
        assert _resolve(0, _policy(budget_monthly_tokens=0)).allowed is False

    def test_the_limit_travels_with_the_permission(self):
        """The caller publishes the gauge from the permission, not the policy."""
        policy = _policy(budget_monthly_tokens=4321)
        permission = _resolve(7, policy)
        assert (permission.budget_monthly_tokens, permission.tokens_used) == (
            4321,
            7,
        )

    def test_a_public_endpoint_carries_no_budget(self):
        engine = _engine(_policy(budget_monthly_tokens=1000))
        permission = engine.resolve(
            key_record=_record(), endpoint_key="get:/health", tokens_used=99999
        )
        assert permission.allowed is True
        assert permission.budget_monthly_tokens is None


class TestUsageEndpointIsMapped:
    """Default‑deny would answer 403 on an endpoint the map does not know."""

    def test_a_builtin_key_may_read_its_usage(self):
        policy = _policy(budget_monthly_tokens=1000)
        engine = _engine(policy)
        permission = engine.resolve(
            key_record=_record(), endpoint_key=USAGE, tokens_used=10
        )
        assert permission.allowed is True

    def test_a_chat_key_may_not_read_its_usage(self):
        engine = _engine(
            _policy(allowed_types=("chat",), budget_monthly_tokens=1000)
        )
        permission = engine.resolve(key_record=_record(), endpoint_key=USAGE)
        assert permission.allowed is False

    def test_an_exhausted_key_may_not_read_its_usage(self):
        engine = _engine(_policy(budget_monthly_tokens=1000))
        permission = engine.resolve(
            key_record=_record(), endpoint_key=USAGE, tokens_used=1000
        )
        assert permission.allowed is False


# ---------------------------------------------------------------------------
# Middleware side.
# ---------------------------------------------------------------------------
class _Ledger:
    """A ledger with fixed answers — the middleware only reads."""

    def __init__(
        self,
        tokens: Optional[int] = 0,
        enabled: bool = True,
        broken: bool = False,
        cost: float = 0.0,
    ) -> None:
        self.enabled = enabled
        self._tokens = tokens
        self._cost = cost
        self._broken = broken
        self.asked: List[str] = []

    def used_totals(
        self, key_id: str, period: Optional[str] = None
    ) -> Tuple[int, float]:
        if self._broken:
            raise ConnectionError("redis is down")
        self.asked.append(key_id)
        return int(self._tokens or 0), float(self._cost)


def _middleware(
    ledger: Any,
    record: Optional[dict] = None,
    policy: Optional[EndpointPolicy] = None,
) -> AuthMiddleware:
    """Return a middleware whose ledger lookup is the fake above."""
    return AuthMiddleware(
        FakeStore(record if record is not None else _record()),
        RedisRateLimiter(redis_client=FakeRedis(), window=60),
        _engine(
            policy if policy is not None else _policy(budget_monthly_tokens=1000)
        ),
        {
            "public_endpoints": "/, /metrics, /health",
            "auth_failure_limit": 0,
            "trusted_proxies": "",
        },
    )


def _gauge(
    registry: CollectorRegistry, key_id: str = "key-test", total: int = 1000
) -> Optional[float]:
    """Read the budget gauge of one key out of *registry*."""
    return registry.get_sample_value(
        "key_budget_usage_tokens", {"key_id": key_id, "budget_total": str(total)}
    )


def _cost_gauge(
    registry: CollectorRegistry, key_id: str = "key-test", total: float = 25.0
) -> Optional[float]:
    """Read the cost budget gauge of one key out of *registry*."""
    return registry.get_sample_value(
        "key_budget_usage_cost_usd",
        {"key_id": key_id, "budget_total": str(total)},
    )


def _authorize(
    middleware: AuthMiddleware,
    ledger: Any,
    monkeypatch: Any,
    with_metrics: bool = True,
    path: str = CHAT_PATH,
) -> Any:
    """
    Run one authenticated request through *middleware*.

    The ledger and the metrics extension are injected the way production does
    it: a module‑level ledger and ``current_app.extensions["auth_metrics"]``.

    Parameters
    ----------
    middleware : AuthMiddleware
        Middleware under test.
    ledger : Any
        Ledger the middleware has to read.
    monkeypatch : Any
        pytest monkeypatch, used to swap ``get_usage_ledger``.
    with_metrics : bool
        Register an ``auth_metrics`` extension on the app.
    path : str
        Request path (and endpoint key).

    Returns
    -------
    Any
        The :class:`AuthResult`.
    """
    monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
    app = Flask("budget-test")
    if with_metrics:
        app.extensions["auth_metrics"] = AuthMetrics(registry=CollectorRegistry())
    request = FakeRequest(
        path=path,
        method="GET" if path == "/api/usage" else "POST",
        headers=_bearer(),
    )
    with app.test_request_context(path, method=request.method, headers=_bearer()):
        return middleware.get_auth_result(request)


class TestMiddlewareLedgerLookup:
    """The middleware reads the ledger before the policy check."""

    def test_the_real_key_id_is_used(self, monkeypatch):
        ledger = _Ledger(tokens=10)
        _authorize(_middleware(ledger), ledger, monkeypatch)
        assert ledger.asked == ["key-test"]

    def test_an_exhausted_key_is_denied(self, monkeypatch):
        ledger = _Ledger(tokens=1000)
        result = _authorize(_middleware(ledger), ledger, monkeypatch)
        assert result.allowed is False
        assert result.reason == "endpoint_denied_by_policy"
        assert result.status_code == 403

    def test_a_key_under_budget_is_allowed(self, monkeypatch):
        ledger = _Ledger(tokens=999)
        result = _authorize(_middleware(ledger), ledger, monkeypatch)
        assert result.allowed is True
        assert result.reason == "authenticated"

    def test_a_disabled_ledger_falls_back_to_the_stored_counter(self, monkeypatch):
        ledger = _Ledger(tokens=10, enabled=False)
        result = _authorize(_middleware(ledger), ledger, monkeypatch)
        assert result.allowed is True
        assert ledger.asked == []

    def test_a_broken_ledger_does_not_block_auth(self, monkeypatch):
        ledger = _Ledger(broken=True)
        result = _authorize(_middleware(ledger), ledger, monkeypatch)
        assert result.allowed is True

    def test_the_lookup_happens_once_per_request(self, monkeypatch):
        ledger = _Ledger(tokens=10)
        _authorize(_middleware(ledger), ledger, monkeypatch)
        assert len(ledger.asked) == 1

    def test_a_real_ledger_is_read_end_to_end(self, monkeypatch):
        """The actual ledger class, not a fake: recorded usage decides the gate."""
        real = TokenUsageLedger(redis_client=None)
        real.record("key-test", "gpt-4o", 400, 599)
        assert real.used_tokens("key-test") == 999
        assert _authorize(_middleware(real), real, monkeypatch).allowed is True

        real.record("key-test", "gpt-4o", 0, 1)
        assert real.used_tokens("key-test") == 1000
        assert _authorize(_middleware(real), real, monkeypatch).allowed is False


class TestBudgetPublishing:
    """The gauge and the ``g`` fields that ``/api/usage`` reads."""

    def test_g_carries_the_budget(self, monkeypatch):
        ledger = _Ledger(tokens=123)
        middleware = _middleware(ledger)
        monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
        app = Flask("budget-test")
        request = FakeRequest(
            path="/v1/chat/completions", method="POST", headers=_bearer()
        )
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            middleware.get_auth_result(request)
            assert g.api_key_budget == 1000
            assert g.api_key_tokens_used == 123

    def test_the_gauge_is_set(self, monkeypatch):
        ledger = _Ledger(tokens=123)
        app = Flask("budget-test")
        registry = CollectorRegistry()
        app.extensions["auth_metrics"] = AuthMetrics(registry=registry)
        monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
        request = FakeRequest(
            path="/v1/chat/completions", method="POST", headers=_bearer()
        )
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            _middleware(ledger).get_auth_result(request)
        assert _gauge(registry) == 123.0

    def test_no_gauge_without_a_budget(self, monkeypatch):
        ledger = _Ledger(tokens=123)
        app = Flask("budget-test")
        registry = CollectorRegistry()
        app.extensions["auth_metrics"] = AuthMetrics(registry=registry)
        monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
        middleware = _middleware(ledger, policy=_policy(budget_monthly_tokens=None))
        request = FakeRequest(
            path="/v1/chat/completions", method="POST", headers=_bearer()
        )
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
        assert _gauge(registry) is None

    def test_no_extension_is_not_fatal(self, monkeypatch):
        """No ``auth_metrics`` on the app: the ledger view must still work."""
        ledger = _Ledger(tokens=123)
        result = _authorize(
            _middleware(ledger), ledger, monkeypatch, with_metrics=False
        )
        assert result.allowed is True

    def test_a_broken_gauge_does_not_break_auth(self, monkeypatch):
        ledger = _Ledger(tokens=123)

        class Exploding:
            def set_budget(self, key_id: str, used: int, total: int) -> None:
                raise RuntimeError("prometheus blew up")

        monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
        app = Flask("budget-test")
        app.extensions["auth_metrics"] = Exploding()
        request = FakeRequest(
            path="/v1/chat/completions", method="POST", headers=_bearer()
        )
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert _middleware(ledger).get_auth_result(request).allowed is True

    def test_the_usage_endpoint_can_be_read(self, monkeypatch):
        """A ``builtin`` key authorized on ``get:/api/usage`` publishes too."""
        ledger = _Ledger(tokens=7)
        app = Flask("budget-test")
        registry = CollectorRegistry()
        app.extensions["auth_metrics"] = AuthMetrics(registry=registry)
        monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
        request = FakeRequest(path="/api/usage", method="GET", headers=_bearer())
        with app.test_request_context("/api/usage", headers=_bearer()):
            result = _middleware(ledger).get_auth_result(request)
        assert result.allowed is True
        assert _gauge(registry) == 7.0


# ---------------------------------------------------------------------------
# The second budget: money.
# ---------------------------------------------------------------------------
class TestCostBudgetGate:
    """
    ``budget_monthly_cost_usd`` is an independent limit.

    Tokens and money are not the same unit — 1M tokens of a local vLLM cost
    nothing while 1M of an Opus deployment costs $75 — so a policy may cap
    either one, both, or neither, and each cap has to be able to deny on its
    own.
    """

    def test_the_permission_carries_both_budgets(self):
        engine = _engine(
            _policy(budget_monthly_tokens=1000, budget_monthly_cost_usd=25.0)
        )
        permission = engine.resolve(
            key_record=_record(),
            endpoint_key=CHAT,
            tokens_used=10,
            cost_used=3.5,
        )
        assert permission.allowed is True
        assert permission.budget_monthly_cost_usd == 25.0
        assert permission.cost_used == 3.5

    def test_a_key_that_spent_too_much_is_denied(self):
        engine = _engine(_policy(budget_monthly_cost_usd=25.0))
        permission = engine.resolve(
            key_record=_record(), endpoint_key=CHAT, cost_used=25.0
        )
        assert permission.allowed is False

    def test_a_key_just_under_the_cost_budget_is_allowed(self):
        engine = _engine(_policy(budget_monthly_cost_usd=25.0))
        permission = engine.resolve(
            key_record=_record(), endpoint_key=CHAT, cost_used=24.999
        )
        assert permission.allowed is True

    def test_a_cost_budget_alone_denies_without_a_token_budget(self):
        """No ``budget_monthly_tokens``: tokens are unlimited, money is not."""
        engine = _engine(_policy(budget_monthly_cost_usd=10.0))
        permission = engine.resolve(
            key_record=_record(),
            endpoint_key=CHAT,
            tokens_used=10_000_000,
            cost_used=10.0,
        )
        assert permission.allowed is False

    def test_either_budget_can_deny_on_its_own(self):
        policy = _policy(budget_monthly_tokens=1000, budget_monthly_cost_usd=25.0)
        by_tokens = _engine(policy).resolve(
            key_record=_record(), endpoint_key=CHAT, tokens_used=1000, cost_used=1.0
        )
        by_cost = _engine(policy).resolve(
            key_record=_record(), endpoint_key=CHAT, tokens_used=1, cost_used=25.0
        )
        under_both = _engine(policy).resolve(
            key_record=_record(), endpoint_key=CHAT, tokens_used=999, cost_used=24.0
        )
        assert by_tokens.allowed is False
        assert by_cost.allowed is False
        assert under_both.allowed is True

    def test_the_stored_counter_is_the_fallback(self):
        policy = _policy(budget_monthly_cost_usd=25.0, budget_cost_used=30.0)
        permission = _engine(policy).resolve(key_record=_record(), endpoint_key=CHAT)
        assert permission.allowed is False

    def test_an_override_can_set_a_cost_budget(self):
        """A partial override used to drop every field it did not know."""
        engine = PermissionEngine()
        policy = engine._parse_override(
            {
                "rate_limit": 30,
                "budget_monthly_tokens": 5000,
                "budget_monthly_cost_usd": "12.5",
                "model_whitelist": ["gpt-4o"],
            }
        )
        assert policy.rate_limit == 30
        assert policy.budget_monthly_tokens == 5000
        assert policy.budget_monthly_cost_usd == 12.5
        assert policy.model_whitelist == ("gpt-4o",)
        assert policy.ip_whitelist is None


class TestCostBudgetMiddleware:
    """The middleware reads the money the same way it reads the tokens."""

    def test_a_key_that_spent_too_much_is_denied(self, monkeypatch):
        ledger = _Ledger(tokens=1, cost=25.0)
        result = _authorize(
            _middleware(ledger, policy=_policy(budget_monthly_cost_usd=25.0)),
            ledger,
            monkeypatch,
        )
        assert result.allowed is False
        assert result.reason == "endpoint_denied_by_policy"

    def test_one_ledger_read_serves_both_budgets(self, monkeypatch):
        """Tokens and money come from the same read, not two."""
        ledger = _Ledger(tokens=10, cost=2.0)
        _authorize(
            _middleware(ledger, policy=_policy(budget_monthly_cost_usd=25.0)),
            ledger,
            monkeypatch,
        )
        assert ledger.asked == ["key-test"]

    def test_the_cost_gauge_is_set(self, monkeypatch):
        ledger = _Ledger(tokens=10, cost=4.25)
        registry = CollectorRegistry()
        app = Flask("budget-test")
        app.extensions["auth_metrics"] = AuthMetrics(registry=registry)
        monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
        middleware = _middleware(
            ledger, policy=_policy(budget_monthly_cost_usd=25.0)
        )
        request = FakeRequest(
            path="/v1/chat/completions", method="POST", headers=_bearer()
        )
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
        assert _cost_gauge(registry) == 4.25

    def test_g_carries_the_cost_budget(self, monkeypatch):
        ledger = _Ledger(tokens=10, cost=4.25)
        monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
        app = Flask("budget-test")
        middleware = _middleware(
            ledger, policy=_policy(budget_monthly_cost_usd=25.0)
        )
        request = FakeRequest(
            path="/v1/chat/completions", method="POST", headers=_bearer()
        )
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
            assert g.api_key_budget_cost_usd == 25.0
            assert g.api_key_cost_used == 4.25
            # The token budget was never declared, so its gauge stays unset.
            assert getattr(g, "api_key_budget", None) is None
            assert getattr(g, "api_key_tokens_used", None) is None

    def test_a_cost_budget_alone_leaves_the_token_gauge_unset(self, monkeypatch):
        """One series per declared dimension, not one sparse gauge."""
        ledger = _Ledger(tokens=10, cost=1.0)
        registry = CollectorRegistry()
        app = Flask("budget-test")
        app.extensions["auth_metrics"] = AuthMetrics(registry=registry)
        monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
        middleware = _middleware(
            ledger, policy=_policy(budget_monthly_cost_usd=25.0)
        )
        request = FakeRequest(
            path="/v1/chat/completions", method="POST", headers=_bearer()
        )
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
        assert (
            registry.get_sample_value(
                "key_budget_usage_tokens",
                {"key_id": "key-test", "budget_total": "1000"},
            )
            is None
        )

    def test_a_real_ledger_cost_reaches_the_gate(self, monkeypatch):
        """Recorded cost, priced by the ledger, decides the gate."""
        real = TokenUsageLedger(redis_client=None)
        real.record("key-test", "aws/claude-4-opus", 1_000_000, 0, cost_usd=15.0)
        middleware = _middleware(real, policy=_policy(budget_monthly_cost_usd=25.0))
        assert _authorize(middleware, real, monkeypatch).allowed is True

        real.record("key-test", "aws/claude-4-opus", 0, 0 + 1, cost_usd=10.0)
        assert _authorize(middleware, real, monkeypatch).allowed is False


# ---------------------------------------------------------------------------
# The reservation: a budget the requests in flight also see.
# ---------------------------------------------------------------------------
class _ReservingLedger:
    """
    A ledger that can hold a budget — the fake above only reads.

    Delegates the reads to a real in‑memory ledger and keeps the holds in the
    same place, so the middleware sees one object that behaves like the
    production one.
    """

    def __init__(
        self,
        tokens: int = 0,
        cost: float = 0.0,
        enabled: bool = True,
    ) -> None:
        self._tokens = tokens
        self._cost = cost
        self.enabled = enabled
        self.holds: List[int] = []
        self.released: List[int] = []
        self.refused: List[int] = []

    def used_totals(
        self, key_id: str, period: Optional[str] = None
    ) -> Tuple[int, float]:
        return int(self._tokens or 0) + sum(self.holds), float(self._cost)

    def reserve_budget(self, key_id, budget, amount, period=None):
        total = int(self._tokens or 0) + sum(self.holds)
        if total + amount > int(budget):
            self.refused.append(amount)
            return _Hold(ledger=self, amount=amount, allowed=False)
        self.holds.append(amount)
        return _Hold(ledger=self, amount=amount, allowed=True)

    def release(self, reservation):
        if reservation.amount in self.holds:
            self.holds.remove(reservation.amount)
        self.released.append(reservation.amount)
        return sum(self.holds)


class _Hold:
    """The slice of the fake ledger's budget one request holds."""

    def __init__(self, ledger: _ReservingLedger, amount: int, allowed: bool) -> None:
        self._ledger = ledger
        self.amount = amount
        self.allowed = allowed
        self.settled = False

    def settle(self, actual_tokens: int = 0) -> int:
        self.settled = True
        return self._ledger.release(self)


def _reserve_middleware(
    ledger: Any,
    monkeypatch: Any,
    budget: Optional[int] = 1000,
    reserve_tokens: int = 400,
    json_data: Optional[dict] = None,
) -> Tuple[AuthMiddleware, Any]:
    """Return a middleware with a budget and a reservation‑capable ledger."""
    import llm_router_api.base.constants as constants

    monkeypatch.setattr(constants, "USAGE_BUDGET_RESERVE", True)
    monkeypatch.setattr(constants, "BUDGET_RESERVE_TOKENS", reserve_tokens)
    monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
    policy = (
        _policy(budget_monthly_tokens=budget) if budget is not None else _policy()
    )
    middleware = _middleware(ledger, policy=policy)
    request = FakeRequest(
        path="/v1/chat/completions",
        method="POST",
        headers=_bearer(),
        json_data=json_data,
    )
    return middleware, request


class TestBudgetReservation:
    """
    The hold a request takes while it is in flight.

    The gate reads the ledger *before* the request is served, so N concurrent
    requests all see the same total and all pass.  A hold closes that window —
    and a request that is about to be rate‑limited must not tie up the budget
    on the way out.
    """

    def test_an_allowed_request_holds_its_slice(self, monkeypatch):
        ledger = _ReservingLedger()
        middleware, request = _reserve_middleware(ledger, monkeypatch)
        app = Flask("reserve-test")
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
        assert ledger.holds == [400]

    def test_the_hold_is_stashed_for_the_reporter(self, monkeypatch):
        ledger = _ReservingLedger()
        middleware, request = _reserve_middleware(ledger, monkeypatch)
        app = Flask("reserve-test")
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
            hold = getattr(g, "api_key_reservation", None)
            assert hold is not None
            assert hold.amount == 400
            hold.settle(100)
        assert ledger.released == [400]
        assert ledger.holds == []

    def test_the_next_request_sees_the_hold(self, monkeypatch):
        ledger = _ReservingLedger(tokens=0)
        middleware, request = _reserve_middleware(ledger, monkeypatch, budget=1000)
        app = Flask("reserve-test")
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
            # 600 of the 1000 are held, so 500 more still fit.
            second = middleware.get_auth_result(request)
            assert second.allowed is True
            assert getattr(g, "api_key_reservation", None) is not None

    def test_a_request_that_does_not_fit_is_answered_with_429(self, monkeypatch):
        ledger = _ReservingLedger(tokens=800)
        middleware, request = _reserve_middleware(ledger, monkeypatch, budget=1000)
        app = Flask("reserve-test")
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            result = middleware.get_auth_result(request)
        assert result.allowed is False
        assert result.reason == "budget_exceeded"
        assert result.status_code == 429
        assert result.headers["Retry-After"] == "30"
        assert ledger.holds == []

    def test_the_estimate_comes_from_the_request(self, monkeypatch):
        ledger = _ReservingLedger()
        middleware, request = _reserve_middleware(
            ledger,
            monkeypatch,
            budget=100_000,
            reserve_tokens=400,
            json_data={"max_tokens": 2048},
        )
        app = Flask("reserve-test")
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
            hold = getattr(g, "api_key_reservation", None)
            assert hold is not None
            assert hold.amount == 2048

    def test_anthropic_and_ollama_name_their_ceiling_differently(self, monkeypatch):
        ledger = _ReservingLedger()
        for field in ("max_completion_tokens", "max_new_tokens", "num_predict"):
            ledger.holds.clear()
            middleware, request = _reserve_middleware(
                ledger,
                monkeypatch,
                budget=100_000,
                json_data={field: 777},
            )
            app = Flask("reserve-test")
            with app.test_request_context(
                "/v1/chat/completions", method="POST", headers=_bearer()
            ):
                assert middleware.get_auth_result(request).allowed is True
                hold = getattr(g, "api_key_reservation", None)
                assert hold is not None
                assert hold.amount == 777

    def test_the_configured_default_is_the_fallback(self, monkeypatch):
        ledger = _ReservingLedger()
        middleware, request = _reserve_middleware(
            ledger, monkeypatch, budget=100_000, reserve_tokens=1234
        )
        assert (
            AuthMiddleware._reserve_estimate(request, 1234) == 1234  # noqa: SLF001
        )

    def test_a_key_without_a_token_budget_holds_nothing(self, monkeypatch):
        ledger = _ReservingLedger()
        middleware, request = _reserve_middleware(ledger, monkeypatch, budget=None)
        app = Flask("reserve-test")
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
            assert getattr(g, "api_key_reservation", None) is None
        assert ledger.holds == []

    def test_the_switch_turns_it_off(self, monkeypatch):
        import llm_router_api.base.constants as constants

        ledger = _ReservingLedger()
        monkeypatch.setattr(constants, "USAGE_BUDGET_RESERVE", False)
        monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
        middleware = _middleware(ledger, policy=_policy(budget_monthly_tokens=1000))
        request = FakeRequest(
            path="/v1/chat/completions", method="POST", headers=_bearer()
        )
        app = Flask("reserve-test")
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
        assert ledger.holds == []

    def test_a_ledger_that_is_off_holds_nothing(self, monkeypatch):
        ledger = _ReservingLedger(enabled=False)
        middleware, request = _reserve_middleware(ledger, monkeypatch)
        app = Flask("reserve-test")
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
        assert ledger.holds == []

    def test_a_ledger_that_raises_does_not_block_the_request(self, monkeypatch):
        class Exploding:
            enabled = True

            def used_totals(self, key_id, period=None):
                return 0, 0.0

            def reserve_budget(self, *args, **kwargs):
                raise ConnectionError("redis is down")

        middleware, request = _reserve_middleware(Exploding(), monkeypatch)
        app = Flask("reserve-test")
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True

    def test_a_real_ledger_holds_and_releases(self, monkeypatch):
        """The actual ledger, end to end: hold, then the answer settles it."""
        real = TokenUsageLedger(redis_client=None)
        middleware, request = _reserve_middleware(
            real, monkeypatch, budget=100_000, reserve_tokens=500
        )
        app = Flask("reserve-test")
        with app.test_request_context(
            "/v1/chat/completions", method="POST", headers=_bearer()
        ):
            assert middleware.get_auth_result(request).allowed is True
            hold = getattr(g, "api_key_reservation", None)
            assert real.used_totals("key-test")[0] == 500
            reporter = UsageReporter(
                provider=None, key_id="key-test", ledger=real, reservation=hold
            )
            reporter.record(120, 30)
        assert real.used_totals("key-test") == (150, 0.0)
