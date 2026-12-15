"""
Tests for :class:`llm_router_api.endpoints.builtin.builtin_usage.Usage`.

The endpoint is a thin reader of the ledger, so the interesting behaviour is
all in *whose* numbers are returned: the calling key by default, another key
when ``key_id`` is given, and the budget block only for the caller's own view.
``flask``'s request context is the switch that decides all three, so it is
built explicitly here rather than driven through the WSGI app.
"""

from __future__ import annotations

import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from typing import Any, Dict, Optional  # noqa: E402

from flask import Flask, g  # noqa: E402

import llm_router_api.core.usage as usage_module  # noqa: E402
from llm_router_api.base.constants import DEFAULT_API_PREFIX  # noqa: E402
from llm_router_api.core.usage import (  # noqa: E402
    ANONYMOUS_KEY_ID,
    TokenUsageLedger,
)
from llm_router_api.endpoints.builtin.builtin_usage import (  # noqa: E402
    Usage,
    UsageClear,
)
from llm_router_api.register.register import (  # noqa: E402
    FlaskEndpointRegistrar,
)

PERIOD = "2026-12"

_FLASK_APP = Flask("usage-endpoint-test")


def _ledger() -> TokenUsageLedger:
    """Return an in‑memory ledger with two keys and two models recorded."""
    ledger = TokenUsageLedger(redis_client=None)
    ledger.record(
        "k1",
        "google/gemma-3",
        100,
        20,
        0.25,
        input_cost_usd=0.05,
        output_cost_usd=0.20,
        cached_tokens=40,
        cached_cost_usd=0.02,
        provider_id="gemma-7000",
        period=PERIOD,
    )
    ledger.record(
        "k1",
        "claude-4-opus",
        300,
        50,
        8.25,
        input_cost_usd=0.75,
        output_cost_usd=7.50,
        provider_id="opus-7000",
        period=PERIOD,
    )
    ledger.record(
        "k2",
        "google/gemma-3",
        7,
        3,
        0.0,
        provider_id="gemma-69:7000",
        period=PERIOD,
    )
    return ledger


def _report(
    params: Optional[Dict[str, Any]] = None,
    key_id: Optional[str] = None,
    budget: Optional[int] = None,
    tokens_used: int = 0,
    cost_budget: Optional[float] = None,
    cost_used: float = 0.0,
    monkeypatch: Any = None,
    ledger: Optional[TokenUsageLedger] = None,
) -> Dict[str, Any]:
    """
    Call :meth:`Usage.prepare_payload` and return the body.

    Parameters
    ----------
    params : Optional[Dict[str, Any]]
        Query parameters to pass.
    key_id : Optional[str]
        Key the request authenticated as; ``None`` means *no request context*.
    budget : Optional[int]
        ``budget_monthly_tokens`` of the calling key's policy.
    tokens_used : int
        Tokens the middleware already read for the budget block.
    cost_budget : Optional[float]
        ``budget_monthly_cost_usd`` of the calling key's policy.
    cost_used : float
        USD the middleware already read for the budget block.
    monkeypatch : Any
        pytest monkeypatch, used to swap the process‑wide ledger.
    ledger : Optional[TokenUsageLedger]
        Ledger to serve; a populated one when omitted.

    Returns
    -------
    Dict[str, Any]
        The ``body`` of the response envelope.
    """
    if monkeypatch is not None:
        monkeypatch.setattr(
            usage_module,
            "get_usage_ledger",
            lambda: ledger if ledger is not None else _ledger(),
        )

    endpoint = Usage()
    context = None
    if key_id is not None:
        context = _FLASK_APP.test_request_context("/api/usage")
        context.push()
    try:
        if key_id is not None:
            g.api_key_id = key_id
            if budget is not None:
                g.api_key_budget = budget
                g.api_key_tokens_used = tokens_used
            if cost_budget is not None:
                g.api_key_budget_cost_usd = cost_budget
                g.api_key_cost_used = cost_used
        out = endpoint.prepare_payload(params)
    finally:
        if context is not None:
            context.pop()
    assert out["status"] is True
    return out["body"]


def _clear_report(
    params: Optional[Dict[str, Any]] = None,
    monkeypatch: Any = None,
    ledger: Optional[TokenUsageLedger] = None,
) -> Dict[str, Any]:
    """
    Call :meth:`UsageClear.prepare_payload` and return the body.

    Parameters
    ----------
    params : Optional[Dict[str, Any]]
        Query parameters to pass.
    monkeypatch : Any
        pytest monkeypatch, used to swap the process‑wide ledger.
    ledger : Optional[TokenUsageLedger]
        Ledger to serve; a populated one when omitted.

    Returns
    -------
    Dict[str, Any]
        The ``body`` of the response envelope.
    """
    if monkeypatch is not None:
        monkeypatch.setattr(
            usage_module,
            "get_usage_ledger",
            lambda: ledger if ledger is not None else _ledger(),
        )
    endpoint = UsageClear()
    out = endpoint.prepare_payload(params)
    assert out["status"] is True
    return out["body"]


class TestEnvelope:
    """The response shape the client sees."""

    def test_status_and_summary_fields(self, monkeypatch):
        body = _report(key_id="k1", monkeypatch=monkeypatch)
        assert body["requests"] == 2
        assert body["input_tokens"] == 400
        assert body["output_tokens"] == 70
        assert body["total_tokens"] == 470
        assert body["cost_usd"] == 8.5
        assert body["period"] == PERIOD
        assert body["backend"] == "memory"
        assert body["currency"] == "USD"

    def test_direct_return_is_set(self, monkeypatch):
        endpoint = Usage()
        endpoint.prepare_payload(None)
        assert endpoint.direct_return is True

    def test_no_extra_fields_leak(self, monkeypatch):
        body = _report(key_id="k1", monkeypatch=monkeypatch)
        assert set(body) == {
            "requests",
            "input_tokens",
            "cached_tokens",
            "output_tokens",
            "total_tokens",
            "input_cost_usd",
            "cached_cost_usd",
            "output_cost_usd",
            "cost_usd",
            "period",
            "key_id",
            "backend",
            "currency",
            "by_model",
        }

    def test_the_summary_carries_the_split_and_the_cache(self, monkeypatch):
        body = _report(key_id="k1", monkeypatch=monkeypatch)
        assert body["input_cost_usd"] == 0.8
        assert body["output_cost_usd"] == 7.7
        assert body["cached_cost_usd"] == 0.02
        assert body["cached_tokens"] == 40
        rows = {row["model"]: row for row in body["by_model"]}
        assert rows["google/gemma-3"]["cached_tokens"] == 40
        assert rows["google/gemma-3"]["cached_cost_usd"] == 0.02
        assert rows["claude-4-opus"]["cached_tokens"] == 0
        assert rows["claude-4-opus"]["cached_cost_usd"] == 0.0


class TestWhoseUsage:
    """The calling key by default, another key on request, all keys anonymous."""

    def test_caller_key_by_default(self, monkeypatch):
        body = _report(key_id="k1", monkeypatch=monkeypatch)
        assert body["key_id"] == "k1"
        assert body["total_tokens"] == 470

    def test_another_key_on_request(self, monkeypatch):
        body = _report({"key_id": "k2"}, key_id="k1", monkeypatch=monkeypatch)
        assert body["key_id"] == "k2"
        assert body["total_tokens"] == 10

    def test_blank_key_id_falls_back_to_the_caller(self, monkeypatch):
        body = _report({"key_id": "   "}, key_id="k1", monkeypatch=monkeypatch)
        assert body["key_id"] == "k1"

    def test_no_request_context_reports_every_key(self, monkeypatch):
        body = _report(monkeypatch=monkeypatch)
        assert body["key_id"] == "*"
        assert body["total_tokens"] == 480

    def test_anonymous_caller_without_a_key_id(self, monkeypatch):
        """Auth off: ``current_key_id`` is anonymous, so every key is summed."""
        body = _report(key_id=ANONYMOUS_KEY_ID, monkeypatch=monkeypatch)
        assert body["key_id"] == "*"

    def test_a_period_can_be_requested(self, monkeypatch):
        body = _report({"period": "2026-11"}, key_id="k1", monkeypatch=monkeypatch)
        assert body["period"] == "2026-11"
        assert body["requests"] == 0

    def test_the_current_period_is_the_default(self, monkeypatch):
        body = _report(key_id="k1", monkeypatch=monkeypatch)
        assert body["period"] == usage_module.current_period()

    def test_an_unknown_key_reads_as_zero(self, monkeypatch):
        body = _report({"key_id": "nope"}, key_id="k1", monkeypatch=monkeypatch)
        assert body["requests"] == 0
        assert body["cost_usd"] == 0.0


class TestByModel:
    """The per‑model roll‑up, and the switch to skip it."""

    def test_rows_are_included_by_default(self, monkeypatch):
        rows = _report(key_id="k1", monkeypatch=monkeypatch)["by_model"]
        assert [row["model"] for row in rows] == [
            "claude-4-opus",
            "google/gemma-3",
        ]

    def test_false_skips_the_rows(self, monkeypatch):
        body = _report({"by_model": "false"}, key_id="k1", monkeypatch=monkeypatch)
        assert "by_model" not in body

    def test_zero_skips_the_rows(self, monkeypatch):
        body = _report({"by_model": 0}, key_id="k1", monkeypatch=monkeypatch)
        assert "by_model" not in body

    def test_no_skips_the_rows(self, monkeypatch):
        body = _report({"by_model": "NO"}, key_id="k1", monkeypatch=monkeypatch)
        assert "by_model" not in body

    def test_rows_are_fleet_wide_not_per_key(self, monkeypatch):
        """A key with no usage yet still sees what the router spent in total."""
        body = _report({"key_id": "fresh"}, key_id="fresh", monkeypatch=monkeypatch)
        assert [row["model"] for row in body["by_model"]] == [
            "claude-4-opus",
            "google/gemma-3",
        ]

    def test_an_empty_ledger_has_no_rows(self, monkeypatch):
        body = _report(
            key_id="k1",
            monkeypatch=monkeypatch,
            ledger=TokenUsageLedger(redis_client=None),
        )
        assert body["by_model"] == []


class TestByKey:
    """The per‑key breakdown — every key with its own per‑model rows."""

    def test_keys_are_absent_by_default(self, monkeypatch):
        body = _report(key_id="k1", monkeypatch=monkeypatch)
        assert "keys" not in body

    def test_false_keeps_them_absent(self, monkeypatch):
        body = _report({"by_key": "false"}, monkeypatch=monkeypatch)
        assert "keys" not in body

    def test_true_adds_the_per_key_rows(self, monkeypatch):
        body = _report({"by_key": "true"}, key_id="k1", monkeypatch=monkeypatch)
        keys = body["keys"]
        assert [row["key_id"] for row in keys] == ["k1", "k2"]
        assert keys[0]["total_tokens"] == 470
        assert keys[0]["input_cost_usd"] == 0.8
        assert keys[0]["output_cost_usd"] == 7.7
        assert {row["model"] for row in keys[0]["by_model"]} == {
            "claude-4-opus",
            "google/gemma-3",
        }
        assert keys[1]["by_model"][0]["model"] == "google/gemma-3"

    def test_one_is_true_too(self, monkeypatch):
        body = _report({"by_key": 1}, monkeypatch=monkeypatch)
        assert body["keys"]

    def test_a_key_id_filters_the_rows(self, monkeypatch):
        body = _report({"by_key": "true", "key_id": "k2"}, monkeypatch=monkeypatch)
        assert [row["key_id"] for row in body["keys"]] == ["k2"]

    def test_an_empty_ledger_has_no_rows(self, monkeypatch):
        body = _report(
            {"by_key": "true"},
            monkeypatch=monkeypatch,
            ledger=TokenUsageLedger(redis_client=None),
        )
        assert body["keys"] == []


class TestByProvider:
    """The providers' rows under the model roll-up."""

    def test_the_rows_are_absent_by_default(self, monkeypatch):
        body = _report(monkeypatch=monkeypatch)
        assert "by_provider" not in body["by_model"][0]

    def test_false_keeps_them_absent(self, monkeypatch):
        body = _report({"by_provider": "false"}, monkeypatch=monkeypatch)
        assert "by_provider" not in body["by_model"][0]

    def test_true_attaches_the_provider_rows(self, monkeypatch):
        body = _report({"by_provider": "true"}, monkeypatch=monkeypatch)
        rows = {row["model"]: row for row in body["by_model"]}
        opus = rows["claude-4-opus"]["by_provider"]
        assert [row["provider_id"] for row in opus] == ["opus-7000"]
        assert opus[0]["total_tokens"] == 350
        gemma = rows["google/gemma-3"]["by_provider"]
        assert [row["provider_id"] for row in gemma] == [
            "gemma-7000",
            "gemma-69:7000",
        ]

    def test_by_key_and_by_provider_together(self, monkeypatch):
        body = _report(
            {"by_key": "true", "by_provider": "true"}, monkeypatch=monkeypatch
        )
        assert body["keys"]
        assert "by_provider" in body["by_model"][0]


class TestBudget:
    """The budget block, carried by the caller's own view only."""

    def test_present_for_the_caller(self, monkeypatch):
        body = _report(
            key_id="k1",
            budget=1_000_000,
            tokens_used=123_456,
            monkeypatch=monkeypatch,
        )
        assert body["budget"] == {
            "monthly_tokens": 1_000_000,
            "used": 123_456,
            "remaining": 876_544,
            "exceeded": False,
        }

    def test_exceeded_at_the_limit(self, monkeypatch):
        body = _report(
            key_id="k1", budget=1_000, tokens_used=1_000, monkeypatch=monkeypatch
        )
        assert body["budget"]["exceeded"] is True
        assert body["budget"]["remaining"] == 0

    def test_exceeded_over_the_limit(self, monkeypatch):
        body = _report(
            key_id="k1", budget=1_000, tokens_used=5_000, monkeypatch=monkeypatch
        )
        assert body["budget"]["remaining"] == 0
        assert body["budget"]["exceeded"] is True

    def test_absent_without_a_budget(self, monkeypatch):
        body = _report(key_id="k1", budget=None, monkeypatch=monkeypatch)
        assert "budget" not in body

    def test_absent_for_a_zero_budget(self, monkeypatch):
        body = _report(key_id="k1", budget=0, monkeypatch=monkeypatch)
        assert "budget" not in body

    def test_absent_without_a_request_context(self, monkeypatch):
        """No request means no ``g``: the policy is not known, so no budget."""
        body = _report(monkeypatch=monkeypatch)
        assert "budget" not in body

    def test_cost_budget_joins_the_token_block(self, monkeypatch):
        """Both limits declared: the same block, the second dimension added."""
        body = _report(
            key_id="k1",
            budget=1_000_000,
            tokens_used=123_456,
            cost_budget=25.0,
            cost_used=4.25,
            monkeypatch=monkeypatch,
        )
        assert body["budget"] == {
            "monthly_tokens": 1_000_000,
            "used": 123_456,
            "remaining": 876_544,
            "exceeded": False,
            "monthly_cost_usd": 25.0,
            "cost_used": 4.25,
            "cost_remaining": 20.75,
            "cost_exceeded": False,
        }

    def test_a_cost_budget_alone_is_enough_for_a_block(self, monkeypatch):
        body = _report(
            key_id="k1", cost_budget=25.0, cost_used=30.0, monkeypatch=monkeypatch
        )
        assert body["budget"] == {
            "monthly_cost_usd": 25.0,
            "cost_used": 30.0,
            "cost_remaining": 0,
            "cost_exceeded": True,
        }

    def test_a_zero_cost_budget_is_still_a_budget(self, monkeypatch):
        """``0`` USD is a limit, not an absence — unlike an unset block."""
        body = _report(key_id="k1", cost_budget=0.0, monkeypatch=monkeypatch)
        assert body["budget"]["cost_exceeded"] is True

    def test_cost_keys_absent_for_another_keys_report(self, monkeypatch):
        body = _report(
            params={"key_id": "k2"},
            key_id="k1",
            cost_budget=25.0,
            cost_used=1.0,
            monkeypatch=monkeypatch,
        )
        assert "budget" not in body

    def test_suppressed_when_another_key_is_reported(self, monkeypatch):
        body = _report(
            {"key_id": "k2"},
            key_id="k1",
            budget=1_000_000,
            tokens_used=10,
            monkeypatch=monkeypatch,
        )
        assert "budget" not in body

    def test_kept_when_the_same_key_is_requested(self, monkeypatch):
        body = _report(
            {"key_id": "k1"},
            key_id="k1",
            budget=1_000_000,
            tokens_used=10,
            monkeypatch=monkeypatch,
        )
        assert body["budget"]["used"] == 10


class TestRegistration:
    """Route, method and policy wiring of the built‑in endpoint."""

    def test_route_and_method(self):
        endpoint = Usage()
        assert endpoint.name == "usage"
        assert endpoint.method == "GET"
        assert endpoint._ep_types_str == ["builtin"]

    def test_the_api_prefix_is_added(self):
        """Unlike ``/api/ping``, this one is reachable under ``/api/usage``."""
        assert Usage()._dont_add_api_prefix is False

    def test_guardrail_and_masking_exemption(self):
        endpoint = Usage()
        assert endpoint.EP_DONT_NEED_GUARDRAIL_AND_MASKING is True
        assert endpoint.REQUIRED_ARGS == []
        assert endpoint.OPTIONAL_ARGS == [
            "key_id",
            "period",
            "by_model",
            "by_key",
            "by_provider",
        ]
        assert endpoint.SYSTEM_PROMPT_NAME is None

    def test_custom_ep_name(self):
        assert Usage(ep_name="tokens").name == "tokens"


class TestClearEndpoint:
    """``DELETE /api/usage`` — the server‑side half of ``usage clear``."""

    def test_method_and_route(self):
        endpoint = UsageClear()
        assert endpoint.name == "usage"
        assert endpoint.method == "DELETE"
        assert "DELETE" in endpoint.METHODS

    def test_guardrail_and_masking_exemption(self):
        endpoint = UsageClear()
        assert endpoint.EP_DONT_NEED_GUARDRAIL_AND_MASKING is True
        assert endpoint.REQUIRED_ARGS == []
        assert endpoint.OPTIONAL_ARGS == ["period", "all_periods"]
        assert endpoint.SYSTEM_PROMPT_NAME is None

    def test_direct_return_is_set(self, monkeypatch):
        endpoint = UsageClear()
        endpoint.prepare_payload(None)
        assert endpoint.direct_return is True

    def test_the_summary_comes_back(self, monkeypatch):
        body = _clear_report({"period": PERIOD}, monkeypatch=monkeypatch)
        assert body["period"] == PERIOD
        assert body["all_periods"] is False
        assert body["keys"] == 2
        assert body["models"] == 2
        assert body["key_models"] == 3
        assert body["tokens"] == 480
        assert body["cost_usd"] == 8.5

    def test_all_periods_clears_every_month(self, monkeypatch):
        ledger = _ledger()
        ledger.record("k1", "claude-4-opus", 1, 1, period="2026-11")
        body = _clear_report(
            {"all_periods": "true"}, monkeypatch=monkeypatch, ledger=ledger
        )
        assert body["period"] == "*"
        assert body["all_periods"] is True
        assert body["tokens"] == 482  # 480 for 2026-12 + 2 for 2026-11

    def test_the_current_period_is_the_default(self, monkeypatch):
        body = _clear_report({}, monkeypatch=monkeypatch)
        assert body["period"] == usage_module.current_period()

    def test_an_empty_ledger_clears_nothing(self, monkeypatch):
        body = _clear_report(
            {"period": PERIOD},
            monkeypatch=monkeypatch,
            ledger=TokenUsageLedger(redis_client=None),
        )
        assert body["buckets"] == 0
        assert body["tokens"] == 0


class TestRoutePairing:
    """The ``GET`` and the ``DELETE`` live on the same route, side by side."""

    def test_get_and_delete_are_registered_together(self, monkeypatch):
        ledger = _ledger()
        monkeypatch.setattr(usage_module, "get_usage_ledger", lambda: ledger)
        app = Flask("usage-pairing-test")
        registrar = FlaskEndpointRegistrar(app=app)
        registrar.register_endpoint(Usage())
        registrar.register_endpoint(UsageClear())

        client = app.test_client()
        got = client.get(f"{DEFAULT_API_PREFIX}/usage")
        assert got.status_code == 200
        assert got.get_json()["body"]["total_tokens"] == 480

        cleared = client.delete(
            f"{DEFAULT_API_PREFIX}/usage", query_string={"period": PERIOD}
        )
        assert cleared.status_code == 200
        body = cleared.get_json()["body"]
        assert body["period"] == PERIOD
        assert (
            body["buckets"] == 10
        )  # 2 keys + 2 models + 3 breakdowns + 3 providers

        after = client.get(f"{DEFAULT_API_PREFIX}/usage?period={PERIOD}")
        assert after.get_json()["body"]["total_tokens"] == 0
