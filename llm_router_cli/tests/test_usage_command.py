"""
Tests for the ``llm-router usage`` CLI command — ``show`` and ``clear``.

The command reads the ledger **straight from Redis**, so the tests inject a
ledger (a fake for the rendering, the real in‑memory one for the arithmetic)
and exercise the connection wiring through ``_redis_kwargs`` / ``_make_ledger``
with a recorded ``redis.Redis``.  Both failure modes matter here: a Redis that
is not configured has to say so rather than print zeros, and one that refuses
the connection has to fail with a message instead of a traceback.
"""

from __future__ import annotations

import json
import os

from typing import Any, Dict, List, Optional

import pytest

from llm_router_api.core.usage import TokenUsageLedger
from llm_router_cli.cli.commands.usage import UsageCommand

PERIOD = "2026-12"

REDIS_HOST_ENV = "LLM_ROUTER_AUTH_REDIS_HOST"
REDIS_PORT_ENV = "LLM_ROUTER_AUTH_REDIS_PORT"


class FakeLedger:
    """A ledger with fixed answers, recording what ``show`` asked for."""

    backend = "redis"

    def __init__(
        self, snapshot: Optional[Dict[str, Any]] = None, broken: bool = False
    ):
        self._snapshot = snapshot
        self._broken = broken
        self.calls: List[Dict[str, Any]] = []
        self.key_calls: List[Dict[str, Any]] = []
        self.clear_calls: List[Dict[str, Any]] = []

    def snapshot(
        self,
        key_id: Optional[str] = None,
        period: Optional[str] = None,
        with_models: bool = True,
        with_providers: bool = False,
    ) -> Dict[str, Any]:
        self.calls.append(
            {
                "key_id": key_id,
                "period": period,
                "with_models": with_models,
                "with_providers": with_providers,
            }
        )
        if self._broken:
            raise ConnectionError("Connection refused")
        if self._snapshot is not None:
            return dict(self._snapshot)
        return self._report_body(key_id, period, with_providers=with_providers)

    def _report_body(
        self,
        key_id: Optional[str],
        period: Optional[str],
        with_providers: bool = False,
    ) -> Dict[str, Any]:
        result = {
            "period": period or "2026-12",
            "key_id": key_id or "*",
            "requests": 3,
            "input_tokens": 400,
            "cached_tokens": 120,
            "output_tokens": 70,
            "total_tokens": 470,
            "input_cost_usd": 0.29,
            "cached_cost_usd": 0.18,
            "output_cost_usd": 8.21,
            "cost_usd": 8.5,
            "backend": "redis",
            "by_model": [
                {
                    "model": "claude-4-opus",
                    "requests": 1,
                    "input_tokens": 320,
                    "cached_tokens": 120,
                    "output_tokens": 30,
                    "total_tokens": 350,
                    "input_cost_usd": 0.24,
                    "cached_cost_usd": 0.18,
                    "output_cost_usd": 8.01,
                    "cost_usd": 8.25,
                },
                {
                    "model": "google_gemma-3",
                    "requests": 2,
                    "input_tokens": 100,
                    "cached_tokens": 0,
                    "output_tokens": 20,
                    "total_tokens": 120,
                    "input_cost_usd": 0.05,
                    "cached_cost_usd": 0.0,
                    "output_cost_usd": 0.20,
                    "cost_usd": 0.25,
                },
            ],
        }
        if with_providers:
            result["by_model"][0]["by_provider"] = [
                {
                    "model": "claude-4-opus",
                    "provider_id": "opus-7000",
                    "requests": 1,
                    "input_tokens": 320,
                    "cached_tokens": 120,
                    "output_tokens": 30,
                    "total_tokens": 350,
                    "input_cost_usd": 0.24,
                    "cached_cost_usd": 0.18,
                    "output_cost_usd": 8.01,
                    "cost_usd": 8.25,
                }
            ]
        return result

    def keys_snapshot(
        self,
        key_id: Optional[str] = None,
        period: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.key_calls.append({"key_id": key_id, "period": period})
        if self._broken:
            raise ConnectionError("Connection refused")
        return {
            "period": period or "2026-12",
            "backend": "redis",
            "keys": [
                {
                    "key_id": "key-abc",
                    "requests": 3,
                    "input_tokens": 400,
                    "cached_tokens": 120,
                    "output_tokens": 70,
                    "total_tokens": 470,
                    "input_cost_usd": 0.29,
                    "cached_cost_usd": 0.18,
                    "output_cost_usd": 8.21,
                    "cost_usd": 8.5,
                    "by_model": [
                        {
                            "model": "claude-4-opus",
                            "requests": 1,
                            "input_tokens": 320,
                            "cached_tokens": 120,
                            "output_tokens": 30,
                            "total_tokens": 350,
                            "input_cost_usd": 0.24,
                            "cached_cost_usd": 0.18,
                            "output_cost_usd": 8.01,
                            "cost_usd": 8.25,
                        },
                        {
                            "model": "google_gemma-3",
                            "requests": 2,
                            "input_tokens": 100,
                            "cached_tokens": 0,
                            "output_tokens": 20,
                            "total_tokens": 120,
                            "input_cost_usd": 0.05,
                            "cached_cost_usd": 0.0,
                            "output_cost_usd": 0.20,
                            "cost_usd": 0.25,
                        },
                    ],
                },
                {
                    "key_id": "key-xyz",
                    "requests": 1,
                    "input_tokens": 7,
                    "cached_tokens": 0,
                    "output_tokens": 3,
                    "total_tokens": 10,
                    "input_cost_usd": 0.0,
                    "cached_cost_usd": 0.0,
                    "output_cost_usd": 0.0,
                    "cost_usd": 0.0,
                    "by_model": [],
                },
            ],
        }

    def clear(
        self,
        period: Optional[str] = None,
        all_periods: bool = False,
    ) -> Dict[str, Any]:
        self.clear_calls.append({"period": period, "all_periods": all_periods})
        if self._broken:
            raise ConnectionError("Connection refused")
        return {
            "period": "*" if all_periods else (period or "2026-12"),
            "all_periods": all_periods,
            "backend": "redis",
            "buckets": 5,
            "keys": 2,
            "models": 2,
            "key_models": 1,
            "providers": 2,
            "reservations": 0,
            "tokens": 470,
            "reserved_tokens": 0,
            "cost_usd": 8.5,
        }


@pytest.fixture
def clear_redis_env(monkeypatch):
    """Keep the developer's ``LLM_ROUTER_AUTH_REDIS_*`` out of the tests."""
    for name in list(os.environ):
        if name.startswith("LLM_ROUTER_AUTH_REDIS_"):
            monkeypatch.delenv(name)


def _inject(monkeypatch: Any, ledger: Any) -> Any:
    """Make ``show`` read *ledger* instead of connecting to Redis."""
    monkeypatch.setattr(
        UsageCommand, "_make_ledger", classmethod(lambda cls, args: ledger)
    )
    return ledger


@pytest.fixture
def ledger(monkeypatch):
    """Inject a :class:`FakeLedger` and return it."""
    return _inject(monkeypatch, FakeLedger())


# ---- help / dispatch -------------------------------------------------------


def test_help_lists_show(capsys):
    assert UsageCommand.run([]) == 0
    out = capsys.readouterr().out
    assert "show" in out


def test_show_help(capsys):
    assert UsageCommand.run(["show", "--help"]) == 0
    out = capsys.readouterr().out
    for flag in (
        "--key-id",
        "--period",
        "--by-model",
        "--json",
        "--url",
        "--api-key",
        "--redis-host",
    ):
        assert flag in out


def test_show_is_registered_at_the_top_level(capsys):
    from llm_router_cli.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["usage", "show", "--key-id", "k1"])
    assert args.usage_command == "show"
    assert args.key_id == "k1"


# ---- table output ----------------------------------------------------------


def test_table_shows_the_totals(capsys, ledger):
    assert UsageCommand.run(["show", "--period", PERIOD]) == 0
    out = capsys.readouterr().out
    assert "total tokens" in out
    assert "470" in out
    assert "input cost" in out
    assert "cached cost" in out
    assert "output cost" in out
    assert "$0.2900" in out
    assert "$8.2100" in out
    assert "$8.5000" in out
    assert PERIOD in out


def test_table_names_the_key_when_asked(capsys, ledger):
    assert UsageCommand.run(["show", "--key-id", "key-abc"]) == 0
    out = capsys.readouterr().out
    assert "Key:    key-abc" in out


def test_table_has_no_key_line_by_default(capsys, ledger):
    UsageCommand.run(["show"])
    out = capsys.readouterr().out
    assert "Key:" not in out


def test_backend_is_reported(capsys, ledger):
    UsageCommand.run(["show"])
    assert "Backend: redis" in capsys.readouterr().out


def test_by_model_table(capsys, ledger):
    assert UsageCommand.run(["show", "--by-model"]) == 0
    out = capsys.readouterr().out
    assert "Per model:" in out
    assert "claude-4-opus" in out
    assert "google_gemma-3" in out
    assert "requests  |  input tokens" in out
    assert "input tokens  cached tokens  output tokens" in out
    assert "total tokens  |  input cost  cached cost" in out
    row = next(ln for ln in out.splitlines() if "claude-4-opus" in ln).split()
    assert row == [
        "claude-4-opus",
        "|",
        "1",
        "|",
        "320",
        "120",
        "30",
        "350",
        "|",
        "$0.2400",
        "$0.1800",
        "$8.0100",
        "|",
        "$8.2500",
        "|",
    ]


def test_by_model_hint_when_rows_are_absent(capsys, monkeypatch):
    empty = FakeLedger(
        snapshot={
            "period": PERIOD,
            "key_id": "*",
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "backend": "redis",
            "by_model": [],
        }
    )
    _inject(monkeypatch, empty)
    UsageCommand.run(["show"])
    out = capsys.readouterr().out
    assert "Per model:" not in out
    assert "--by-model" in out


def test_a_memory_report_says_where_the_numbers_are(capsys, monkeypatch):
    """Nothing was read, and the note has to say so before the zeros are read."""
    _inject(monkeypatch, TokenUsageLedger(redis_client=None))
    UsageCommand.run(["show"])
    out = capsys.readouterr().out
    assert "memory backend" in out
    assert "/api/usage" in out


def test_a_readable_ledger_carries_no_note(capsys, ledger):
    UsageCommand.run(["show"])
    assert "memory backend" not in capsys.readouterr().out


def test_thousands_separators(capsys, monkeypatch):
    big = FakeLedger()
    payload = big.snapshot()
    payload["total_tokens"] = 1_234_567
    _inject(monkeypatch, FakeLedger(snapshot=payload))
    UsageCommand.run(["show"])
    assert "1,234,567" in capsys.readouterr().out


# ---- json output -----------------------------------------------------------


def test_json_is_machine_readable(capsys, ledger):
    assert UsageCommand.run(["show", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_tokens"] == 470
    assert payload["cost_usd"] == 8.5
    assert payload["backend"] == "redis"


def test_json_of_a_single_key(capsys, ledger):
    UsageCommand.run(["show", "--key-id", "k1", "--json"])
    assert json.loads(capsys.readouterr().out)["key_id"] == "k1"


# ---- arguments reach the ledger --------------------------------------------


def test_period_and_key_are_passed_on(capsys, ledger):
    UsageCommand.run(["show", "--key-id", "k1", "--period", "2026-11"])
    assert ledger.calls == [
        {
            "key_id": "k1",
            "period": "2026-11",
            "with_models": False,
            "with_providers": False,
        }
    ]


def test_by_model_turns_the_roll_up_on(capsys, ledger):
    UsageCommand.run(["show", "--by-model"])
    assert ledger.calls[0]["with_models"] is True


# ---- failure modes ---------------------------------------------------------


def test_missing_redis_host_fails(capsys, clear_redis_env):
    assert UsageCommand.run(["show"]) == 1
    assert "No Redis host" in capsys.readouterr().err


def test_missing_redis_host_message_names_the_variable(capsys, clear_redis_env):
    UsageCommand.run(["show"])
    assert REDIS_HOST_ENV in capsys.readouterr().err


def test_a_refused_connection_fails(capsys, monkeypatch):
    monkeypatch.setattr(
        UsageCommand,
        "_make_ledger",
        classmethod(lambda cls, args: FakeLedger(broken=True)),
    )
    assert UsageCommand.run(["show"]) == 1
    assert "Cannot read the usage ledger" in capsys.readouterr().err


class _Refusing:
    """A Redis client that answers nothing at all."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def ping(self) -> Any:
        raise ConnectionError("redis is down")


class _Answering:
    """A Redis client that answers the ping, recording that it was asked."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.pinged = False

    def ping(self) -> bool:
        self.pinged = True
        return True


def test_an_unreadable_redis_is_a_failure_not_zeros(
    capsys, clear_redis_env, monkeypatch
):
    """A ledger nobody could read is not an empty ledger."""
    monkeypatch.setenv(REDIS_HOST_ENV, "redis.internal")
    monkeypatch.setattr("redis.Redis", _Refusing)
    assert UsageCommand.run(["show"]) == 1
    assert "Cannot read the usage ledger at redis.internal:6379/0" in (
        capsys.readouterr().err
    )


def test_the_failure_names_the_redis_that_was_read(
    capsys, clear_redis_env, monkeypatch
):
    monkeypatch.setenv(REDIS_HOST_ENV, "redis.internal")
    monkeypatch.setattr("redis.Redis", _Refusing)
    UsageCommand.run(["show", "--redis-port", "6380", "--redis-db", "4"])
    assert "redis.internal:6380/4" in capsys.readouterr().err


def test_the_ledger_is_probed_before_it_is_read(
    capsys, clear_redis_env, monkeypatch
):
    monkeypatch.setenv(REDIS_HOST_ENV, "redis.internal")
    client = _Answering(host="redis.internal")
    monkeypatch.setattr("redis.Redis", lambda **kwargs: client)
    assert UsageCommand.run(["show", "--json"]) == 0
    assert client.pinged is True
    assert json.loads(capsys.readouterr().out)["requests"] == 0


def test_a_real_ledger_reports_zeros_when_empty(capsys, monkeypatch):
    """No Redis at all is a hard error, but an empty bucket is not."""
    _inject(monkeypatch, TokenUsageLedger(redis_client=None))
    assert UsageCommand.run(["show", "--period", PERIOD, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["requests"] == 0
    assert payload["cost_usd"] == 0.0
    assert payload["backend"] == "memory"


# ---- through a running server ----------------------------------------------


class _FakeResponse:
    """What ``requests`` handed back, or the exception it raised."""

    def __init__(
        self,
        status_code: int = 200,
        payload: Any = None,
        text: str = "",
        bad_json: bool = False,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self._bad_json = bad_json

    def json(self) -> Any:
        if self._bad_json:
            raise ValueError("no JSON here")
        return self._payload


def _serve(
    monkeypatch: Any,
    response: Any = None,
    error: Optional[Exception] = None,
    capture: Optional[Dict[str, Any]] = None,
) -> None:
    """Replace ``requests.get`` with a call that records what it was asked."""

    def fake_get(url: str, **kwargs: Any) -> Any:
        if capture is not None:
            capture.update({"url": url, **kwargs})
        if error is not None:
            raise error
        return response

    monkeypatch.setattr("requests.get", fake_get)


def _report(**overrides: Any) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "period": PERIOD,
        "key_id": "*",
        "requests": 3,
        "input_tokens": 400,
        "output_tokens": 70,
        "total_tokens": 470,
        "input_cost_usd": 0.29,
        "output_cost_usd": 8.21,
        "cost_usd": 8.5,
        "backend": "redis",
    }
    body.update(overrides)
    return {"status": True, "body": body}


def test_the_url_is_read_and_rendered(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    _serve(monkeypatch, response=_FakeResponse(payload=_report()), capture=capture)
    assert UsageCommand.run(["show", "--url", "localhost:8080"]) == 0
    assert capture["url"] == "http://localhost:8080/api/usage"
    assert capture["timeout"] == 10
    out = capsys.readouterr().out
    assert "470" in out
    assert "$8.5000" in out


def test_a_scheme_is_added_and_a_trailing_slash_removed(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    _serve(monkeypatch, response=_FakeResponse(payload=_report()), capture=capture)
    UsageCommand.run(["show", "--url", "https://router.internal:8443/"])
    assert capture["url"] == "https://router.internal:8443/api/usage"


def test_the_query_carries_what_was_asked_for(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    _serve(monkeypatch, response=_FakeResponse(payload=_report()), capture=capture)
    UsageCommand.run(
        ["show", "--url", "x", "--key-id", "k1", "--period", "2026-11", "--by-model"]
    )
    assert capture["params"] == {
        "key_id": "k1",
        "period": "2026-11",
        "by_model": "true",
    }


def test_by_model_is_asked_off_by_default(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    _serve(monkeypatch, response=_FakeResponse(payload=_report()), capture=capture)
    UsageCommand.run(["show", "--url", "x"])
    assert capture["params"] == {"by_model": "false"}


def test_the_api_key_travels_as_a_bearer(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    _serve(monkeypatch, response=_FakeResponse(payload=_report()), capture=capture)
    UsageCommand.run(["show", "--url", "x", "--api-key", "sk-1"])
    assert capture["headers"] == {"Authorization": "Bearer sk-1"}


def test_without_a_key_no_header_is_sent(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    _serve(monkeypatch, response=_FakeResponse(payload=_report()), capture=capture)
    UsageCommand.run(["show", "--url", "x"])
    assert capture["headers"] == {}


def test_a_server_report_carries_no_memory_note(capsys, monkeypatch):
    _serve(monkeypatch, response=_FakeResponse(payload=_report(backend="memory")))
    UsageCommand.run(["show", "--url", "x"])
    assert "memory backend" not in capsys.readouterr().out


def test_the_budget_block_is_rendered(capsys, monkeypatch):
    _serve(
        monkeypatch,
        response=_FakeResponse(
            payload=_report(
                budget={
                    "monthly_tokens": 1000,
                    "used": 470,
                    "remaining": 530,
                    "exceeded": False,
                }
            )
        ),
    )
    UsageCommand.run(["show", "--url", "x"])
    out = capsys.readouterr().out
    assert "Budget of this key:" in out
    assert "530" in out


def test_a_report_without_a_budget_prints_no_block(capsys, ledger):
    UsageCommand.run(["show"])
    assert "Budget of this key:" not in capsys.readouterr().out


def test_a_refused_server_fails_with_its_url(capsys, monkeypatch):
    _serve(monkeypatch, error=ConnectionError("refused"))
    assert UsageCommand.run(["show", "--url", "localhost:9999"]) == 1
    assert "http://localhost:9999/api/usage" in capsys.readouterr().err


def test_an_error_status_fails(capsys, monkeypatch):
    _serve(monkeypatch, response=_FakeResponse(status_code=500, text="boom"))
    assert UsageCommand.run(["show", "--url", "x"]) == 1
    assert "HTTP 500" in capsys.readouterr().err


def test_an_html_error_page_is_not_quoted(capsys, monkeypatch):
    _serve(monkeypatch, response=_FakeResponse(status_code=404, text="<html>404"))
    UsageCommand.run(["show", "--url", "x"])
    err = capsys.readouterr().err
    assert "HTTP 404" in err
    assert "<html>" not in err


def test_a_body_that_is_not_a_report_fails(capsys, monkeypatch):
    _serve(monkeypatch, response=_FakeResponse(payload={"status": False}))
    assert UsageCommand.run(["show", "--url", "x"]) == 1
    assert "without a report" in capsys.readouterr().err


def test_a_server_that_answers_no_json_fails(capsys, monkeypatch):
    _serve(monkeypatch, response=_FakeResponse(bad_json=True))
    assert UsageCommand.run(["show", "--url", "x"]) == 1
    assert "did not answer with JSON" in capsys.readouterr().err


def test_the_url_path_is_machine_readable(capsys, monkeypatch):
    _serve(monkeypatch, response=_FakeResponse(payload=_report()))
    UsageCommand.run(["show", "--url", "x", "--json"])
    assert json.loads(capsys.readouterr().out)["total_tokens"] == 470


# ---- redis connection wiring ----------------------------------------------


def test_host_comes_from_the_environment(capsys, clear_redis_env, monkeypatch):
    monkeypatch.setenv(REDIS_HOST_ENV, "redis.internal")
    kwargs = UsageCommand._redis_kwargs(_args())
    assert kwargs["host"] == "redis.internal"


def test_flags_win_over_the_environment(capsys, clear_redis_env, monkeypatch):
    monkeypatch.setenv(REDIS_HOST_ENV, "redis.internal")
    monkeypatch.setenv(REDIS_PORT_ENV, "6380")
    kwargs = UsageCommand._redis_kwargs(_args(redis_host="other", redis_port=1234))
    assert kwargs["host"] == "other"
    assert kwargs["port"] == 1234


def test_documented_defaults(capsys, clear_redis_env):
    kwargs = UsageCommand._redis_kwargs(_args())
    assert (kwargs["port"], kwargs["db"], kwargs["protocol"]) == (6379, 0, 3)
    assert kwargs["host"] == ""


def test_numeric_environment_is_parsed(capsys, clear_redis_env, monkeypatch):
    monkeypatch.setenv(REDIS_HOST_ENV, "redis.internal")
    monkeypatch.setenv(REDIS_PORT_ENV, "6399")
    monkeypatch.setenv("LLM_ROUTER_AUTH_REDIS_DB", "4")
    monkeypatch.setenv("LLM_ROUTER_AUTH_REDIS_PROTOCOL", "2")
    kwargs = UsageCommand._redis_kwargs(_args())
    assert (kwargs["port"], kwargs["db"], kwargs["protocol"]) == (6399, 4, 2)


def test_an_empty_password_becomes_none(capsys, clear_redis_env, monkeypatch):
    """``redis.Redis(password="")`` is not the same as no password."""
    monkeypatch.setenv(REDIS_HOST_ENV, "redis.internal")
    recorded: Dict[str, Any] = {}

    class Recorder:
        def __init__(self, **kwargs):
            recorded.update(kwargs)

        def ping(self):
            return True

    monkeypatch.setattr("redis.Redis", Recorder)
    ledger = UsageCommand._make_ledger(_args())
    assert recorded["host"] == "redis.internal"
    assert recorded["password"] is None
    assert recorded["socket_connect_timeout"] == 2
    assert isinstance(ledger, TokenUsageLedger)


def _args(**overrides: Any) -> Any:
    """Return a namespace as ``argparse`` would build it."""
    import argparse

    parser = UsageCommand.build_parser()
    args = parser.parse_args(["show"] + _flag_argv(overrides))
    return args


def _flag_argv(overrides: Dict[str, Any]) -> List[str]:
    """Turn ``{"redis_port": 1}`` into ``["--redis-port", "1"]``."""
    argv: List[str] = []
    for name, value in overrides.items():
        argv.append("--" + name.replace("_", "-"))
        argv.append(str(value))
    return argv


# ---- show --by-key ----------------------------------------------------------


def test_help_lists_by_key(capsys):
    assert UsageCommand.run(["show", "--help"]) == 0
    assert "--by-key" in capsys.readouterr().out


def test_by_key_is_absent_by_default(capsys, ledger):
    UsageCommand.run(["show"])
    assert "Keys:" not in capsys.readouterr().out


def test_by_key_lists_every_key_with_its_models(capsys, ledger):
    assert UsageCommand.run(["show", "--by-key", "--period", PERIOD]) == 0
    out = capsys.readouterr().out
    assert "Keys: 2" in out
    assert "key-abc" in out
    assert "key-xyz" in out
    assert "Per model:" in out
    assert "claude-4-opus" in out
    assert "google_gemma-3" in out
    row = next(ln for ln in out.splitlines() if "claude-4-opus" in ln).split()
    assert row == [
        "claude-4-opus",
        "|",
        "1",
        "|",
        "320",
        "120",
        "30",
        "350",
        "|",
        "$0.2400",
        "$0.1800",
        "$8.0100",
        "|",
        "$8.2500",
        "|",
    ]
    assert ledger.key_calls == [{"key_id": None, "period": PERIOD}]


def test_the_per_key_totals_are_fenced_into_groups(capsys, ledger):
    UsageCommand.run(["show", "--by-key", "--period", PERIOD])
    out = capsys.readouterr().out
    row = next(
        ln for ln in out.splitlines() if "$8.5000" in ln and "|" in ln
    ).split()
    assert row == [
        "3",
        "|",
        "400",
        "120",
        "70",
        "470",
        "|",
        "$0.2900",
        "$0.1800",
        "$8.2100",
        "|",
        "$8.5000",
        "|",
    ]


def test_by_key_with_a_key_id_reads_only_that_key(capsys, ledger):
    UsageCommand.run(["show", "--by-key", "--key-id", "key-abc"])
    assert ledger.key_calls == [{"key_id": "key-abc", "period": None}]


def test_by_key_json_includes_the_keys(capsys, ledger):
    UsageCommand.run(["show", "--by-key", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert [row["key_id"] for row in payload["keys"]] == ["key-abc", "key-xyz"]
    assert payload["keys"][0]["by_model"][0]["model"] == "claude-4-opus"


def test_by_key_through_the_server(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    body = _report()
    body["keys"] = [
        {
            "key_id": "key-abc",
            "requests": 3,
            "input_tokens": 400,
            "output_tokens": 70,
            "total_tokens": 470,
            "cost_usd": 8.5,
            "by_model": [],
        }
    ]
    _serve(
        monkeypatch,
        response=_FakeResponse(payload={"status": True, "body": body}),
        capture=capture,
    )
    assert UsageCommand.run(["show", "--url", "x", "--by-key"]) == 0
    assert capture["params"]["by_key"] == "true"
    out = capsys.readouterr().out
    assert "Keys: 1" in out
    assert "key-abc" in out


def test_by_key_json_through_the_server_keeps_the_body(capsys, monkeypatch):
    body = _report()
    body["keys"] = [{"key_id": "k1", "by_model": []}]
    _serve(
        monkeypatch, response=_FakeResponse(payload={"status": True, "body": body})
    )
    UsageCommand.run(["show", "--url", "x", "--by-key", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["keys"] == [{"key_id": "k1", "by_model": []}]


# ---- by-provider ------------------------------------------------------------


def test_help_lists_by_provider(capsys):
    assert UsageCommand.run(["show", "--help"]) == 0
    assert "--by-provider" in capsys.readouterr().out


def test_provider_rows_are_absent_by_default(capsys, ledger):
    UsageCommand.run(["show"])
    out = capsys.readouterr().out
    assert "opus-7000" not in out


def test_by_provider_nests_the_provider_rows(capsys, ledger):
    assert UsageCommand.run(["show", "--by-provider"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    model_line = next(ln for ln in lines if "claude-4-opus" in ln)
    provider_line = next(ln for ln in lines if "opus-7000" in ln)
    assert provider_line.startswith("  opus-7000")
    assert model_line.split() == [
        "claude-4-opus",
        "|",
        "1",
        "|",
        "320",
        "120",
        "30",
        "350",
        "|",
        "$0.2400",
        "$0.1800",
        "$8.0100",
        "|",
        "$8.2500",
        "|",
    ]
    assert provider_line.split() == [
        "opus-7000",
        "|",
        "1",
        "|",
        "320",
        "120",
        "30",
        "350",
        "|",
        "$0.2400",
        "$0.1800",
        "$8.0100",
        "|",
        "$8.2500",
        "|",
    ]


def test_by_provider_turns_the_roll_up_on(capsys, ledger):
    UsageCommand.run(["show", "--by-provider"])
    assert ledger.calls[0]["with_models"] is True
    assert ledger.calls[0]["with_providers"] is True


def test_by_provider_json_carries_the_rows(capsys, ledger):
    UsageCommand.run(["show", "--by-provider", "--json"])
    payload = json.loads(capsys.readouterr().out)
    rows = payload["by_model"][0]["by_provider"]
    assert [row["provider_id"] for row in rows] == ["opus-7000"]


def test_by_provider_through_the_server(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    _serve(monkeypatch, response=_FakeResponse(payload=_report()), capture=capture)
    assert UsageCommand.run(["show", "--url", "x", "--by-provider"]) == 0
    assert capture["params"]["by_model"] == "true"
    assert capture["params"]["by_provider"] == "true"


# ---- clear: registration ----------------------------------------------------


def test_help_lists_clear(capsys):
    assert UsageCommand.run([]) == 0
    assert "clear" in capsys.readouterr().out


def test_clear_help(capsys):
    assert UsageCommand.run(["clear", "--help"]) == 0
    out = capsys.readouterr().out
    for flag in (
        "--period",
        "--all-periods",
        "--yes",
        "--json",
        "--url",
        "--api-key",
        "--redis-host",
    ):
        assert flag in out


def test_clear_is_registered_at_the_top_level(capsys):
    from llm_router_cli.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["usage", "clear", "--period", "2026-11"])
    assert args.usage_command == "clear"
    assert args.period == "2026-11"
    assert args.all_periods is False
    assert args.yes is False


# ---- clear: behaviour -------------------------------------------------------


def test_clear_reports_what_was_deleted(capsys, ledger):
    assert UsageCommand.run(["clear", "--period", PERIOD, "--yes"]) == 0
    out = capsys.readouterr().out
    assert "Cleared the usage ledger" in out
    assert f"period {PERIOD}" in out
    assert "backend redis" in out
    assert "tokens freed" in out
    assert "provider roll-ups" in out
    assert "470" in out
    assert "$8.5000" in out
    assert ledger.clear_calls == [{"period": PERIOD, "all_periods": False}]


def test_clear_json_is_machine_readable(capsys, ledger):
    assert UsageCommand.run(["clear", "--yes", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["buckets"] == 5
    assert payload["tokens"] == 470


def test_clear_all_periods(capsys, ledger):
    assert UsageCommand.run(["clear", "--all-periods", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "every period" in out
    assert ledger.clear_calls == [{"period": None, "all_periods": True}]


def test_period_and_all_periods_are_exclusive(capsys, ledger):
    assert (
        UsageCommand.run(["clear", "--period", "2026-11", "--all-periods", "--yes"])
        == 1
    )
    assert "mutually exclusive" in capsys.readouterr().err
    assert ledger.clear_calls == []


def test_an_empty_ledger_says_there_was_nothing(capsys, monkeypatch):
    empty = FakeLedger()
    empty.clear = lambda period=None, all_periods=False: {
        "period": "*" if all_periods else (period or PERIOD),
        "all_periods": all_periods,
        "backend": "redis",
        "buckets": 0,
        "keys": 0,
        "models": 0,
        "key_models": 0,
        "reservations": 0,
        "tokens": 0,
        "reserved_tokens": 0,
        "cost_usd": 0.0,
    }
    _inject(monkeypatch, empty)
    assert UsageCommand.run(["clear", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "nothing to clear" in out


def test_a_refused_ledger_fails_the_clear(capsys, monkeypatch):
    _inject(monkeypatch, FakeLedger(broken=True))
    assert UsageCommand.run(["clear", "--yes"]) == 1
    assert "Cannot clear the usage ledger" in capsys.readouterr().err


def test_missing_redis_host_fails_the_clear(capsys, clear_redis_env):
    assert UsageCommand.run(["clear", "--yes"]) == 1
    assert "No Redis host" in capsys.readouterr().err


# ---- clear: the confirmation ------------------------------------------------


def _confirm(monkeypatch, answer: str, tty: bool = True) -> None:
    """Make the prompt ask *answer* on a *tty* (or not)."""
    monkeypatch.setattr("sys.stdin.isatty", lambda: tty)
    monkeypatch.setattr("builtins.input", lambda prompt="": answer)


def test_clear_asks_and_a_yes_clears(capsys, ledger, monkeypatch):
    _confirm(monkeypatch, "yes")
    assert UsageCommand.run(["clear", "--period", PERIOD]) == 0
    assert "Cleared the usage ledger" in capsys.readouterr().out
    assert ledger.clear_calls == [{"period": PERIOD, "all_periods": False}]


def test_clear_accepts_a_bare_y(capsys, ledger, monkeypatch):
    _confirm(monkeypatch, "y")
    assert UsageCommand.run(["clear", "--period", PERIOD]) == 0
    assert ledger.clear_calls != []


def test_clear_a_no_aborts(capsys, ledger, monkeypatch):
    _confirm(monkeypatch, "no")
    assert UsageCommand.run(["clear", "--period", PERIOD]) == 0
    out = capsys.readouterr().out
    assert "Aborted" in out
    assert ledger.clear_calls == []


def test_clear_on_a_pipe_without_yes_is_a_failure(capsys, ledger, monkeypatch):
    """A destructive command is not cleared by an empty stdin."""
    _confirm(monkeypatch, "yes", tty=False)
    assert UsageCommand.run(["clear", "--period", PERIOD]) == 1
    assert "--yes" in capsys.readouterr().err
    assert ledger.clear_calls == []


# ---- clear: through a running server ----------------------------------------


def _serve_delete(
    monkeypatch: Any,
    response: Any = None,
    error: Optional[Exception] = None,
    capture: Optional[Dict[str, Any]] = None,
) -> None:
    """Replace ``requests.delete`` with a call that records what it was asked."""

    def fake_delete(url: str, **kwargs: Any) -> Any:
        if capture is not None:
            capture.update({"url": url, **kwargs})
        if error is not None:
            raise error
        return response

    monkeypatch.setattr("requests.delete", fake_delete)


def test_the_url_clear_is_a_delete_request(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    summary = {
        "period": "*",
        "all_periods": False,
        "backend": "memory",
        "buckets": 0,
        "keys": 0,
        "models": 0,
        "key_models": 0,
        "reservations": 0,
        "tokens": 0,
        "reserved_tokens": 0,
        "cost_usd": 0.0,
    }
    _serve_delete(
        monkeypatch,
        response=_FakeResponse(payload={"status": True, "body": summary}),
        capture=capture,
    )
    assert UsageCommand.run(["clear", "--url", "localhost:8080", "--yes"]) == 0
    assert capture["url"] == "http://localhost:8080/api/usage"
    assert capture["timeout"] == 10
    assert capture["params"] == {}
    out = capsys.readouterr().out
    assert "nothing to clear" in out


def test_the_url_clear_carries_the_scope(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    _serve_delete(
        monkeypatch,
        response=_FakeResponse(payload={"status": True, "body": {"buckets": 1}}),
        capture=capture,
    )
    UsageCommand.run(["clear", "--url", "x", "--period", "2026-11", "--yes"])
    assert capture["params"] == {"period": "2026-11"}

    UsageCommand.run(["clear", "--url", "x", "--all-periods", "--yes"])
    assert capture["params"] == {"all_periods": "true"}


def test_the_url_clear_sends_the_bearer(capsys, monkeypatch):
    capture: Dict[str, Any] = {}
    _serve_delete(
        monkeypatch,
        response=_FakeResponse(payload={"status": True, "body": {"buckets": 0}}),
        capture=capture,
    )
    UsageCommand.run(["clear", "--url", "x", "--api-key", "sk-1", "--yes"])
    assert capture["headers"] == {"Authorization": "Bearer sk-1"}


def test_a_refused_server_clear_fails_with_its_url(capsys, monkeypatch):
    _serve_delete(monkeypatch, error=ConnectionError("refused"))
    assert UsageCommand.run(["clear", "--url", "localhost:9999", "--yes"]) == 1
    assert "http://localhost:9999/api/usage" in capsys.readouterr().err


def test_an_error_status_fails_the_clear(capsys, monkeypatch):
    _serve_delete(monkeypatch, response=_FakeResponse(status_code=403, text="nope"))
    assert UsageCommand.run(["clear", "--url", "x", "--yes"]) == 1
    assert "HTTP 403" in capsys.readouterr().err
