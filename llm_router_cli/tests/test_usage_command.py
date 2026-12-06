"""
Tests for the ``llm-router usage show`` CLI command.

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

    def snapshot(
        self,
        key_id: Optional[str] = None,
        period: Optional[str] = None,
        with_models: bool = True,
    ) -> Dict[str, Any]:
        self.calls.append(
            {"key_id": key_id, "period": period, "with_models": with_models}
        )
        if self._broken:
            raise ConnectionError("Connection refused")
        if self._snapshot is not None:
            return dict(self._snapshot)
        return {
            "period": period or "2026-12",
            "key_id": key_id or "*",
            "requests": 3,
            "input_tokens": 400,
            "output_tokens": 70,
            "total_tokens": 470,
            "cost_usd": 8.5,
            "backend": "redis",
            "by_model": [
                {
                    "model": "claude-4-opus",
                    "requests": 1,
                    "total_tokens": 350,
                    "cost_usd": 8.25,
                },
                {
                    "model": "google_gemma-3",
                    "requests": 2,
                    "total_tokens": 120,
                    "cost_usd": 0.25,
                },
            ],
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
        {"key_id": "k1", "period": "2026-11", "with_models": False}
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
