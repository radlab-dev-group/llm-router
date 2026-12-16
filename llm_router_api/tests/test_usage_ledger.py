"""
Tests for :mod:`llm_router_api.core.usage` — the per-key ledger and the
reporter that feeds it (and Prometheus).

Two backends are covered: the in-memory one (no Redis configured) and the
Redis one, driven by a fake that mimics ``pipeline`` / ``hincrby`` /
``hgetall`` / ``scan_iter`` / ``delete``.  A Redis that raises mid-flight has
to degrade to memory instead of breaking the request that happened to hit it.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from typing import Any, Dict, List  # noqa: E402
from unittest import mock  # noqa: E402

from llm_router_api.core.pricing import ProviderPricing  # noqa: E402
from llm_router_api.core.usage import (  # noqa: E402
    ANONYMOUS_KEY_ID,
    FIELD_CACHED,
    FIELD_CACHED_COST,
    FIELD_COST,
    FIELD_INPUT,
    FIELD_INPUT_COST,
    FIELD_MODEL_NAME,
    FIELD_OUTPUT,
    FIELD_OUTPUT_COST,
    FIELD_PROVIDER_ID,
    FIELD_REQUESTS,
    FIELD_RESERVED,
    MICRO_UNITS,
    RESERVE_KEY_PREFIX,
    RESERVE_TTL_SECONDS,
    BudgetReservation,
    TokenUsageLedger,
    UsageReporter,
    bucket_key,
    current_key_id,
    current_reservation,
    current_period,
    key_model_bucket_key,
    model_bucket_key,
    provider_bucket_key,
    reserve_bucket_key,
)


# ---------------------------------------------------------------------------
# FakeRedis — the handful of commands the ledger uses.
# ---------------------------------------------------------------------------
class _FakePipe:
    """Collects commands and replays them against the fake server."""

    def __init__(self, server: "FakeRedis") -> None:
        self._server = server
        self._queue: List[tuple] = []

    def hincrby(self, bucket: str, field: str, amount: int) -> "_FakePipe":
        self._queue.append(("hincrby", bucket, field, amount))
        return self

    def hset(self, bucket: str, field: str, value: Any) -> "_FakePipe":
        self._queue.append(("hset", bucket, field, value))
        return self

    def expire(self, bucket: str, seconds: int) -> "_FakePipe":
        self._queue.append(("expire", bucket, seconds))
        return self

    def delete(self, bucket: str) -> "_FakePipe":
        self._queue.append(("delete", bucket))
        return self

    def execute(self) -> List[Any]:
        results = []
        for command in self._queue:
            results.append(self._server._run(command))
        self._queue.clear()
        return results


class FakeRedis:
    """Minimal fake for hashes, SCAN and pipelines."""

    def __init__(self, broken: bool = False) -> None:
        self.hashes: Dict[str, Dict[str, Any]] = {}
        self.ttl: Dict[str, int] = {}
        self.pipelines = 0
        self.broken = broken

    def _guard(self) -> None:
        if self.broken:
            raise ConnectionError("redis is down")

    def _run(self, command: tuple) -> Any:
        kind = command[0]
        if kind == "hincrby":
            _, bucket, field, amount = command
            entry = self.hashes.setdefault(bucket, {})
            entry[field] = entry.get(field, 0) + amount
            return entry[field]
        if kind == "hset":
            _, bucket, field, value = command
            self.hashes.setdefault(bucket, {})[field] = value
            return 1
        if kind == "expire":
            _, bucket, seconds = command
            self.ttl[bucket] = seconds
            return 1
        if kind == "delete":
            _, bucket = command
            self.hashes.pop(bucket, None)
            self.ttl.pop(bucket, None)
            return 1
        raise AssertionError(f"unexpected command {kind}")  # pragma: no cover

    def pipeline(self) -> _FakePipe:
        self._guard()
        self.pipelines += 1
        return _FakePipe(self)

    def hgetall(self, bucket: str) -> Dict[str, int]:
        self._guard()
        return dict(self.hashes.get(bucket, {}))

    def scan_iter(self, match: str = "*", count: int = 0) -> Any:
        import fnmatch

        self._guard()
        for key in sorted(self.hashes):
            if fnmatch.fnmatch(key, match):
                yield key

    def register_script(self, script_text: str) -> "_FakeScript":
        self._guard()
        return _FakeScript(script_text, self)


class _FakeScript:
    """
    Runs one of the ledger's Lua scripts in Python — a fake cannot execute Lua.

    The two scripts are told apart by their arity, which is the same thing the
    real ones are told apart by: the reserve looks at two buckets (the settled
    counters and the holds), the release at one.
    """

    def __init__(self, script_text: str, server: "FakeRedis") -> None:
        self._text = script_text
        self._server = server
        self.calls = 0

    def __call__(self, keys: List[str], args: List[Any]) -> Any:
        self._server._guard()
        self.calls += 1
        if len(keys) == 2:
            return self._reserve(keys, args)
        return self._release(keys, args)

    def _reserve(self, keys: List[str], args: List[Any]) -> List[int]:
        amount, budget, ttl = int(args[0]), int(args[1]), int(args[2])
        used = sum(
            int(self._server.hashes.get(keys[0], {}).get(field, 0))
            for field in (FIELD_INPUT, FIELD_OUTPUT)
        )
        held = int(self._server.hashes.get(keys[1], {}).get(FIELD_RESERVED, 0))
        if used + held + amount > budget:
            return [0, used + held]
        entry = self._server.hashes.setdefault(keys[1], {})
        entry[FIELD_RESERVED] = held + amount
        self._server.ttl[keys[1]] = ttl
        return [1, used + held + amount]

    def _release(self, keys: List[str], args: List[Any]) -> int:
        amount = int(args[0])
        entry = self._server.hashes.setdefault(keys[0], {})
        left = int(entry.get(FIELD_RESERVED, 0)) - amount
        if left <= 0:
            entry.pop(FIELD_RESERVED, None)
            if not entry:
                self._server.hashes.pop(keys[0], None)
            return 0
        entry[FIELD_RESERVED] = left
        return left


class _Provider:
    """Stands in for :class:`ApiModel` at the point the reporter reads it."""

    def __init__(
        self,
        name: str = "google/gemma-3-12b-it",
        api_type: str = "vllm",
        provider_id: str = "gemma-7000",
        pricing: Any = None,
    ) -> None:
        self.name = name
        self.api_type = api_type
        self.id = provider_id
        self.pricing = pricing


class _Metrics:
    """Records what the reporter sends to Prometheus."""

    def __init__(self) -> None:
        self.tokens: List[Dict[str, Any]] = []
        self.cost: List[Dict[str, Any]] = []

    def record_tokens(self, **kwargs: Any) -> None:
        self.tokens.append(kwargs)

    def record_cost(self, **kwargs: Any) -> None:
        self.cost.append(kwargs)


class TestPeriodAndKeys:
    """Period labelling and the shape of the Redis keys."""

    def test_current_period_is_yyyy_mm(self):
        assert len(current_period()) == 7
        assert current_period()[4] == "-"

    def test_period_is_utc(self):
        # 2026-12-31T23:30Z is still December in UTC …
        import datetime

        moment = datetime.datetime(
            2026, 12, 31, 23, 30, tzinfo=datetime.timezone.utc
        ).timestamp()
        assert current_period(moment) == "2026-12"
        # … and January once it rolls over.
        rolled = moment + 3600
        assert current_period(rolled) == "2027-01"

    def test_bucket_key(self):
        assert bucket_key("k1", "2026-12") == "llm-router:usage:k1:2026-12"

    def test_model_bucket_key_slugifies(self):
        assert (
            model_bucket_key("google/gemma-3", "2026-12")
            == "llm-router:usage:model:google_gemma-3:2026-12"
        )

    def test_anonymous_key_id(self):
        assert ANONYMOUS_KEY_ID == "anonymous"
        # No request context → anonymous, not a crash.
        assert current_key_id() == ANONYMOUS_KEY_ID


class TestMemoryLedger:
    """The ledger with no Redis configured."""

    @staticmethod
    def _ledger() -> TokenUsageLedger:
        return TokenUsageLedger(redis_client=None, retention_days=40)

    def test_record_and_snapshot(self):
        ledger = self._ledger()
        ledger.record("k1", "m1", 100, 40, 0.5, period="2026-12")
        snap = ledger.snapshot(key_id="k1", period="2026-12")
        assert snap["requests"] == 1
        assert snap["input_tokens"] == 100
        assert snap["output_tokens"] == 40
        assert snap["total_tokens"] == 140
        assert snap["cost_usd"] == 0.5
        assert snap["backend"] == "memory"

    def test_used_tokens(self):
        ledger = self._ledger()
        ledger.record("k1", "m1", 100, 40, period="2026-12")
        ledger.record("k1", "m1", 10, 5, period="2026-12")
        assert ledger.used_tokens("k1", "2026-12") == 155

    def test_used_totals_returns_tokens_and_cost(self):
        """The pair the budget gate reads — one ledger read, two units."""
        ledger = self._ledger()
        ledger.record("k1", "m1", 100, 40, 0.5, period="2026-12")
        ledger.record("k1", "m1", 10, 5, 0.25, period="2026-12")
        assert ledger.used_totals("k1", "2026-12") == (155, 0.75)

    def test_used_totals_agrees_with_the_two_single_readers(self):
        ledger = self._ledger()
        ledger.record("k1", "m1", 7, 3, 1.5, period="2026-12")
        tokens, cost = ledger.used_totals("k1", "2026-12")
        assert tokens == ledger.used_tokens("k1", "2026-12")
        assert cost == ledger.snapshot(key_id="k1", period="2026-12")["cost_usd"]

    def test_used_totals_of_an_unknown_key(self):
        assert self._ledger().used_totals("nope", "2026-12") == (0, 0.0)

    def test_unknown_key_is_zero(self):
        ledger = self._ledger()
        assert ledger.used_tokens("nope", "2026-12") == 0

    def test_periods_are_isolated(self):
        ledger = self._ledger()
        ledger.record("k1", "m1", 100, 0, period="2026-11")
        ledger.record("k1", "m1", 7, 0, period="2026-12")
        assert ledger.used_tokens("k1", "2026-11") == 100
        assert ledger.used_tokens("k1", "2026-12") == 7

    def test_several_keys_sum_when_no_key_is_given(self):
        ledger = self._ledger()
        ledger.record("k1", "m1", 100, 0, period="2026-12")
        ledger.record("k2", "m1", 50, 0, period="2026-12")
        snap = ledger.snapshot(period="2026-12")
        assert snap["key_id"] == "*"
        assert snap["input_tokens"] == 150

    def test_by_model_rows(self):
        ledger = self._ledger()
        ledger.record("k1", "google/gemma-3", 100, 20, 0.25, period="2026-12")
        ledger.record("k1", "claude-4-opus", 300, 50, 8.25, period="2026-12")
        rows = ledger.snapshot(key_id="k1", period="2026-12")["by_model"]
        assert [row["model"] for row in rows] == [
            "claude-4-opus",
            "google/gemma-3",
        ]
        assert rows[0]["cost_usd"] == 8.25
        assert sum(row["total_tokens"] for row in rows) == 470

    def test_the_rollup_reports_the_name_not_its_slug(self):
        """``mock/echo`` and ``mock_echo`` slug to one key; the name must not."""
        ledger = self._ledger()
        ledger.record("k1", "mock/echo", 10, 5, period="2026-12")
        rows = ledger.snapshot(key_id="k1", period="2026-12")["by_model"]
        assert [row["model"] for row in rows] == ["mock/echo"]

    def test_by_model_can_be_skipped(self):
        ledger = self._ledger()
        ledger.record("k1", "m1", 1, 1, period="2026-12")
        snapshot = ledger.snapshot(key_id="k1", period="2026-12", with_models=False)
        assert "by_model" not in snapshot
        assert snapshot["total_tokens"] == 2

    def test_zero_token_response_is_not_counted(self):
        ledger = self._ledger()
        ledger.record("k1", "m1", 0, 0, period="2026-12")
        assert ledger.snapshot(key_id="k1", period="2026-12")["requests"] == 0

    def test_disabled_ledger_records_nothing(self):
        ledger = TokenUsageLedger(redis_client=None, enabled=False)
        ledger.record("k1", "m1", 100, 100, period="2026-12")
        assert ledger.enabled is False
        assert ledger.used_tokens("k1", "2026-12") == 0


class TestRedisLedger:
    """The same ledger, accumulated in Redis."""

    @staticmethod
    def _pair():
        server = FakeRedis()
        return server, TokenUsageLedger(redis_client=server, retention_days=40)

    def test_record_writes_three_buckets_and_a_ttl(self):
        server, ledger = self._pair()
        ledger.record("k1", "m1", 100, 40, 1.5, period="2026-12")
        assert server.hashes[bucket_key("k1", "2026-12")][FIELD_INPUT] == 100
        assert server.hashes[model_bucket_key("m1", "2026-12")][FIELD_OUTPUT] == 40
        assert (
            server.hashes[key_model_bucket_key("k1", "m1", "2026-12")][FIELD_INPUT]
            == 100
        )
        assert server.ttl[bucket_key("k1", "2026-12")] == 40 * 86400

    def test_backend_is_redis(self):
        _, ledger = self._pair()
        assert ledger.backend == "redis"

    def test_cost_survives_the_round_trip(self):
        server, ledger = self._pair()
        ledger.record("k1", "m1", 10, 10, 0.123456, period="2026-12")
        assert server.hashes[bucket_key("k1", "2026-12")][FIELD_COST] == 123456
        assert ledger.snapshot(key_id="k1", period="2026-12")["cost_usd"] == 0.123456

    def test_micro_units_are_rounded(self):
        server, ledger = self._pair()
        ledger.record("k1", "m1", 1, 1, 1e-7, period="2026-12")
        assert server.hashes[bucket_key("k1", "2026-12")][FIELD_COST] == 0
        ledger.record("k1", "m1", 1, 1, 1.4e-6, period="2026-12")
        assert server.hashes[bucket_key("k1", "2026-12")][FIELD_COST] == 1

    def test_the_rollup_carries_the_name_beside_the_numbers(self):
        server, ledger = self._pair()
        ledger.record("k1", "gpt-oss:120b", 10, 5, period="2026-12")
        rollup = model_bucket_key("gpt-oss:120b", "2026-12")
        assert server.hashes[rollup][FIELD_MODEL_NAME] == "gpt-oss:120b"
        assert server.hashes[rollup][FIELD_INPUT] == 10
        rows = ledger.snapshot(key_id="k1", period="2026-12")["by_model"]
        assert [row["model"] for row in rows] == ["gpt-oss:120b"]

    def test_the_key_bucket_carries_no_name(self):
        """Only the roll-up is keyed by a slug, so only it has to say."""
        server, ledger = self._pair()
        ledger.record("k1", "mock/echo", 10, 5, period="2026-12")
        key_bucket = server.hashes[bucket_key("k1", "2026-12")]
        assert FIELD_MODEL_NAME not in key_bucket

    def test_a_bucket_without_a_name_falls_back_to_its_slug(self):
        """A bucket written before the name was stored still reports."""
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server, retention_days=40)
        server.hashes[model_bucket_key("mock/echo", "2026-12")] = {
            FIELD_REQUESTS: 1,
            FIELD_INPUT: 10,
            FIELD_OUTPUT: 5,
            FIELD_COST: 0,
        }
        rows = ledger.snapshot(period="2026-12")["by_model"]
        assert [row["model"] for row in rows] == ["mock_echo"]
        assert rows[0]["total_tokens"] == 15

    def test_model_without_a_name_skips_the_rollup(self):
        server, ledger = self._pair()
        ledger.record("k1", "", 10, 0, period="2026-12")
        assert [k for k in server.hashes if ":model:" in k] == []

    def test_scan_finds_keys_and_models(self):
        server, ledger = self._pair()
        ledger.record("k1", "m1", 1, 0, period="2026-12")
        ledger.record("k2", "m2", 1, 0, period="2026-12")
        ledger.record("k1", "m1", 1, 0, period="2026-11")
        snap = ledger.snapshot(period="2026-12")
        assert snap["input_tokens"] == 2
        assert {row["model"] for row in snap["by_model"]} == {"m1", "m2"}

    def test_bytes_from_redis_are_decoded(self):
        """A client without ``decode_responses`` hands back bytes."""

        class BytesRedis(FakeRedis):
            def hgetall(self, bucket: str) -> Dict[bytes, bytes]:
                return {
                    field.encode(): str(value).encode()
                    for field, value in super().hgetall(bucket).items()
                }

            def scan_iter(self, match: str = "*", count: int = 0) -> Any:
                for key in super().scan_iter(match, count):
                    yield key.encode()

        server = BytesRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record("k1", "m1", 10, 5, period="2026-12")
        snap = ledger.snapshot(key_id="k1")
        assert snap["input_tokens"] == 10
        assert snap["by_model"], "model rows must be found through bytes keys"


# ---------------------------------------------------------------------------
# The per-(key, model) breakdown behind ``usage show --by-key``.
# ---------------------------------------------------------------------------
class TestKeyModelBreakdown:
    """What one key spent on one model — a third set of buckets."""

    @staticmethod
    def _memory() -> TokenUsageLedger:
        return TokenUsageLedger(redis_client=None)

    def test_record_writes_the_breakdown_bucket(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record("k1", "gpt-oss:120b", 10, 5, 0.5, period="2026-12")
        bucket = key_model_bucket_key("k1", "gpt-oss:120b", "2026-12")
        assert server.hashes[bucket][FIELD_INPUT] == 10
        assert server.hashes[bucket][FIELD_OUTPUT] == 5
        assert server.hashes[bucket][FIELD_MODEL_NAME] == "gpt-oss:120b"
        assert server.ttl[bucket] is not None

    def test_the_anonymous_key_gets_its_breakdown(self):
        ledger = self._memory()
        ledger.record(ANONYMOUS_KEY_ID, "m1", 3, 4, period="2026-12")
        rows = ledger.keys_snapshot(period="2026-12")["keys"]
        assert [row["key_id"] for row in rows] == [ANONYMOUS_KEY_ID]
        assert rows[0]["by_model"][0]["total_tokens"] == 7

    def test_keys_snapshot_groups_rows_per_key(self):
        ledger = self._memory()
        ledger.record("k1", "m1", 100, 20, 1.0, period="2026-12")
        ledger.record("k1", "m2", 300, 50, 8.0, period="2026-12")
        ledger.record("k2", "m1", 7, 3, 0.0, period="2026-12")
        rows = ledger.keys_snapshot(period="2026-12")["keys"]
        assert [row["key_id"] for row in rows] == ["k1", "k2"]
        assert rows[0]["total_tokens"] == 470
        assert {row["model"] for row in rows[0]["by_model"]} == {"m1", "m2"}
        assert rows[1]["by_model"][0]["model"] == "m1"
        assert rows[1]["by_model"][0]["total_tokens"] == 10

    def test_keys_snapshot_sorts_by_tokens_then_key(self):
        ledger = self._memory()
        ledger.record("zz", "m1", 5, 0, period="2026-12")
        ledger.record("aa", "m1", 5, 0, period="2026-12")
        ledger.record("mm", "m1", 50, 0, period="2026-12")
        rows = ledger.keys_snapshot(period="2026-12")["keys"]
        assert [row["key_id"] for row in rows] == ["mm", "aa", "zz"]

    def test_keys_snapshot_of_one_key(self):
        ledger = self._memory()
        ledger.record("k1", "m1", 10, 5, period="2026-12")
        ledger.record("k2", "m2", 1, 1, period="2026-12")
        rows = ledger.keys_snapshot(key_id="k1", period="2026-12")["keys"]
        assert [row["key_id"] for row in rows] == ["k1"]
        assert rows[0]["total_tokens"] == 15

    def test_model_rows_are_sorted_within_a_key(self):
        ledger = self._memory()
        ledger.record("k1", "small", 5, 0, period="2026-12")
        ledger.record("k1", "big", 50, 0, period="2026-12")
        rows = ledger.keys_snapshot(period="2026-12")["keys"]
        assert [row["model"] for row in rows[0]["by_model"]] == ["big", "small"]

    def test_a_key_recorded_before_the_breakdown_still_lists(self):
        """A bucket written before the breakdown has totals, no rows."""
        ledger = self._memory()
        ledger._record_memory(  # noqa: protected-access — planting old data
            bucket_key("k1", "2026-12"),
            {FIELD_REQUESTS: 1, FIELD_INPUT: 10, FIELD_OUTPUT: 5, FIELD_COST: 0},
        )
        rows = ledger.keys_snapshot(period="2026-12")["keys"]
        assert [row["key_id"] for row in rows] == ["k1"]
        assert rows[0]["total_tokens"] == 15
        assert rows[0]["by_model"] == []

    def test_a_breakdown_row_without_a_key_bucket_still_lists(self):
        """The key list is the union of both kinds of buckets."""
        ledger = self._memory()
        ledger._record_memory(  # noqa: protected-access — planting old data
            key_model_bucket_key("k1", "m1", "2026-12"),
            {FIELD_REQUESTS: 1, FIELD_INPUT: 4, FIELD_OUTPUT: 2, FIELD_COST: 0},
        )
        rows = ledger.keys_snapshot(period="2026-12")["keys"]
        assert [row["key_id"] for row in rows] == ["k1"]
        assert rows[0]["total_tokens"] == 0  # the key bucket is gone
        assert rows[0]["by_model"][0]["total_tokens"] == 6

    def test_the_key_list_is_not_polluted_by_the_breakdown(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record("k1", "m1", 1, 0, period="2026-12")
        assert ledger._list_key_ids("2026-12") == ["k1"]  # noqa: protected-access

    def test_the_model_list_is_not_polluted_by_the_breakdown(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record("k1", "m1", 1, 0, period="2026-12")
        assert ledger._list_models("2026-12") == ["m1"]  # noqa: protected-access

    def test_a_key_id_with_a_colon_stays_intact(self):
        """The owner is read back with right-anchored splits."""
        ledger = self._memory()
        ledger.record("tenant:k1", "m1", 10, 5, period="2026-12")
        rows = ledger.keys_snapshot(period="2026-12")["keys"]
        assert [row["key_id"] for row in rows] == ["tenant:k1"]
        assert rows[0]["by_model"][0]["model"] == "m1"


# ---------------------------------------------------------------------------
# The per-(model, provider) roll‑up behind ``usage show --by-provider``.
# ---------------------------------------------------------------------------
class TestProviderBreakdown:
    """What each of a model's providers served — a fourth set of buckets."""

    def test_record_writes_the_provider_bucket(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record(
            "k1", "m1", 10, 5, 0.5, provider_id="host:7000", period="2026-12"
        )
        bucket = provider_bucket_key("m1", "host:7000", "2026-12")
        assert bucket == "llm-router:usage:provider:m1:host_7000:2026-12"
        data = server.hashes[bucket]
        assert data[FIELD_PROVIDER_ID] == "host:7000"
        assert data[FIELD_MODEL_NAME] == "m1"
        assert data[FIELD_INPUT] == 10
        assert data[FIELD_COST] == 500_000
        assert server.ttl[bucket] is not None

    def test_a_record_without_a_provider_writes_no_bucket(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record("k1", "m1", 10, 5, period="2026-12")
        assert [k for k in server.hashes if ":provider:" in k] == []

    def test_snapshot_attaches_the_provider_rows_to_their_model(self):
        ledger = TokenUsageLedger(redis_client=None)
        ledger.record("k1", "m1", 10, 5, provider_id="host:7000", period="2026-12")
        ledger.record(
            "k1", "m1", 20, 1, provider_id="host:69:7000", period="2026-12"
        )
        ledger.record("k1", "m2", 3, 1, period="2026-12")
        snap = ledger.snapshot(with_providers=True, period="2026-12")
        rows = {row["model"]: row for row in snap["by_model"]}
        providers = rows["m1"]["by_provider"]
        assert [p["provider_id"] for p in providers] == [
            "host:69:7000",
            "host:7000",
        ]
        assert providers[0]["total_tokens"] == 21
        assert rows["m2"]["by_provider"] == []

    def test_without_the_flag_the_rows_carry_no_providers(self):
        ledger = TokenUsageLedger(redis_client=None)
        ledger.record("k1", "m1", 10, 5, provider_id="host:7000", period="2026-12")
        rows = ledger.snapshot(period="2026-12")["by_model"]
        assert "by_provider" not in rows[0]

    def test_the_key_list_is_not_polluted_by_the_providers(self):
        ledger = TokenUsageLedger(redis_client=None)
        ledger.record("k1", "m1", 10, 5, provider_id="host:7000", period="2026-12")
        rows = ledger.keys_snapshot(period="2026-12")["keys"]
        assert [row["key_id"] for row in rows] == ["k1"]

    def test_a_key_named_provider_is_still_a_key(self):
        ledger = TokenUsageLedger(redis_client=None)
        ledger.record("provider", "m1", 10, 5, period="2026-12")
        summary = ledger.clear(period="2026-12")
        assert summary["keys"] == 1
        assert summary["providers"] == 0

    def test_clear_counts_and_deletes_the_provider_buckets(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record("k1", "m1", 10, 5, provider_id="host:7000", period="2026-12")
        summary = ledger.clear(period="2026-12")
        assert summary["providers"] == 1
        assert not [k for k in server.hashes if ":provider:" in k]


# ---------------------------------------------------------------------------
# The per-direction cost split behind ``usage show``.
# ---------------------------------------------------------------------------
class TestCostSplit:
    """What the input and the output tokens each cost, beside the total."""

    def test_record_writes_the_split_into_all_three_buckets(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record(
            "k1",
            "m1",
            10,
            5,
            cost_usd=1.5,
            input_cost_usd=0.5,
            output_cost_usd=1.0,
            period="2026-12",
        )
        for bucket in (
            bucket_key("k1", "2026-12"),
            model_bucket_key("m1", "2026-12"),
            key_model_bucket_key("k1", "m1", "2026-12"),
        ):
            data = server.hashes[bucket]
            assert data[FIELD_COST] == 1_500_000
            assert data[FIELD_INPUT_COST] == 500_000
            assert data[FIELD_OUTPUT_COST] == 1_000_000

    def test_the_split_travels_into_every_view(self):
        ledger = TokenUsageLedger(redis_client=None)
        ledger.record(
            "k1",
            "m1",
            10,
            5,
            cost_usd=1.5,
            input_cost_usd=0.5,
            output_cost_usd=1.0,
            period="2026-12",
        )
        snap = ledger.snapshot(key_id="k1", period="2026-12")
        assert snap["input_cost_usd"] == 0.5
        assert snap["output_cost_usd"] == 1.0
        assert snap["by_model"][0]["input_cost_usd"] == 0.5
        assert snap["by_model"][0]["output_cost_usd"] == 1.0
        row = ledger.keys_snapshot(period="2026-12")["keys"][0]
        assert row["input_cost_usd"] == 0.5
        assert row["output_cost_usd"] == 1.0
        assert row["by_model"][0]["output_cost_usd"] == 1.0

    def test_a_record_that_knew_only_the_total_shows_zero_split(self):
        ledger = TokenUsageLedger(redis_client=None)
        ledger.record("k1", "m1", 10, 5, 1.5, period="2026-12")
        snap = ledger.snapshot(key_id="k1", period="2026-12")
        assert snap["cost_usd"] == 1.5
        assert snap["input_cost_usd"] == 0.0
        assert snap["output_cost_usd"] == 0.0
        assert snap["by_model"][0]["cost_usd"] == 1.5
        assert snap["by_model"][0]["input_cost_usd"] == 0.0
        assert snap["by_model"][0]["output_cost_usd"] == 0.0


# ---------------------------------------------------------------------------
# Cached tokens — the part of the input the prefix cache served.
# ---------------------------------------------------------------------------
class TestCachedTokens:
    """The cached count rides in every bucket, beside the input it splits."""

    def test_record_writes_the_cached_count_into_every_bucket(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record(
            "k1",
            "m1",
            100,
            5,
            cached_tokens=30,
            cached_cost_usd=0.003,
            provider_id="host:7000",
            period="2026-12",
        )
        for bucket in (
            bucket_key("k1", "2026-12"),
            model_bucket_key("m1", "2026-12"),
            key_model_bucket_key("k1", "m1", "2026-12"),
            provider_bucket_key("m1", "host:7000", "2026-12"),
        ):
            assert server.hashes[bucket][FIELD_CACHED] == 30
            assert server.hashes[bucket][FIELD_CACHED_COST] == 3000

    def test_the_cached_count_travels_into_every_view(self):
        ledger = TokenUsageLedger(redis_client=None)
        ledger.record(
            "k1",
            "m1",
            100,
            5,
            cached_tokens=30,
            cached_cost_usd=0.003,
            provider_id="host:7000",
            period="2026-12",
        )
        snap = ledger.snapshot(key_id="k1", period="2026-12", with_providers=True)
        assert snap["cached_tokens"] == 30
        assert snap["cached_cost_usd"] == 0.003
        assert snap["by_model"][0]["cached_tokens"] == 30
        assert snap["by_model"][0]["cached_cost_usd"] == 0.003
        assert snap["by_model"][0]["by_provider"][0]["cached_tokens"] == 30
        assert snap["by_model"][0]["by_provider"][0]["cached_cost_usd"] == 0.003
        row = ledger.keys_snapshot(period="2026-12")["keys"][0]
        assert row["cached_tokens"] == 30
        assert row["cached_cost_usd"] == 0.003
        assert row["by_model"][0]["cached_tokens"] == 30
        assert row["by_model"][0]["cached_cost_usd"] == 0.003

    def test_a_bucket_without_the_field_reads_zero(self):
        """A month recorded before the field existed still reports."""
        ledger = TokenUsageLedger(redis_client=None)
        ledger._memory[bucket_key("k1", "2026-12")] = {
            FIELD_REQUESTS: 1,
            FIELD_INPUT: 10,
            FIELD_OUTPUT: 5,
            FIELD_COST: 0,
        }
        snap = ledger.snapshot(key_id="k1", period="2026-12")
        assert snap["cached_tokens"] == 0
        assert snap["cached_cost_usd"] == 0.0
        assert snap["by_model"] == []


# ---------------------------------------------------------------------------
# ``usage clear`` — the destructive half.
# ---------------------------------------------------------------------------
class TestClear:
    """Deleting the ledger, and what the summary says about it."""

    @staticmethod
    def _memory() -> TokenUsageLedger:
        ledger = TokenUsageLedger(redis_client=None)
        ledger.record("k1", "m1", 100, 40, 1.5, period="2026-12")
        ledger.record("k1", "m2", 300, 50, 8.25, period="2026-12")
        ledger.record("k2", "m1", 7, 3, 0.0, period="2026-12")
        ledger.record("k1", "m1", 10, 5, 0.5, period="2026-11")
        return ledger

    def test_clear_removes_one_period(self):
        ledger = self._memory()
        summary = ledger.clear(period="2026-12")
        assert summary["period"] == "2026-12"
        assert summary["all_periods"] is False
        assert ledger.used_tokens("k1", "2026-12") == 0
        # The other month survives.
        assert ledger.used_tokens("k1", "2026-11") == 15
        assert summary["tokens"] == 500  # 140 + 350 + 10
        assert summary["cost_usd"] == 9.75  # 1.5 + 8.25 + 0.0

    def test_clear_of_the_current_period_by_default(self):
        ledger = self._memory()
        ledger.record("k3", "m1", 1, 1, period=current_period())
        summary = ledger.clear()
        assert summary["period"] == current_period()
        assert ledger.used_tokens("k3") == 0

    def test_clear_all_periods_wipes_everything(self):
        ledger = self._memory()
        summary = ledger.clear(all_periods=True)
        assert summary["period"] == "*"
        assert summary["all_periods"] is True
        assert summary["tokens"] == 515
        assert ledger._memory == {}  # noqa: protected-access

    def test_freed_totals_come_from_the_key_buckets_only(self):
        """The roll-up and the breakdown restate the same tokens — once each."""
        ledger = self._memory()
        summary = ledger.clear(period="2026-12")
        # k1: 140 + 350, k2: 10 — not tripled by the model/breakdown buckets.
        assert summary["tokens"] == 500
        assert summary["keys"] == 2
        assert summary["models"] == 2
        assert summary["key_models"] == 3

    def test_reservations_are_counted_and_freed(self):
        ledger = self._memory()
        ledger.reserve_budget("k1", budget=100_000, amount=250, period="2026-12")
        summary = ledger.clear(period="2026-12")
        assert summary["reservations"] == 1
        assert summary["reserved_tokens"] == 250
        holds = [
            key
            for key in ledger._memory  # noqa: protected-access
            if key.startswith(f"{RESERVE_KEY_PREFIX}:") and key.endswith(":2026-12")
        ]
        assert holds == []

    def test_clear_of_an_empty_ledger_reports_zeros(self):
        ledger = TokenUsageLedger(redis_client=None)
        summary = ledger.clear(period="2026-12")
        assert summary["buckets"] == 0
        assert summary["tokens"] == 0
        assert summary["cost_usd"] == 0.0

    def test_a_key_named_model_or_res_is_a_key_bucket(self):
        """Depth tells the kinds apart: a 4-part key is a key, not a roll-up."""
        ledger = self._memory()
        ledger.record("model", "m1", 1, 0, period="2026-12")
        ledger.record("res", "m1", 1, 0, period="2026-12")
        summary = ledger.clear(period="2026-12")
        # k1, k2, "model" and "res" — the two oddly named keys are keys,
        # not roll-ups: a roll-up bucket always carries a slug after it.
        assert summary["keys"] == 4
        assert summary["models"] == 2

    def test_clear_deletes_through_the_redis_backend(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record("k1", "m1", 10, 5, period="2026-12")
        ledger.record("k1", "m1", 10, 5, period="2026-11")
        summary = ledger.clear(period="2026-12")
        assert summary["backend"] == "redis"
        assert summary["buckets"] == 3  # key + model + breakdown of 2026-12
        assert bucket_key("k1", "2026-12") not in server.hashes
        assert bucket_key("k1", "2026-11") in server.hashes

    def test_a_clear_on_a_dead_redis_does_not_raise(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record("k1", "m1", 10, 5, period="2026-12")
        server.broken = True
        summary = ledger.clear(period="2026-12")
        assert summary["backend"] == "memory"
        assert summary["buckets"] == 0


class TestLedgerDegradation:
    """A broken Redis must not break a request."""

    def test_write_failure_falls_back_to_memory(self):
        server = FakeRedis(broken=True)
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record("k1", "m1", 10, 5, period="2026-12")
        assert ledger.backend == "memory"
        assert ledger.used_tokens("k1", "2026-12") == 15

    def test_read_failure_falls_back_to_memory(self):
        server = FakeRedis()
        ledger = TokenUsageLedger(redis_client=server)
        ledger.record("k1", "m1", 10, 5, period="2026-12")
        server.broken = True
        assert ledger.used_tokens("k1") >= 0  # no raise, whatever it finds


class TestUsageReporter:
    """One request → Prometheus + ledger."""

    @staticmethod
    def _reporter(metrics, ledger, pricing=None, key_id="k1"):
        return UsageReporter(
            metrics=metrics,
            provider=_Provider(pricing=pricing),
            key_id=key_id,
            ledger=ledger,
        )

    def test_tokens_and_cost_reach_both(self):
        metrics, ledger = _Metrics(), TokenUsageLedger(redis_client=None)
        pricing = ProviderPricing(input_per_mtok=2.0, output_per_mtok=8.0)
        reporter = self._reporter(metrics, ledger, pricing)
        reporter.record(1000, 500)

        directions = {row["direction"]: row["count"] for row in metrics.tokens}
        assert directions == {"input": 1000, "output": 500}
        # 1000 in @2/M + 500 out @8/M == 0.006
        assert ledger.used_tokens("k1") > 0
        snap = ledger.snapshot(key_id="k1")
        assert round(snap["cost_usd"], 8) == 0.006
        assert round(snap["input_cost_usd"], 8) == 0.002
        assert round(snap["output_cost_usd"], 8) == 0.004
        assert reporter.recorded is True

    def test_the_provider_gets_its_roll_up(self):
        metrics, ledger = _Metrics(), TokenUsageLedger(redis_client=None)
        pricing = ProviderPricing(input_per_mtok=1.0, output_per_mtok=1.0)
        self._reporter(metrics, ledger, pricing).record(100, 50)
        snap = ledger.snapshot(key_id="k1", with_providers=True)
        rows = snap["by_model"][0]["by_provider"]
        assert [row["provider_id"] for row in rows] == ["gemma-7000"]
        assert rows[0]["total_tokens"] == 150

    def test_cost_metric_carries_provider_id(self):
        metrics, ledger = _Metrics(), TokenUsageLedger(redis_client=None)
        pricing = ProviderPricing(input_per_mtok=1.0, output_per_mtok=1.0)
        self._reporter(metrics, ledger, pricing).record(100, 100)
        assert {row["provider_id"] for row in metrics.cost} == {"gemma-7000"}
        assert {row["direction"] for row in metrics.cost} == {"input", "output"}

    def test_unpriced_provider_records_no_cost(self):
        metrics, ledger = _Metrics(), TokenUsageLedger(redis_client=None)
        self._reporter(metrics, ledger, None).record(100, 100)
        assert metrics.cost == []
        assert metrics.tokens, "tokens are recorded regardless of pricing"

    def test_zero_direction_records_no_metric(self):
        metrics, ledger = _Metrics(), TokenUsageLedger(redis_client=None)
        pricing = ProviderPricing(input_per_mtok=1.0)
        self._reporter(metrics, ledger, pricing).record(100, 0)
        assert [row["direction"] for row in metrics.tokens] == ["input"]
        assert [row["direction"] for row in metrics.cost] == ["input"]

    def test_the_cached_part_is_counted_and_priced(self):
        metrics, ledger = _Metrics(), TokenUsageLedger(redis_client=None)
        pricing = ProviderPricing(
            input_per_mtok=1.0, output_per_mtok=1.0, cache_per_mtok=0.1
        )
        self._reporter(metrics, ledger, pricing).record(100, 10, 30)
        directions = {row["direction"]: row["count"] for row in metrics.tokens}
        assert directions == {"input": 100, "cached": 30, "output": 10}
        snap = ledger.snapshot(key_id="k1")
        assert snap["cached_tokens"] == 30
        assert snap["total_tokens"] == 110
        # 70 uncached @1/M + 30 cached @0.1/M
        assert round(snap["input_cost_usd"], 8) == 0.000073
        # 30 cached @0.1/M, on their own
        assert round(snap["cached_cost_usd"], 8) == 0.000003
        assert {row["direction"] for row in metrics.cost} == {
            "input",
            "cached",
            "output",
        }

    def test_cached_without_a_cache_price_uses_the_input_price(self):
        metrics, ledger = _Metrics(), TokenUsageLedger(redis_client=None)
        pricing = ProviderPricing(input_per_mtok=1.0)
        self._reporter(metrics, ledger, pricing).record(100, 0, 30)
        snap = ledger.snapshot(key_id="k1")
        assert snap["cached_tokens"] == 30
        assert round(snap["input_cost_usd"], 8) == 0.0001
        # The fallback: 30 @1/M, the input price
        assert round(snap["cached_cost_usd"], 8) == 0.00003

    def test_cached_is_clamped_to_the_prompt(self):
        metrics, ledger = _Metrics(), TokenUsageLedger(redis_client=None)
        self._reporter(metrics, ledger, ProviderPricing(1.0, 1.0)).record(10, 5, 999)
        snap = ledger.snapshot(key_id="k1")
        assert snap["cached_tokens"] == 10
        cached_row = next(
            row for row in metrics.tokens if row["direction"] == "cached"
        )
        assert cached_row["count"] == 10
        # Clamped to the prompt: 10 @1/M, not 999
        assert round(snap["cached_cost_usd"], 8) == 0.00001

    def test_no_cached_tokens_records_no_direction(self):
        metrics, ledger = _Metrics(), TokenUsageLedger(redis_client=None)
        self._reporter(metrics, ledger, ProviderPricing(1.0, 1.0)).record(10, 10)
        assert {row["direction"] for row in metrics.tokens} == {"input", "output"}

    def test_empty_response_records_nothing(self):
        metrics, ledger = _Metrics(), TokenUsageLedger(redis_client=None)
        reporter = self._reporter(metrics, ledger, ProviderPricing(1.0, 1.0))
        reporter.record(0, 0)
        assert metrics.tokens == []
        assert reporter.recorded is False

    def test_no_metrics_is_fine(self):
        ledger = TokenUsageLedger(redis_client=None)
        reporter = UsageReporter(
            metrics=None, provider=_Provider(), key_id="k1", ledger=ledger
        )
        reporter.record(10, 10)
        assert ledger.used_tokens("k1") == 20

    def test_missing_provider_attributes_to_anonymous(self):
        ledger = TokenUsageLedger(redis_client=None)
        UsageReporter(metrics=None, provider=None, ledger=ledger).record(10, 10)
        assert ledger.used_tokens(ANONYMOUS_KEY_ID) == 20

    def test_broken_metrics_do_not_break_the_ledger(self):
        class Exploding:
            def record_tokens(self, **kwargs):
                raise RuntimeError("prometheus blew up")

            def record_cost(self, **kwargs):
                raise RuntimeError("prometheus blew up")

        ledger = TokenUsageLedger(redis_client=None)
        UsageReporter(
            metrics=Exploding(), provider=_Provider(), key_id="k1", ledger=ledger
        ).record(10, 10)
        assert ledger.used_tokens("k1") == 20

    def test_key_id_falls_back_to_the_request(self):
        ledger = TokenUsageLedger(redis_client=None)
        reporter = UsageReporter(metrics=None, provider=_Provider(), ledger=ledger)
        assert reporter.key_id == current_key_id()


# ---------------------------------------------------------------------------
# Budget reservations.
# ---------------------------------------------------------------------------
class TestReserveBucketKey:
    """The holds live in their own bucket, on purpose."""

    def test_shape(self):
        assert reserve_bucket_key("k1", "2026-12") == (
            f"{RESERVE_KEY_PREFIX}:k1:2026-12"
        )

    def test_anonymous_falls_back(self):
        assert ANONYMOUS_KEY_ID in reserve_bucket_key("")

    def test_it_does_not_look_like_a_key_bucket(self):
        """
        ``_list_key_ids`` scans ``llm-router:usage:*:<period>`` and keeps only
        four‑part keys — five parts is what makes a hold invisible to the
        report of *every* key.
        """
        assert len(reserve_bucket_key("k1", "2026-12").split(":")) == 5
        assert len(bucket_key("k1", "2026-12").split(":")) == 4


class TestBudgetReservationMemory:
    """The hold, on the backend that needs no Redis."""

    def _ledger(self) -> TokenUsageLedger:
        return TokenUsageLedger(redis_client=_MemoryOnly())

    def test_a_hold_is_visible_to_the_next_request(self):
        ledger = self._ledger()
        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        assert hold is not None
        assert hold.allowed is True
        assert hold.amount == 400
        assert ledger.reserved_tokens("k1", "2026-12") == 400
        # The gate's view, not the report's.
        assert ledger.used_totals("k1", "2026-12") == (400, 0.0)
        assert ledger.snapshot(key_id="k1", period="2026-12")["total_tokens"] == 0

    def test_holds_accumulate(self):
        ledger = self._ledger()
        first = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        second = ledger.reserve_budget("k1", 1000, 500, "2026-12")
        assert first.allowed and second.allowed
        assert ledger.reserved_tokens("k1", "2026-12") == 900

    def test_a_hold_that_does_not_fit_is_refused(self):
        ledger = self._ledger()
        ledger.reserve_budget("k1", 1000, 900, "2026-12")
        overflow = ledger.reserve_budget("k1", 1000, 200, "2026-12")
        assert overflow is not None
        assert overflow.allowed is False
        assert not overflow
        # Nothing was added for the refused one.
        assert ledger.reserved_tokens("k1", "2026-12") == 900
        assert ledger.release(overflow) == 900

    def test_settled_usage_counts_against_the_budget(self):
        ledger = self._ledger()
        ledger.record("k1", "m1", 800, 0, period="2026-12")
        hold = ledger.reserve_budget("k1", 1000, 300, "2026-12")
        assert hold is not None
        assert hold.allowed is False

    def test_release_returns_the_hold(self):
        ledger = self._ledger()
        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        ledger.record("k1", "m1", 120, 30, period="2026-12")
        assert hold.settle(150) == 0
        assert ledger.reserved_tokens("k1", "2026-12") == 0
        assert ledger.used_totals("k1", "2026-12") == (150, 0.0)

    def test_releasing_twice_releases_once(self):
        ledger = self._ledger()
        first = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        ledger.reserve_budget("k1", 1000, 300, "2026-12")
        first.settle(0)
        first.settle(0)
        assert ledger.reserved_tokens("k1", "2026-12") == 300

    def test_an_empty_hold_is_released(self):
        """A refused hold must not be released as if it had been taken."""
        ledger = self._ledger()
        ledger.reserve_budget("k1", 1000, 900, "2026-12")
        refused = ledger.reserve_budget("k1", 1000, 900, "2026-12")
        assert refused is not None and refused.allowed is False
        ledger.release(refused)
        assert ledger.reserved_tokens("k1", "2026-12") == 900

    def test_nothing_is_held_for_a_zero_or_absurd_estimate(self):
        ledger = self._ledger()
        assert ledger.reserve_budget("k1", 1000, 0, "2026-12") is None
        # A hold as large as the whole month could never be admitted.
        assert ledger.reserve_budget("k1", 1000, 1000, "2026-12") is None
        assert ledger.reserve_budget("k1", 0, 100, "2026-12") is None
        assert ledger.reserved_tokens("k1", "2026-12") == 0

    def test_periods_are_isolated(self):
        ledger = self._ledger()
        ledger.reserve_budget("k1", 1000, 400, "2026-11")
        assert ledger.reserved_tokens("k1", "2026-12") == 0
        assert ledger.reserved_tokens("k1", "2026-11") == 400

    def test_a_disabled_ledger_holds_nothing(self):
        ledger = TokenUsageLedger(redis_client=_MemoryOnly(), enabled=False)
        assert ledger.reserve_budget("k1", 1000, 400, "2026-12") is None
        assert ledger.reserved_tokens("k1", "2026-12") == 0


class TestBudgetReservationRedis:
    """The same hold, through the Lua scripts and the fake server."""

    def _pair(self, broken: bool = False):
        server = FakeRedis(broken=broken)
        return server, TokenUsageLedger(redis_client=server)

    def test_the_hold_is_written_and_the_bucket_expires(self):
        server, ledger = self._pair()
        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        assert hold is not None and hold.allowed is True
        bucket = reserve_bucket_key("k1", "2026-12")
        assert server.hashes[bucket][FIELD_RESERVED] == 400
        assert server.ttl[bucket] == RESERVE_TTL_SECONDS

    def test_a_refused_hold_writes_nothing(self):
        server, ledger = self._pair()
        ledger.reserve_budget("k1", 1000, 800, "2026-12")
        refused = ledger.reserve_budget("k1", 1000, 500, "2026-12")
        assert refused is not None and refused.allowed is False
        assert (
            server.hashes[reserve_bucket_key("k1", "2026-12")][FIELD_RESERVED] == 800
        )

    def test_release_removes_the_bucket_when_it_empties(self):
        """Redis drops a hash whose last field went away — the fake too."""
        server, ledger = self._pair()
        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        assert hold is not None
        hold.settle(0)
        assert reserve_bucket_key("k1", "2026-12") not in server.hashes

    def test_used_totals_sees_the_hold(self):
        server, ledger = self._pair()
        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        assert hold is not None
        assert ledger.used_totals("k1", "2026-12") == (400, 0.0)

    def test_a_broken_redis_degrades_to_memory(self):
        server, ledger = self._pair(broken=True)
        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        assert hold is not None
        assert hold.allowed is True
        assert ledger.backend == "memory"
        assert ledger.reserved_tokens("k1", "2026-12") == 400

    def test_the_scripts_are_registered_once(self):
        server, ledger = self._pair()
        ledger.reserve_budget("k1", 1000, 100, "2026-12")
        ledger.reserve_budget("k1", 1000, 100, "2026-12")
        assert ledger._reserve_lua.calls == 2  # pylint: disable=protected-access


class _MemoryOnly:
    """
    A Redis client that is not there — the ledger builds one when handed
    ``None``, so this stands in for "no Redis configured" without one.
    """

    def __getattr__(self, name: str) -> Any:
        raise ConnectionError(f"no redis ({name})")


class TestReporterSettlesTheHold:
    """The reporter hands the hold back when the counts are in."""

    def test_reporting_releases_the_hold(self):
        ledger = TokenUsageLedger(redis_client=_MemoryOnly())
        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        UsageReporter(
            provider=_Provider(),
            key_id="k1",
            ledger=ledger,
            reservation=hold,
        ).record(120, 30)
        assert ledger.reserved_tokens("k1", "2026-12") == 0
        assert hold.settled is True

    def test_an_empty_answer_releases_too(self):
        ledger = TokenUsageLedger(redis_client=_MemoryOnly())
        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        UsageReporter(
            provider=_Provider(), key_id="k1", ledger=ledger, reservation=hold
        ).record(0, 0)
        assert ledger.reserved_tokens("k1", "2026-12") == 0

    def test_no_hold_means_no_release(self):
        ledger = TokenUsageLedger(redis_client=_MemoryOnly())
        UsageReporter(provider=_Provider(), key_id="k1", ledger=ledger).record(
            10, 10
        )
        assert ledger.snapshot(key_id="k1")["total_tokens"] == 20

    def test_a_hold_is_read_from_the_request_context(self):
        from flask import Flask

        ledger = TokenUsageLedger(redis_client=_MemoryOnly())
        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")
        app = Flask("reserve-test")
        with app.test_request_context("/v1/chat/completions", method="POST"):
            from flask import g

            g.api_key_reservation = hold
            reporter = UsageReporter(
                provider=_Provider(), key_id="k1", ledger=ledger
            )
            assert reporter.reservation is hold
            reporter.record(5, 5)
        assert ledger.reserved_tokens("k1", "2026-12") == 0

    def test_a_broken_release_does_not_break_reporting(self):
        ledger = TokenUsageLedger(redis_client=_MemoryOnly())
        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")

        class Exploding:
            allowed = True
            settled = False
            amount = 400

            def settle(self, actual_tokens: int = 0) -> int:
                raise ConnectionError("redis is down")

        UsageReporter(
            provider=_Provider(), key_id="k1", ledger=ledger, reservation=Exploding()  # type: ignore[arg-type]
        ).record(10, 10)
        assert ledger.snapshot(key_id="k1")["total_tokens"] == 20

    def test_budget_reservation_is_a_bool(self):
        hold = BudgetReservation(
            ledger=TokenUsageLedger(redis_client=_MemoryOnly()),
            key_id="k1",
            period="2026-12",
            amount=10,
        )
        assert bool(hold) is False


# ---------------------------------------------------------------------------
# Edges — degradation, junk scans and the module-level helpers
# ---------------------------------------------------------------------------
class _JunkScan(FakeRedis):
    """A Redis whose SCAN answers with whatever the test says."""

    junk: tuple = ()

    def scan_iter(self, match: str = "*", count: int = 0):
        for key in self.junk:
            yield key


class _ClearBreaksAtDelete(FakeRedis):
    """The write pipeline works; every later pipeline raises."""

    def __init__(self) -> None:
        super().__init__()
        self.pipeline_calls = 0

    def pipeline(self):
        self.pipeline_calls += 1
        if self.pipeline_calls >= 2:
            self.broken = True
        return super().pipeline()


class _DownScriptFake(FakeRedis):
    """Scripts register fine; every script call raises."""

    def register_script(self, script_text):
        def failing(keys, args):
            raise ConnectionError("script down")

        return failing


class TestLedgerEdgeScans:
    def _pair(self, junk):
        server = _JunkScan()
        server.junk = junk
        return server, TokenUsageLedger(redis_client=server, retention_days=40)

    def test_model_rows_skip_a_bucket_with_no_data(self):
        _server, ledger = self._pair(("llm-router:usage:model:m1:2026-12",))
        assert ledger._model_rows("2026-12") == []

    def test_list_models_skips_keys_outside_the_prefix(self):
        _server, ledger = self._pair(("total-nonsense",))
        assert ledger._list_models("2026-12") == []

    def test_key_model_rows_skip_junk_ownerless_and_empty_buckets(self):
        _server, ledger = self._pair(
            (
                "total-nonsense",  # not under the prefix
                "llm-router:usage:keymodel::m1:2026-12",  # empty owner
                "llm-router:usage:keymodel:k1:m1:2026-12",  # empty data
            )
        )
        assert ledger._key_model_rows("2026-12") == {}

    def test_provider_rows_skip_junk_ownerless_and_empty_buckets(self):
        _server, ledger = self._pair(
            (
                "total-nonsense",  # not under the prefix
                "llm-router:usage:provider::2026-12",  # empty slugs
                "llm-router:usage:provider:k1:m1:2026-12",  # empty data
            )
        )
        assert ledger._provider_rows("2026-12") == {}


class TestLedgerEdgeDegradation:
    def test_clear_marks_the_backend_broken_when_delete_fails(self):
        server = _ClearBreaksAtDelete()
        ledger = TokenUsageLedger(redis_client=server, retention_days=40)
        ledger.record("k1", "m1", 100, 40, 1.5, period="2026-12")

        summary = ledger.clear(period="2026-12")

        assert ledger._redis_broken is True
        assert summary["buckets"] == 3

    def test_reserve_degrades_when_the_script_fails(self):
        server = _DownScriptFake()
        ledger = TokenUsageLedger(redis_client=server, retention_days=40)

        hold = ledger.reserve_budget("k1", 1000, 400, "2026-12")

        assert ledger._redis_broken is True
        assert hold is not None


class TestModuleHelpers:
    def test_current_key_id_without_flask(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "flask", None)
        assert current_key_id() == ANONYMOUS_KEY_ID

    def test_current_reservation_without_flask(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "flask", None)
        assert current_reservation() is None

    def test_build_redis_client_without_redis(self, monkeypatch):
        from llm_router_api.core import usage as usage_mod

        monkeypatch.setitem(sys.modules, "redis", None)
        assert usage_mod._build_redis_client() is None

    def test_build_redis_client_success(self, monkeypatch):
        import redis as redis_module

        from llm_router_api.base import constants as constants_mod
        from llm_router_api.core import usage as usage_mod

        monkeypatch.setattr(constants_mod, "LLM_ROUTER_AUTH_REDIS_HOST", "127.0.0.1")
        monkeypatch.setattr(redis_module, "Redis", mock.Mock(return_value="CLIENT"))
        assert usage_mod._build_redis_client() == "CLIENT"

    def test_classify_bucket_of_a_short_key(self):
        from llm_router_api.core.usage import _classify_usage_bucket

        assert _classify_usage_bucket("llm-router:usage") == "other"
        assert _classify_usage_bucket("something:else") == "other"
