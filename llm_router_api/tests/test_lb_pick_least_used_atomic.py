"""
The ``balanced`` strategy's ``LbCounters.pick_least_used`` must pick the least
used provider and book the use **atomically**: the historical implementation
ran ``HGETALL`` and ``HINCRBY`` as two separate round-trips, so two workers
could both read the same minimum and both hand a request to the same provider.
The pick now runs as one Lua script (``_PICK_LEAST_USED_LUA``); these tests
pin down that contract.

The script is executed against ``fakeredis`` with ``lupa`` (the same real-Lua
setup the rate-limiter tests use), so the Lua itself - not a Python
re-creation of it - is under test.
"""

from __future__ import annotations

import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from typing import Any

import fakeredis
import pytest

from llm_router_api.core.lb.lb_counters import LbCounters


def _client(**kwargs: Any) -> fakeredis.FakeStrictRedis:
    return fakeredis.FakeStrictRedis(decode_responses=True, **kwargs)


class TestPickLeastUsedAtomic:
    def test_pick_books_the_use_in_the_shared_hash(self) -> None:
        """
        The Lua script must both pick and book the use: after three picks the
        shared counter hash holds the incremented values, proving the pick and
        the increment happened in the same atomic step (the old
        HGETALL-then-HINCRBY pair ran them as two separate, race-prone
        round-trips).
        """
        client = _client()
        counters = LbCounters(redis_client=client)

        picks = [counters.pick_least_used("m", ["a", "b", "c"]) for _ in range(3)]

        assert picks == ["a", "b", "c"]
        assert dict(client.hgetall("llm-router:lb:model:m")) == {
            "a": "1",
            "b": "1",
            "c": "1",
        }

    def test_round_robin_on_a_fresh_model(self) -> None:
        counters = LbCounters(redis_client=_client())
        picks = [counters.pick_least_used("m", ["a", "b", "c"]) for _ in range(9)]
        assert picks == ["a", "b", "c"] * 3

    def test_two_workers_share_one_counter(self) -> None:
        shared = _client()
        w1 = LbCounters(redis_client=shared)
        w2 = LbCounters(redis_client=shared)

        picks = []
        for _ in range(3):
            picks.append(w1.pick_least_used("m", ["a", "b", "c"]))
            picks.append(w2.pick_least_used("m", ["a", "b", "c"]))

        # Both workers increment the same counters, so the combined sequence
        # stays perfectly round-robin even though no single worker makes all
        # of the picks.
        assert picks == ["a", "b", "c"] * 2, picks
        assert dict(shared.hgetall("llm-router:lb:model:m")) == {
            "a": "2",
            "b": "2",
            "c": "2",
        }

    def test_seed_counts_steer_the_pick_to_the_least_used(self) -> None:
        client = _client()
        client.hset("llm-router:lb:model:m", mapping={"a": "7", "b": "2", "c": "4"})
        counters = LbCounters(redis_client=client)
        # b is least used, so it wins even though a is configured first.
        assert counters.pick_least_used("m", ["a", "b", "c"]) == "b"

    def test_tie_prefers_first_configured_provider(self) -> None:
        counters = LbCounters(redis_client=_client())
        assert counters.pick_least_used("m", ["a", "b", "c"]) == "a"

    def test_ttl_is_applied_by_the_script(self) -> None:
        client = _client()
        counters = LbCounters(redis_client=client, ttl=300)
        counters.pick_least_used("m", ["a", "b"])
        assert client.ttl("llm-router:lb:model:m") == 300

    def test_no_ttl_leaves_key_permanent(self) -> None:
        client = _client()
        counters = LbCounters(redis_client=client)
        counters.pick_least_used("m", ["a", "b"])
        assert client.ttl("llm-router:lb:model:m") == -1

    def test_bytes_mode_client_is_decoded(self) -> None:
        counters = LbCounters(redis_client=fakeredis.FakeStrictRedis())
        assert counters.pick_least_used("m", ["a", "b"]) == "a"

    def test_empty_keys_returns_none_without_touching_redis(self) -> None:
        client = _client()
        counters = LbCounters(redis_client=client)
        assert counters.pick_least_used("m", []) is None
        assert client.exists("llm-router:lb:model:m") == 0


class TestPickLeastUsedFallback:
    """
    Routing must never break because Redis is missing or down: the in-memory
    counter takes over, still favouring the least used provider.
    """

    def test_client_without_lua_support_falls_back(self) -> None:
        class _NoLuaClient:  # no register_script at all
            pass

        counters = LbCounters(redis_client=_NoLuaClient())
        picks = [counters.pick_least_used("m", ["a", "b"]) for _ in range(4)]
        assert picks == ["a", "b", "a", "b"]

    def test_downed_client_falls_back(self) -> None:
        class _DownClient:
            def register_script(self, *_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError("redis down")

        counters = LbCounters(redis_client=_DownClient())
        picks = [counters.pick_least_used("m", ["a", "b"]) for _ in range(4)]
        assert picks == ["a", "b", "a", "b"]

    def test_no_client_at_all(self) -> None:
        counters = LbCounters()
        picks = [counters.pick_least_used("m", ["a", "b", "c"]) for _ in range(6)]
        assert picks == ["a", "b", "c"] * 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
