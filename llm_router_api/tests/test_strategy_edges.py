"""
Coverage edges of the Redis-backed load-balancing stack.

* ``RedisBasedStrategy.__init__`` — the real constructor against a fake
  ``redis.Redis`` factory (clear-buffers branch included), and the
  ``REDIS_IS_AVAILABLE`` import fallback.
* ``FirstAvailableStrategy`` — the constructor (timeout + default prefix),
  the empty-provider short-circuit in ``get_provider``, the random-choice
  acquisition branch and ``put_provider`` release.
* ``FirstAvailableOptimStrategy`` — the constructor (keep-alive monitor
  started), the empty-providers short-circuit, the "chosen by a step but
  not active" release path, ``stop_idle_monitor``, ``_last_used_key`` and
  ``_clear_buffer``.
* ``FirstAvailableOptimNWorkersStrategy`` — the constructor (slot settings
  + script registration), the empty-providers guard of ``_busy_counts``,
  the per-count ``Exception`` skip and the release-failure log.

Constructor tests point every Redis client at ``fakeredis`` (the module's
``redis.Redis`` is patched) so no server is needed; the monitor threads
start with a huge interval or a tiny one and are stopped in ``finally``.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time

os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from unittest import mock  # noqa: E402

import fakeredis  # noqa: E402
import pytest  # noqa: E402
import redis as redis_module  # noqa: E402

from llm_router_api.core.lb import (  # noqa: E402
    redis_based_interface as rbi_mod,
)
from llm_router_api.core.lb.redis_based_interface import (  # noqa: E402
    RedisBasedStrategy,
)
from llm_router_api.core.lb.strategies.first_available import (  # noqa: E402
    FirstAvailableStrategy,
)
from llm_router_api.core.lb.strategies.first_available_optim import (  # noqa: E402
    FirstAvailableOptimStrategy,
)
from llm_router_api.core.lb.strategies.first_available_optim_nworkers import (  # noqa: E402
    LEASE_FIELD,
    FirstAvailableOptimNWorkersStrategy,
)
from llm_router_api.core.monitor.keep_alive_monitor import (  # noqa: E402
    KeepAliveMonitor,
)
from llm_router_api.tests.test_first_available_optim_nworkers import (  # noqa: E402
    _make_strategy as _make_nworkers_strategy,
)


def _config_path(tmp_path) -> str:
    path = tmp_path / "models-config.json"
    path.write_text(
        json.dumps({"active_models": {}, "openapi": {}}), encoding="utf-8"
    )
    return str(path)


def _providers() -> list:
    return [
        {"id": "p1", "api_host": "http://h1"},
        {"id": "p2", "api_host": "http://h2"},
    ]


class _ConcreteRedisStrategy(RedisBasedStrategy):
    def get_provider(self, model_name, providers, options=None):
        return providers[0] if providers else None


@pytest.fixture
def fake_redis_factory():
    """Patch ``redis.Redis`` for one test; returns the created clients."""
    clients = []

    def fake_redis_cls(**kwargs):
        client = fakeredis.FakeRedis(decode_responses=True)
        clients.append(client)
        return client

    with mock.patch.object(redis_module, "Redis", fake_redis_cls):
        yield clients


def _isolated(strategy_cls):
    strategy = strategy_cls.__new__(strategy_cls)
    strategy.redis_client = fakeredis.FakeRedis(decode_responses=True)
    strategy.logger = mock.Mock()
    return strategy


class TestRedisBasedStrategyInit:
    def test_constructor_builds_client_monitor_and_scripts(
        self, tmp_path, fake_redis_factory
    ):
        strategy = _ConcreteRedisStrategy(
            _config_path(tmp_path),
            monitor_check_interval=3600,
            clear_buffers=True,
            strategy_prefix="edge_",
            logger=mock.Mock(),
        )
        try:
            clients = fake_redis_factory
            assert strategy.redis_client is clients[0]
            assert strategy.strategy_prefix == "edge_"
            assert strategy._acquire_script is not None
            assert strategy._release_script is not None
        finally:
            strategy.redis_health_check.stop()

    def test_constructor_uses_the_patched_factory(
        self, tmp_path, fake_redis_factory
    ):
        strategy = _ConcreteRedisStrategy(
            _config_path(tmp_path),
            monitor_check_interval=3600,
            clear_buffers=False,
            logger=mock.Mock(),
        )
        try:
            clients = fake_redis_factory
            assert clients == [strategy.redis_client]
            assert strategy.strategy_prefix == ""
        finally:
            strategy.redis_health_check.stop()


class TestRedisBasedInterfaceImportFallback:
    def test_missing_redis_sets_flag_false(self):
        saved = sys.modules["redis"]
        try:
            sys.modules["redis"] = None
            importlib.reload(rbi_mod)
            assert rbi_mod.REDIS_IS_AVAILABLE is False
        finally:
            sys.modules["redis"] = saved
            importlib.reload(rbi_mod)


class TestFirstAvailableInit:
    def test_constructor_sets_timeout_and_default_prefix(
        self, tmp_path, fake_redis_factory
    ):
        strategy = FirstAvailableStrategy(
            _config_path(tmp_path),
            monitor_check_interval=3600,
            clear_buffers=False,
            timeout=7,
            logger=mock.Mock(),
        )
        try:
            assert strategy.timeout == 7
            assert strategy.strategy_prefix == "fa_"
        finally:
            strategy.redis_health_check.stop()


class TestFirstAvailableEdges:
    def test_get_provider_with_no_providers_returns_none(self):
        strategy = _isolated(FirstAvailableStrategy)
        assert strategy.get_provider("m1", []) is None

    def test_random_choice_branch_acquires(self):
        strategy = _isolated(FirstAvailableStrategy)
        strategy.timeout = 5
        strategy.redis_health_check = mock.Mock(
            get_providers=lambda model_name, only_active=False: _providers()
        )
        strategy._acquire_script = mock.Mock(return_value=1)

        provider = strategy._acquire_provider_step(
            model_name="m1",
            providers=_providers(),
            is_random=True,
            redis_key="model:m1",
            start_time=time.time(),
        )
        assert provider is not None
        assert provider["__chosen_field"].endswith(":is_chosen")

    def test_put_provider_releases_and_cleans(self):
        strategy = _isolated(FirstAvailableStrategy)
        strategy.redis_client.hset("model:m1", "p1:is_chosen", "true")
        provider = {"id": "p1", "api_host": "http://h1", "__chosen_field": "x"}
        strategy.put_provider("m1", provider)
        assert strategy.redis_client.hget("model:m1", "p1:is_chosen") is None
        assert "__chosen_field" not in provider


class TestFirstAvailableOptimInit:
    def test_constructor_starts_the_keep_alive_monitor(
        self, tmp_path, fake_redis_factory
    ):
        strategy = FirstAvailableOptimStrategy(
            _config_path(tmp_path),
            monitor_check_interval=3600,
            ka_monitor_check_interval=0.02,
            clear_buffers=False,
            timeout=3,
            logger=mock.Mock(),
        )
        try:
            assert strategy.timeout == 3
            assert strategy.strategy_prefix == "fa_optim_"
            assert isinstance(strategy.keep_alive_monitor, KeepAliveMonitor)
            assert strategy.keep_alive_monitor._thread.is_alive()
        finally:
            strategy.stop_idle_monitor()
            strategy.redis_health_check.stop()


class TestFirstAvailableOptimEdges:
    def test_get_provider_with_no_providers_returns_none(self):
        strategy = _isolated(FirstAvailableOptimStrategy)
        assert strategy.get_provider("m1", []) is None

    def test_step_result_released_when_not_active(self):
        strategy = _isolated(FirstAvailableOptimStrategy)
        strategy.timeout = 1
        strategy.redis_health_check = mock.Mock(check_interval=0.01)
        strategy.init_provider = mock.Mock(return_value=("model:m1", False))
        strategy._get_active_providers = lambda model_name, providers: []
        strategy.put_provider = mock.Mock()
        strategy._optimization_steps = lambda: (
            lambda model_name, providers: {"id": "step1", "api_host": "http://h1"},
        )

        with mock.patch.object(
            FirstAvailableStrategy, "get_provider", return_value=None
        ):
            result = strategy.get_provider("m1", _providers())

        assert result is None
        strategy.put_provider.assert_called_once()

    def test_stop_idle_monitor(self):
        strategy = _isolated(FirstAvailableOptimStrategy)
        strategy.keep_alive_monitor = mock.Mock()
        strategy.stop_idle_monitor()
        strategy.keep_alive_monitor.stop.assert_called_once()

    def test_last_used_key(self):
        strategy = _isolated(FirstAvailableOptimStrategy)
        assert strategy._last_used_key("m1") == "model:m1:last_used"

    def test_clear_buffer_removes_optimisation_keys(self):
        strategy = _isolated(FirstAvailableOptimStrategy)
        strategy.redis_client.set("model:m1:last_host", "h1")
        strategy.redis_client.sadd("model:m1:hosts", "h1")
        strategy.redis_client.set("model:m1:keep", "x")

        strategy._clear_buffer()

        assert strategy.redis_client.exists("model:m1:last_host") == 0
        assert strategy.redis_client.exists("model:m1:hosts") == 0
        assert strategy.redis_client.exists("model:m1:keep") == 1


class TestNWorkersInit:
    def test_constructor_registers_slot_scripts(self, tmp_path, fake_redis_factory):
        strategy = FirstAvailableOptimNWorkersStrategy(
            _config_path(tmp_path),
            monitor_check_interval=3600,
            ka_monitor_check_interval=0.02,
            clear_buffers=False,
            slot_lease_seconds=9,
            slot_max_age_seconds=99,
            logger=mock.Mock(),
        )
        try:
            assert strategy.slot_lease_seconds == 9
            assert strategy.slot_max_age_seconds == 99
            assert strategy._acquire_slot_script is not None
            assert strategy._release_slot_script is not None
            assert strategy._held_leases == {}
        finally:
            strategy.stop_idle_monitor()
            strategy.redis_health_check.stop()


class TestNWorkersEdges:
    def test_busy_counts_without_providers(self):
        strategy = _make_nworkers_strategy()
        assert strategy._busy_counts("m1", []) == {}

    def test_busy_counts_skips_failed_reads(self):
        strategy = _make_nworkers_strategy()
        pipe = mock.Mock()
        pipe.execute.return_value = [Exception("boom")]
        strategy.redis_client = mock.Mock()
        strategy.redis_client.pipeline.return_value = pipe

        counts = strategy._busy_counts("m1", [{"id": "p1", "nworkers": 1}])

        assert counts == {strategy._provider_key({"id": "p1"}): 0}

    def test_put_provider_swallows_release_failure(self):
        strategy = _make_nworkers_strategy()
        strategy._release_slot_script = mock.Mock(side_effect=RuntimeError("boom"))
        provider = {"id": "p1", "nworkers": 1, LEASE_FIELD: "tok"}

        strategy.put_provider("m1", provider)

        strategy._release_slot_script.assert_called_once()
        assert LEASE_FIELD not in provider
        assert provider.get("__chosen_field") is None
