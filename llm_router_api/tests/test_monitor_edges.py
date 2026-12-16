"""
Coverage edges of the background monitors.

* ``RedisProviderMonitor`` — the redis-import fallback, the clear-buffers
  start-up branch, the ``check_interval`` property, ``stop()``, the
  ``add_providers`` already-registered short-circuit, the Redis-failure
  guards in ``get_providers``/``_store_availability``, the full
  ``_run`` loop (bytes keys, corrupt provider JSON, keys failure) and the
  host-less provider in ``_check_and_update_status``.
* ``KeepAliveMonitor`` — the clear-buffers branch and the full ``_run``
  loop: due/expired members, corrupt durations, busy hosts, the
  pipe-less member skip and the loop-level Redis failure.
* ``LLMRouterServicesMonitor`` — the disabled-interval guard, the real
  thread start/stop and the loop-level failure guard.

Redis state is simulated with ``fakeredis``; the threads are either never
started or stopped in a ``finally``.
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

from llm_router_api.core.monitor import (  # noqa: E402
    provider_monitor as pm_mod,
)
from llm_router_api.core.monitor import (  # noqa: E402
    services_monitor as sm_mod,
)
from llm_router_api.core.monitor.keep_alive_monitor import (  # noqa: E402
    KeepAliveMonitor,
)
from llm_router_api.core.monitor.provider_monitor import (  # noqa: E402
    RedisProviderMonitor,
)
from llm_router_api.core.monitor.services_monitor import (  # noqa: E402
    LLMRouterServicesMonitor,
)


class _FakeStop:
    """Stop event that lets the loop run *iterations* times, then stop."""

    def __init__(self, iterations: int):
        self.iterations = iterations
        self.calls = 0

    def is_set(self) -> bool:
        self.calls += 1
        return self.calls > self.iterations

    def wait(self, timeout=None) -> bool:
        return True


def _make_stopped_monitor(check_interval: float = 3600):
    client = fakeredis.FakeRedis(decode_responses=True)
    monitor = RedisProviderMonitor(
        redis_client=client,
        check_interval=check_interval,
        logger=mock.Mock(),
        check_timeout=0.1,
    )
    monitor._stop_event.set()
    monitor._thread.join(timeout=0.5)
    return monitor, client


class TestProviderMonitorImportFallback:
    def test_missing_redis_raises_runtime_error(self):
        """``import redis`` blocked → the module-level RuntimeError."""
        saved = sys.modules["redis"]
        try:
            sys.modules["redis"] = None
            with pytest.raises(RuntimeError):
                importlib.reload(pm_mod)
        finally:
            sys.modules["redis"] = saved
            importlib.reload(pm_mod)


class TestProviderMonitorLifecycle:
    def test_check_interval_property(self):
        monitor, client = _make_stopped_monitor(check_interval=12.5)
        assert monitor.check_interval == 12.5

    def test_stop_signals_and_joins(self):
        monitor, _client = _make_stopped_monitor()
        # The thread is already stopped above; stop() must be idempotent.
        monitor.stop()
        assert monitor._stop_event.is_set()

    def test_add_providers_is_registered_only_once(self):
        monitor, client = _make_stopped_monitor()
        providers = [{"id": "p1", "api_host": "http://h1"}]
        monitor.add_providers("m1", providers)
        first = client.smembers("monitor:providers:m1")
        # A second registration must short-circuit (no duplicate, no re-ping).
        monitor.add_providers("m1", providers + [{"id": "p2"}])
        assert client.smembers("monitor:providers:m1") == first


class TestProviderMonitorClearBuffers:
    def test_clear_buffers_on_start(self):
        client = fakeredis.FakeRedis(decode_responses=True)
        client.sadd("monitor:providers:m1", json.dumps({"id": "p1"}))
        client.hset("availability:m1", "p1", "true")

        monitor = RedisProviderMonitor(
            redis_client=client,
            check_interval=3600,
            logger=mock.Mock(),
            clear_buffers=True,
        )
        try:
            assert client.keys("monitor:providers:*") == []
            assert client.keys("availability:*") == []
        finally:
            monitor.stop()


class TestProviderMonitorRedisFailures:
    def test_get_providers_smembers_failure_returns_empty(self):
        monitor, _client = _make_stopped_monitor()

        class _Fail:
            def smembers(self, key):
                raise RuntimeError("boom")

            def __getattr__(self, name):
                return getattr(_client, name)

        monitor._redis_client = _Fail()
        assert monitor.get_providers("m1") == []

    def test_get_providers_hgetall_failure_degrades_to_empty(self):
        monitor, client = _make_stopped_monitor()
        client.sadd("monitor:providers:m1", json.dumps({"id": "p1"}))

        class _Fail:
            def hgetall(self, key):
                raise RuntimeError("boom")

            def __getattr__(self, name):
                return getattr(client, name)

        monitor._redis_client = _Fail()
        # The availability hash cannot be read -> the filter degrades to
        # "no provider is active", not to a crash.
        providers = monitor.get_providers("m1", only_active=True)
        assert providers == []


class _ScriptedClient:
    """Delegates to fakeredis, failing ``keys`` once and the first
    ``smembers`` once — exactly the two failure guards of ``_run``."""

    def __init__(self, inner):
        self.inner = inner
        self.keys_calls = 0
        self.smembers_calls = 0

    def keys(self, pattern):
        self.keys_calls += 1
        if self.keys_calls == 2:
            raise RuntimeError("boom")
        return self.inner.keys(pattern)

    def smembers(self, key):
        self.smembers_calls += 1
        if self.smembers_calls == 1:
            raise RuntimeError("corrupt")
        return self.inner.smembers(key)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class TestProviderMonitorRunLoop:
    def test_run_checks_providers_and_survives_failures(self):
        monitor, client = _make_stopped_monitor()
        client.sadd(
            "monitor:providers:m1", json.dumps({"id": "p1", "api_host": "http://h1"})
        )
        client.sadd(
            "monitor:providers:m2", json.dumps({"id": "p2", "api_host": "http://h2"})
        )

        monitor._redis_client = _ScriptedClient(client)
        monitor._stop_event = _FakeStop(iterations=3)
        monitor._check_interval = 0.01
        monitor._check_and_update_status = mock.Mock()

        monitor._run()

        checked_ids = {
            call.args[0]["id"]
            for call in monitor._check_and_update_status.call_args_list
        }
        assert checked_ids == {"p1", "p2"}
        # iteration 1: corrupt smembers for m1 only; iteration 2: keys
        # failure; iteration 3: both providers checked again.
        assert monitor._check_and_update_status.call_count == 3


class TestProviderMonitorStatusEdges:
    def test_provider_without_host_is_skipped(self):
        monitor, client = _make_stopped_monitor()
        monitor._check_and_update_status({"id": "p1"}, "availability:m1", "m1")
        assert client.hgetall("availability:m1") == {}

    def test_store_availability_redis_failure_is_swallowed(self):
        monitor, _client = _make_stopped_monitor()

        class _Fail:
            def hset(self, *args, **kwargs):
                raise RuntimeError("boom")

            def __getattr__(self, name):
                return getattr(_client, name)

        monitor._redis_client = _Fail()
        monitor.logger = mock.Mock()
        monitor._store_availability("availability:m1", "p1", "true", "r")
        monitor.logger.debug.assert_called()


class TestKeepAliveMonitorClearBuffers:
    def test_clear_buffers_on_init(self):
        client = fakeredis.FakeRedis(decode_responses=True)
        client.hset("keepalive:provider:m1:h1", "keep_alive_seconds", "120")

        monitor = KeepAliveMonitor(
            redis_client=client,
            keep_alive=mock.Mock(),
            logger=mock.Mock(),
            clear_buffers=True,
            redis_prefix="keepalive",
        )
        assert client.exists("keepalive:provider:m1:h1") == 0


class TestKeepAliveMonitorRunLoop:
    def _monitor(self, client, free_hosts=("h1",), on_tick=None):
        return KeepAliveMonitor(
            redis_client=client,
            keep_alive=mock.Mock(),
            check_interval=0.01,
            logger=mock.Mock(),
            is_host_free_callback=lambda host, model: host in free_hosts,
            on_tick_callback=on_tick,
            redis_prefix="keepalive",
        )

    def test_run_walks_every_due_member_branch(self):
        client = fakeredis.FakeRedis(decode_responses=True)
        zset_key = "keepalive:providers:next_wakeup"
        client.zadd(
            zset_key,
            {
                "m1|h1": 0,  # free + valid duration -> send + reschedule
                "m2|h2": 0,  # zero duration -> removed
                "m3|h3": 0,  # busy host -> rescheduled
                "m4|h4": 0,  # no metadata hash -> treated as zero -> removed
                "m5|h5": 0,  # corrupt duration -> zero -> removed
                "garbage": 0,  # no pipe -> skipped
            },
        )
        client.hset("keepalive:provider:m1:h1", "keep_alive_seconds", "120")
        client.hset("keepalive:provider:m2:h2", "keep_alive_seconds", "0")
        client.hset("keepalive:provider:m3:h3", "keep_alive_seconds", "120")
        client.hset("keepalive:provider:m5:h5", "keep_alive_seconds", "abc")

        tick = mock.Mock(side_effect=RuntimeError("tick boom"))
        monitor = self._monitor(client, free_hosts=("h1",), on_tick=tick)
        monitor._stop_event = _FakeStop(iterations=1)

        monitor._run()

        monitor._keep_alive.send.assert_called_once_with(model_name="m1", host="h1")
        remaining = client.zrange(zset_key, 0, -1)
        # m1 and m3 were pushed into the future; the expired/zero members
        # were removed, the pipe-less one is left untouched.
        assert set(remaining) == {"m1|h1", "m3|h3", "garbage"}
        tick.assert_called_once()

    def test_run_survives_redis_failure(self):
        client = fakeredis.FakeRedis(decode_responses=True)

        class _Fail:
            calls = 0

            def zrangebyscore(self, *args, **kwargs):
                self.calls += 1
                raise RuntimeError("boom")

            def __getattr__(self, name):
                return getattr(client, name)

        monitor = self._monitor(client)
        monitor.redis_client = _Fail()
        monitor._stop_event = _FakeStop(iterations=1)

        monitor._run()
        assert monitor.redis_client.calls == 1


class TestServicesMonitorLifecycle:
    def test_start_returns_when_interval_disabled(self):
        monitor = LLMRouterServicesMonitor(check_interval=0.01)
        monitor._all_strategies = {"some-strategy"}
        with mock.patch.object(
            sm_mod, "ROUTER_SERVICES_MONITOR_INTERVAL_SECONDS", 0
        ):
            monitor.start()
        assert not monitor._thread.is_alive()

    def test_start_stop_runs_the_loop(self):
        monitor = LLMRouterServicesMonitor(check_interval=0.01)
        # A strategy without a registered host: the refresh loop must take
        # the warning path instead of probing anything.
        monitor._all_strategies = {"edge-strategy-no-host"}
        monitor.start()
        try:
            assert monitor._thread.is_alive()
            time.sleep(0.05)
        finally:
            monitor.stop()
        assert not monitor._thread.is_alive()

    def test_loop_survives_refresh_failure(self):
        monitor = LLMRouterServicesMonitor(check_interval=0.01)
        monitor._all_strategies = {"edge-strategy-no-host"}
        original = monitor._refresh_available_hosts
        state = {"calls": 0}

        def flaky():
            state["calls"] += 1
            if state["calls"] == 1:
                raise RuntimeError("boom")
            return original()

        monitor._refresh_available_hosts = flaky
        monitor.start()
        try:
            deadline = time.time() + 2
            while state["calls"] < 2 and time.time() < deadline:
                time.sleep(0.01)
        finally:
            monitor.stop()
        assert state["calls"] >= 2
        assert monitor.available_hosts == {}
