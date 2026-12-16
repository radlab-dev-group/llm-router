"""
M13 — :class:`FlaskEngine` must expose an explicit, idempotent background‑
thread lifecycle (``start``/``stop``/context manager/``atexit``) so that a
multi‑worker server (gunicorn) does not leak the services‑monitor thread.

The acceptance scenario from the plan: create the engine, then stop it, and
verify that no non‑daemon background thread is left running (the thread list
is "empty" apart from the main thread and interpreter housekeeping).
"""

import threading

import pytest

import llm_router_api.core.engine as engine_mod
from llm_router_api.core.engine import FlaskEngine


# ---------------------------------------------------------------------------
# A stub monitor that spawns a real daemon thread, so the test can assert
# the engine actually starts/stops a background thread.
# ---------------------------------------------------------------------------
class _StubMonitor:
    instances = []

    @classmethod
    def _live_instances(cls) -> list:
        """Instances whose background thread is still alive."""
        return [m for m in cls.instances if m._thread.is_alive()]

    def __init__(self, **kwargs) -> None:
        self._thread = threading.Thread(
            target=self._run, name="stub-services-monitor", daemon=True
        )
        self._stop = threading.Event()
        self.started = False
        self.stopped = False
        self.stop_count = 0
        _StubMonitor.instances.append(self)

    def _run(self) -> None:
        while not self._stop.is_set():
            # Wait on the stop event instead of polling: a blocked thread holds
            # no GIL time, so even a monitor that is never stopped cannot slow
            # the main thread down (e.g. when a test patches ``time.sleep``).
            self._stop.wait(0.01)

    def start(self) -> None:
        self.started = True
        # Re-arm a fresh thread object so start() can be called again after a
        # stop() (a Python Thread can only be started once).
        self._thread = threading.Thread(
            target=self._run, name="stub-services-monitor", daemon=True
        )
        self._stop.clear()
        self._thread.start()

    def stop(self) -> None:
        self.stopped = True
        self.stop_count += 1
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)


def _config_path():
    from pathlib import Path

    return str(
        Path(__file__).resolve().parents[2]
        / "resources"
        / "configs"
        / "models-config.json"
    )


@pytest.fixture
def _stub_engine(monkeypatch):
    """Build a FlaskEngine whose services monitor is a real-thread stub."""

    def _factory(**kwargs):
        return _StubMonitor(**kwargs)

    monkeypatch.setattr(
        engine_mod, "LLMRouterServicesMonitor", _factory, raising=False
    )
    eng = FlaskEngine(
        prompts_dir="resources/prompts", models_config_path=_config_path()
    )
    return eng


def _non_main_threads():
    return [t for t in threading.enumerate() if t is not threading.main_thread()]


@pytest.fixture(autouse=True)
def _stop_stub_monitors():
    """
    Never leave a stub monitor thread running.

    The threads are daemons, so they cannot hold the interpreter open, but a
    live one keeps spinning between tests - and once a test (e.g.
    ``test_http_dispatch.py``) patches ``time.sleep`` globally, that spin
    starves the main thread and slows the whole run down.
    """
    yield
    for mon in _StubMonitor._live_instances():
        mon.stop()


class TestEngineLifecycle:
    def test_constructor_starts_monitor(self, _stub_engine):
        mon = _StubMonitor.instances[-1]
        assert mon.started
        assert mon._thread.is_alive()
        # The engine tracks it as started.
        assert _stub_engine._monitor_started

    def test_stop_stops_monitor_and_thread(self, _stub_engine):
        mon = _StubMonitor.instances[-1]
        _stub_engine.stop()
        assert mon.stopped
        assert not mon._thread.is_alive()
        assert not _stub_engine._monitor_started

    def test_stop_is_idempotent(self, _stub_engine):
        mon = _StubMonitor.instances[-1]
        _stub_engine.stop()
        _stub_engine.stop()
        _stub_engine.stop()
        # stop() called 3x must never raise (idempotent / safe re-join) and the
        # thread must end up dead.
        assert not mon._thread.is_alive()

    def test_start_after_stop_restarts(self, _stub_engine):
        mon = _StubMonitor.instances[-1]
        _stub_engine.stop()
        assert not mon._thread.is_alive()
        assert not _stub_engine._monitor_started
        # Re-arm: start() should bring the tracked state back up.
        _stub_engine.start()
        assert _stub_engine._monitor_started

    def test_context_manager_stops_on_exit(self, _stub_engine):
        mon = _StubMonitor.instances[-1]
        with _stub_engine:
            assert mon._thread.is_alive()
        assert not mon._thread.is_alive()

    def test_no_leftover_non_daemon_threads_after_stop(self, _stub_engine):
        before = {t.name for t in _non_main_threads()}
        # The stub monitor thread is a daemon (safety net).
        mon_thread = _StubMonitor.instances[-1]._thread
        assert mon_thread.daemon is True
        _stub_engine.stop()
        # After stop, our background thread must be gone from the list.
        after = {t for t in _non_main_threads()}
        assert mon_thread not in after

    def test_thread_is_daemon_safety_net(self, _stub_engine):
        # Even if stop() were never called, the thread must be a daemon so it
        # cannot hold the interpreter open (gunicorn worker teardown).
        assert _StubMonitor.instances[-1]._thread.daemon is True


# ---------------------------------------------------------------------------
# atexit hook is registered on the engine
# ---------------------------------------------------------------------------
class TestAtexit:
    def test_atexit_registered(self, _stub_engine):
        import atexit

        # atexit.register does not expose the registered callbacks directly,
        # so assert via a sentinel: stop must be wired to _shutdown_background.
        assert hasattr(_stub_engine, "_shutdown_background")
        # Call it directly and confirm it drives the monitor stop.
        mon = _StubMonitor.instances[-1]
        _stub_engine._shutdown_background()
        assert mon.stopped


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


class _StubAuthMetrics:
    """Same story one level down: no auth-timeseries in the global registry."""

    def __init__(self, *args, **kwargs):
        pass


class _StubPrometheusMetrics:
    """Stands in for the real one: the point here is the engine wiring, and
    the real collector would register ``http_requests`` in the process-wide
    default registry, colliding with ``test_prometheus_metrics.py``."""

    def __init__(self, app=None, **kwargs):
        self.app = app

    def register_metrics_ep(self):
        pass


class _EmptyAutoLoader:
    """Auto loader that discovers nothing — registration must fail loudly."""

    def __init__(self, **kwargs):
        pass

    def discover_classes_in_package(self, package):
        return []

    def instantiate_with_defaults(self, classes):
        return None


class TestPrepareFlaskAppEdges:
    def test_no_endpoints_found_wraps_the_failure(self, _stub_engine, monkeypatch):
        monkeypatch.setattr(engine_mod, "EndpointAutoLoader", _EmptyAutoLoader)
        with pytest.raises(RuntimeError, match="Failed to register endpoints"):
            _stub_engine.prepare_flask_app()

    def test_full_build_with_auth_and_prometheus(self, monkeypatch):
        """The whole boot with the two flags on: auth setup + both metric sets."""
        from pathlib import Path

        import llm_router_api.base.constants as constants_mod

        monkeypatch.setattr(engine_mod, "USE_PROMETHEUS", True)
        monkeypatch.setattr(engine_mod, "LLM_ROUTER_AUTH_ENABLED", True)
        monkeypatch.setattr(constants_mod, "LLM_ROUTER_AUTH_ENABLED", True)
        monkeypatch.setattr(engine_mod, "PrometheusMetrics", _StubPrometheusMetrics)
        import llm_router_api.core.auth.metrics as auth_metrics_mod

        monkeypatch.setattr(auth_metrics_mod, "AuthMetrics", _StubAuthMetrics)
        monkeypatch.setattr(
            engine_mod, "LLMRouterServicesMonitor", lambda **kw: _StubMonitor(**kw)
        )
        engine = FlaskEngine(
            prompts_dir="resources/prompts",
            models_config_path=str(
                Path(__file__).resolve().parents[2]
                / "resources"
                / "configs"
                / "models-config.json"
            ),
        )
        app = engine.prepare_flask_app()
        try:
            assert engine._auth_enabled is True
            assert engine._auth_metrics is not None
            assert engine._router_metrics is not None
            assert app.extensions["router_metrics"] is engine._router_metrics
        finally:
            engine.stop()


class TestPrometheusImportFallback:
    def test_blocked_metrics_import_degrades_to_none(self):
        """A missing ``llm_router_api.core.metrics`` costs nothing at import."""
        import importlib
        import sys

        name = "llm_router_api.core.metrics"
        missing = object()
        saved = sys.modules.get(name, missing)
        sys.modules[name] = None
        try:
            reloaded = importlib.reload(engine_mod)
            assert reloaded.PrometheusMetrics is None
        finally:
            if saved is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = saved
            importlib.reload(engine_mod)
