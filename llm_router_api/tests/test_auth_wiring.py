"""
The auth wiring: the package's lazy exports, the key-store factory
(``_make_shared_redis_client`` / ``create_key_store``) and the
``FlaskEngine._setup_auth`` glue that ``prepare_flask_app()`` pulls in when
``LLM_ROUTER_AUTH_ENABLED`` is truthy.

Nothing here talks to a real Vault or Redis: the factory's Redis client is
stubbed at its single construction point, and VaultKeyStore authenticates
with the token method against a lazily-constructed ``hvac.Client`` (no IO
until the first API call).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import pytest
import redis
from flask import Flask

import llm_router_api.base.constants as constants_mod
import llm_router_api.core.auth as auth_pkg
import llm_router_api.core.auth.key_store as key_store_mod
import llm_router_api.core.engine as engine_mod
from llm_router_api.core.auth.key_store import create_key_store
from llm_router_api.core.auth.key_store.memory import MemoryKeyStore


class _FakeRedis:
    """A redis stand-in that only ever answers to ``ping``."""

    def __init__(self, *, ping_ok: bool = True) -> None:
        self._ping_ok = ping_ok
        self.pings = 0

    def ping(self) -> bool:
        self.pings += 1
        if not self._ping_ok:
            raise redis.ConnectionError("connection refused")
        return True


# ---------------------------------------------------------------------------
# Lazy package exports
# ---------------------------------------------------------------------------
def test_lazy_exports_resolve_and_report_missing() -> None:
    generator = auth_pkg.__getattr__("KeyGenerator")
    assert generator is getattr(auth_pkg, "KeyGenerator")
    # the resolved symbol is cached on the module, bypassing __getattr__
    assert "KeyGenerator" in vars(auth_pkg)
    with pytest.raises(AttributeError, match="no attribute"):
        auth_pkg.__getattr__("NoSuchAuthExport")


# ---------------------------------------------------------------------------
# create_key_store factory
# ---------------------------------------------------------------------------
def _no_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_ROUTER_AUTH_KEY_CACHE_TTL", "0")
    monkeypatch.setenv("LLM_ROUTER_AUTH_KEY_CACHE_JITTER", "0")


def test_factory_memory_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _no_cache(monkeypatch)
    monkeypatch.setattr(
        constants_mod,
        "LLM_ROUTER_AUTH_MEMORY_SEED_FILE",
        str(tmp_path / "seed.json"),
    )
    store, client = create_key_store("memory")
    assert isinstance(store, MemoryKeyStore)
    assert client is None


def test_factory_unknown_type() -> None:
    with pytest.raises(ValueError, match="Unknown auth key store type: bogus"):
        create_key_store("bogus")


def test_factory_vault_without_hvac(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(key_store_mod, "_VAULT_AVAILABLE", False)
    monkeypatch.setattr(
        key_store_mod, "_make_shared_redis_client", lambda kwargs: _FakeRedis()
    )
    with pytest.raises(RuntimeError, match="hvac is not installed"):
        create_key_store("vault", addr="http://vault.test", mount_path="secret")


def test_factory_vault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_router_api.core.auth.key_store.vault import VaultKeyStore

    _no_cache(monkeypatch)
    fake = _FakeRedis()
    monkeypatch.setattr(
        key_store_mod, "_make_shared_redis_client", lambda kwargs: fake
    )
    monkeypatch.setenv("LLM_ROUTER_AUTH_VAULT_TOKEN", "tok")
    store, client = create_key_store(
        "vault",
        addr="http://vault.test",
        mount_path="secret/data/llm-router",
        auth_method="token",
    )
    assert isinstance(store, VaultKeyStore)
    assert store._addr == "http://vault.test"
    assert store._wrapped is store  # external cache layer, no internal wrap
    assert client is fake


def test_factory_redis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_router_api.core.auth.key_store.redis_store import RedisKeyStore

    fake = _FakeRedis()
    monkeypatch.setattr(
        key_store_mod, "_make_shared_redis_client", lambda kwargs: fake
    )
    store, client = create_key_store("redis", redis_host="redis.test")
    assert isinstance(store, RedisKeyStore)
    assert store._redis is fake
    assert client is fake


def test_factory_wraps_with_cache_when_ttl_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm_router_api.core.auth.key_store.redis_cache import RedisKeyStoreCache

    monkeypatch.setattr(
        constants_mod,
        "LLM_ROUTER_AUTH_MEMORY_SEED_FILE",
        str(tmp_path / "seed.json"),
    )
    monkeypatch.setenv("LLM_ROUTER_AUTH_KEY_CACHE_TTL", "60")
    monkeypatch.setenv("LLM_ROUTER_AUTH_KEY_CACHE_JITTER", "5")
    store, _ = create_key_store("memory")
    assert isinstance(store, RedisKeyStoreCache)


# ---------------------------------------------------------------------------
# _make_shared_redis_client
# ---------------------------------------------------------------------------
def test_shared_client_prefers_explicit() -> None:
    fake = _FakeRedis()
    assert key_store_mod._make_shared_redis_client({"redis_client": fake}) is fake


def test_shared_client_builds_and_verifies(monkeypatch: pytest.MonkeyPatch) -> None:
    built: Dict[str, Any] = {}

    class _StubRedis:
        def __init__(self, **kwargs: Any) -> None:
            built.update(kwargs)

        def ping(self) -> bool:
            return True

    monkeypatch.setattr(redis, "Redis", _StubRedis)
    client = key_store_mod._make_shared_redis_client(
        {"redis_port": "6380", "redis_password": "pw"}
    )
    assert built["host"] == "127.0.0.1"
    assert built["port"] == 6380
    assert built["db"] == 0
    assert built["password"] == "pw"
    assert built["decode_responses"] is True
    assert isinstance(client, _StubRedis)


def test_shared_client_reports_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    class _StubRedis:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def ping(self) -> bool:
            raise redis.ConnectionError("connection refused")

    monkeypatch.setattr(redis, "Redis", _StubRedis)
    with pytest.raises(ConnectionError, match="unreachable"):
        key_store_mod._make_shared_redis_client({})


# ---------------------------------------------------------------------------
# FlaskEngine._setup_auth
# ---------------------------------------------------------------------------
def _config_path() -> str:
    return str(
        Path(__file__).resolve().parents[2]
        / "resources"
        / "configs"
        / "models-config.json"
    )


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        engine_mod,
        "LLMRouterServicesMonitor",
        lambda **kwargs: SimpleNamespace(start=lambda: None, stop=lambda: None),
    )
    return engine_mod.FlaskEngine(
        prompts_dir="resources/prompts", models_config_path=_config_path()
    )


def _auth_env(monkeypatch: pytest.MonkeyPatch, store_type: str) -> None:
    # The enabled flag is read as an engine-module global (prepare_flask_app
    # binds it once); the store type and the rest are imported inside
    # _setup_auth at call time, so both layers need the patch.
    monkeypatch.setattr(engine_mod, "LLM_ROUTER_AUTH_ENABLED", "true")
    monkeypatch.setattr(constants_mod, "LLM_ROUTER_AUTH_ENABLED", "true")
    monkeypatch.setattr(constants_mod, "LLM_ROUTER_AUTH_KEY_STORE", store_type)
    monkeypatch.setattr(constants_mod, "LLM_ROUTER_AUTH_AUDIT", "")


def test_setup_auth_memory(
    engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _auth_env(monkeypatch, "memory")
    monkeypatch.setattr(
        constants_mod,
        "LLM_ROUTER_AUTH_MEMORY_SEED_FILE",
        str(tmp_path / "seed.json"),
    )
    engine._setup_auth(Flask("auth-memory"))
    assert isinstance(engine._key_store, MemoryKeyStore)
    assert engine._rate_limiter is not None
    assert engine._perm_engine is not None
    assert engine._auth_config["key_prefix"]
    assert getattr(engine, "_auth_auditor_bridge", None) is None


def test_setup_auth_vault(engine, monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_router_api.core.auth.key_store.vault import VaultKeyStore

    _auth_env(monkeypatch, "vault")
    monkeypatch.setattr(
        constants_mod, "LLM_ROUTER_AUTH_VAULT_ADDR", "http://vault.test:8200"
    )
    monkeypatch.setattr(constants_mod, "LLM_ROUTER_AUTH_VAULT_AUTH_METHOD", "token")
    monkeypatch.setenv("LLM_ROUTER_AUTH_VAULT_TOKEN", "tok")
    monkeypatch.setattr(
        key_store_mod, "_make_shared_redis_client", lambda kwargs: _FakeRedis()
    )
    engine._setup_auth(Flask("auth-vault"))
    assert isinstance(engine._key_store, VaultKeyStore)
    assert engine._key_store._addr == "http://vault.test:8200"


def test_setup_auth_redis(engine, monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_router_api.core.auth.key_store.redis_store import RedisKeyStore

    _auth_env(monkeypatch, "redis")
    fake = _FakeRedis()
    monkeypatch.setattr(
        key_store_mod, "_make_shared_redis_client", lambda kwargs: fake
    )
    engine._setup_auth(Flask("auth-redis"))
    assert isinstance(engine._key_store, RedisKeyStore)
    # the verified client is shared with the rate limiter
    assert engine._rate_limiter._redis is fake


def test_setup_auth_audit_bridge(
    engine, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm_router_api.core.auth.audit import AuthAuditorBridge
    from llm_router_api.core.auditor import auditor as auditor_mod

    # The real AnyRequestAuditor drags in GPGAuditorLogStorage, which reads
    # and imports the auditor's public key at construction time.
    monkeypatch.setattr(
        auditor_mod, "AnyRequestAuditor", lambda **kwargs: SimpleNamespace()
    )
    _auth_env(monkeypatch, "memory")
    monkeypatch.setattr(constants_mod, "LLM_ROUTER_AUTH_AUDIT", "1")
    monkeypatch.setattr(
        constants_mod,
        "LLM_ROUTER_AUTH_MEMORY_SEED_FILE",
        str(tmp_path / "seed.json"),
    )
    engine._setup_auth(Flask("auth-audit"))
    assert isinstance(engine._auth_auditor_bridge, AuthAuditorBridge)
    assert engine._auth_auditor_bridge._auditor is not None


def test_setup_auth_disabled_is_a_noop(
    engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine_mod, "LLM_ROUTER_AUTH_ENABLED", "")
    monkeypatch.setattr(constants_mod, "LLM_ROUTER_AUTH_ENABLED", "")
    engine._setup_auth(Flask("auth-off"))
    assert getattr(engine, "_key_store", None) is None


# ---------------------------------------------------------------------------
# Engine metrics registration
# ---------------------------------------------------------------------------
class _StubAuthMetrics:
    pass


class _StubRouterMetrics:
    pass


class _StubPrometheus:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.ep_registered = False

    def register_metrics_ep(self) -> None:
        self.ep_registered = True


def test_register_auth_metrics_is_idempotent(
    engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    import llm_router_api.core.auth.metrics as auth_metrics_mod

    monkeypatch.setattr(auth_metrics_mod, "AuthMetrics", _StubAuthMetrics)
    app = Flask("metrics")
    engine.flask_app = app
    engine._register_auth_metrics()
    first = engine._auth_metrics
    engine._register_auth_metrics()  # second call: already registered
    assert isinstance(first, _StubAuthMetrics)
    assert engine._auth_metrics is first
    assert app.extensions["auth_metrics"] is first


def test_register_if_needed_and_prometheus(
    engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    import llm_router_api.core.auth.metrics as auth_metrics_mod
    import llm_router_api.core.router_metrics as router_metrics_mod

    monkeypatch.setattr(engine_mod, "USE_PROMETHEUS", True)
    monkeypatch.setattr(auth_metrics_mod, "AuthMetrics", _StubAuthMetrics)
    monkeypatch.setattr(router_metrics_mod, "RouterMetrics", _StubRouterMetrics)
    monkeypatch.setattr(engine_mod, "PrometheusMetrics", _StubPrometheus)
    app = Flask("prom")
    engine.flask_app = app

    engine._FlaskEngine__register_prometheus_if_needed(app)
    assert isinstance(app.extensions["prometheus_metrics"], _StubPrometheus)
    assert app.extensions["prometheus_metrics"].ep_registered
    assert engine.prometheus_metrics is app.extensions["prometheus_metrics"]

    engine._FlaskEngine__register_auth_metrics_if_needed()
    assert isinstance(engine._auth_metrics, _StubAuthMetrics)
    before = engine._auth_metrics
    engine._FlaskEngine__register_auth_metrics_if_needed()
    assert engine._auth_metrics is before  # guarded, not re-created

    engine._FlaskEngine__register_router_metrics_if_needed()
    assert isinstance(engine._router_metrics, _StubRouterMetrics)
    assert app.extensions["router_metrics"] is engine._router_metrics


def test_prometheus_registration_failure(
    engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(**kwargs: Any) -> None:
        raise RuntimeError("no prometheus for you")

    monkeypatch.setattr(engine_mod, "USE_PROMETHEUS", True)
    monkeypatch.setattr(engine_mod, "PrometheusMetrics", _boom)
    with pytest.raises(RuntimeError, match="Failed to register endpoints"):
        engine._FlaskEngine__register_prometheus_if_needed(Flask("boom"))
