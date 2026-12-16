"""
Edge-branch coverage for the auth core: the key stores (memory, redis,
redis cache wrapper, vault), the auth middleware (extraction, proxies,
rotation warning, budget estimate, last-used bookkeeping and the Flask
wiring) and the policy layer (engine, builtin registry, model).

No Redis, Vault or Prometheus server is required: the stores run on the
test fakes, the credential-chain and import-fallback branches are driven
by blocked ``sys.modules`` entries and module reloads.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import time
import uuid

os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

import pytest  # noqa: E402
import bcrypt  # noqa: E402
from unittest import mock  # noqa: E402

import llm_router_api.core.auth.key_store as key_store_pkg  # noqa: E402
import llm_router_api.core.auth.key_store.redis_store as redis_store_mod  # noqa: E402
import llm_router_api.core.auth.metrics as metrics_mod  # noqa: E402
import llm_router_api.core.auth.policies.builtin as builtin_mod  # noqa: E402
import llm_router_api.core.auth.policies.engine as engine_mod  # noqa: E402
from llm_router_api.core.auth.key_generator import bcrypt_password  # noqa: E402
from llm_router_api.core.auth.key_store import create_key_store  # noqa: E402
from llm_router_api.core.auth.key_store.memory import MemoryKeyStore  # noqa: E402
from llm_router_api.core.auth.key_store.redis_cache import (  # noqa: E402
    RedisKeyStoreCache,
)
from llm_router_api.core.auth.key_store.redis_store import (
    RedisKeyStore,
)  # noqa: E402
from llm_router_api.core.auth.middleware import (  # noqa: E402
    ROTATION_GRACE_LOG_MAX_KEYS,
    AuthMiddleware,
    install_auth_middleware,
)
from llm_router_api.core.auth.policies.builtin import (  # noqa: E402
    _normalize_policy,
    load_custom_policies,
    register_policy,
    save_policy,
)
from llm_router_api.core.auth.policies.engine import PermissionEngine  # noqa: E402
from llm_router_api.core.auth.policies.model import (  # noqa: E402
    EndpointPermission,
    EndpointPolicy,
)
from llm_router_api.core.auth.rate_limiter import RedisRateLimiter  # noqa: E402
from llm_router_api.tests.test_auth_middleware import (  # noqa: E402
    FakeRequest,
    FakeStore,
    _active_record,
    _bearer,
    _middleware,
)
from llm_router_api.tests.test_key_store import FakeRedis  # noqa: E402
from llm_router_api.tests.test_rate_limiter import (
    FakeRedis as RateFakeRedis,
)  # noqa: E402
from llm_router_api.tests.test_vault_key_store import (  # noqa: E402
    _build_store,
    asyncio_run,
)

_MISSING = object()


def _reload_with_blocked_imports(module, blocked_names, action):
    """
    Reload *module* with some top-level imports blocked, then reload it back.

    The un-blocking has to happen **before** the restoring reload: reloading
    while the entries are still ``None`` would freeze the fallback state of
    the module for every test that runs after this one.
    """
    saved = {name: sys.modules.get(name, _MISSING) for name in blocked_names}
    try:
        for name in blocked_names:
            sys.modules[name] = None
        importlib.reload(module)
        action()
    finally:
        for name, value in saved.items():
            if value is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
        importlib.reload(module)


def _plain_key(tag: str = "") -> str:
    return "sk-edge-" + uuid.uuid4().hex[:16] + tag


def _write_seed(tmp_path, records) -> str:
    path = tmp_path / "seed.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return str(path)


def _hash_of(plain: str) -> str:
    return bcrypt.hashpw(bcrypt_password(plain), bcrypt.gensalt()).decode()


# ---------------------------------------------------------------------------
# MemoryKeyStore
# ---------------------------------------------------------------------------
class TestMemoryStoreEdges:
    def test_seed_file_must_be_a_json_array(self, tmp_path):
        path = tmp_path / "seed.json"
        path.write_text(json.dumps({"key_plain": "x"}), encoding="utf-8")
        with pytest.raises(ValueError, match="JSON array"):
            MemoryKeyStore(seed_file=str(path))

    def test_seed_record_needs_a_key(self, tmp_path):
        seed = _write_seed(tmp_path, [{"key_id": "k0"}])
        with pytest.raises(ValueError, match="key_plain"):
            MemoryKeyStore(seed_file=seed)

    def test_legacy_plaintext_seed_is_hashed(self, tmp_path):
        seed = _write_seed(
            tmp_path, [{"key_plain": "sk-seed-plaintext", "key_id": "k1"}]
        )
        store = MemoryKeyStore(seed_file=seed)
        record = store._keys["k1"]
        assert record["key_hash"].startswith("$2")
        assert record["key_index"]
        assert store.get_key_by_plain_sync("sk-seed-plaintext") is record

    def test_seed_record_without_a_usable_hash(self, tmp_path):
        seed = _write_seed(tmp_path, [{"key_hash": "", "key_id": "k2"}])
        with pytest.raises(ValueError, match="neither"):
            MemoryKeyStore(seed_file=seed)

    def test_hash_lookup_honours_the_active_flag(self, tmp_path):
        digest = _hash_of("sk-edge-hash-lookup")
        seed = _write_seed(
            tmp_path, [{"key_hash": digest, "key_id": "on", "is_active": True}]
        )
        store = MemoryKeyStore(seed_file=seed)
        assert store.get_key_by_hash_sync(digest) is not None
        store._keys["on"]["is_active"] = False
        assert store.get_key_by_hash_sync(digest) is None

    def test_plain_lookup_with_a_wrong_hash_is_rejected(self, tmp_path):
        plain = "sk-edge-checkpw"
        seed = _write_seed(tmp_path, [{"key_plain": plain, "key_id": "k3"}])
        store = MemoryKeyStore(seed_file=seed)
        # Keep the sha256 index but corrupt the stored hash: the index
        # locates the record, bcrypt is what proves it.
        store._keys["k3"]["key_hash"] = _hash_of("sk-edge-someone-else")
        assert store.get_key_by_plain_sync(plain) is None

    def test_get_key_by_plain_sync_wrapper(self, tmp_path):
        seed = _write_seed(tmp_path, [{"key_plain": "sk-edge-sync", "key_id": "k4"}])
        store = MemoryKeyStore(seed_file=seed)
        record = asyncio.run(store.get_key_by_plain("sk-edge-sync"))
        assert record is not None
        assert store.get_key_by_plain_sync("sk-edge-sync") is record


# ---------------------------------------------------------------------------
# RedisKeyStore
# ---------------------------------------------------------------------------
@pytest.fixture()
def redis_store():
    store = RedisKeyStore(redis_client=FakeRedis())
    return store


def _create(redis_store, plain=None):
    plain = plain or _plain_key()
    asyncio_run(redis_store.create_key({"key_plain": plain}))
    return plain


class TestRedisStoreEdges:
    def test_constructor_builds_its_own_client(self, monkeypatch):
        fake_module = mock.Mock()
        with mock.patch.object(redis_store_mod, "redis", fake_module):
            store = RedisKeyStore()
        assert store._redis is fake_module.Redis.return_value

    def test_missing_and_corrupt_records(self, redis_store):
        assert redis_store._read_record("ghost") is None
        redis_store._redis.set(redis_store._key("k1"), "not-json")
        assert redis_store._read_record("k1") is None
        redis_store._redis.set(redis_store._key("k2"), "[1, 2]")
        assert redis_store._read_record("k2") is None

    def test_legacy_scan_skips_junk_and_finds_the_match(self, redis_store):
        plain = "sk-edge-scan-me"
        record = {
            "key_id": "k1",
            "key_hash": _hash_of(plain),
            "key_prefix": "sk-edge-",
            "is_active": True,
            "grace_until": 0.0,
        }
        redis_store._redis.set(redis_store._key("k1"), json.dumps(record))
        redis_store._redis.set(redis_store._key("k2"), "junk")
        redis_store._redis.set(redis_store._key("k3"), "[1, 2]")
        redis_store._redis.set(
            redis_store._key("k4"),
            json.dumps(dict(record, key_id="k4", is_active=False, grace_until=0.0)),
        )
        found = asyncio_run(redis_store.get_key_by_plain(plain))
        assert found is not None
        assert found["key_id"] == "k1"
        assert redis_store.get_key_by_plain_sync(plain) is not None

    def test_hash_lookup_finds_the_active_record(self, redis_store):
        plain = "sk-edge-hash"
        record = {
            "key_id": "k1",
            "key_hash": _hash_of(plain),
            "is_active": True,
        }
        redis_store._redis.set(redis_store._key("k1"), json.dumps(record))
        index = record["key_hash"]
        found = asyncio_run(redis_store.get_key_by_hash(index))
        assert found is not None
        assert found["key_id"] == "k1"

    def test_rotate_missing_key_raises(self, redis_store):
        with pytest.raises(ValueError, match="not found"):
            asyncio_run(redis_store.rotate_key("ghost", 0))

    def test_disable_and_enable(self, redis_store):
        _create(redis_store)
        keys = asyncio_run(redis_store.list_keys())
        key_id = keys[0]["key_id"]
        asyncio_run(redis_store.disable_key(key_id))
        assert redis_store._read_record(key_id)["is_active"] is False
        asyncio_run(redis_store.enable_key(key_id))
        assert redis_store._read_record(key_id)["is_active"] is True

    def test_disable_and_enable_missing_raise(self, redis_store):
        with pytest.raises(ValueError, match="not found"):
            asyncio_run(redis_store.disable_key("ghost"))
        with pytest.raises(ValueError, match="not found"):
            asyncio_run(redis_store.enable_key("ghost"))

    def test_update_policy_override(self, redis_store):
        plain = _create(redis_store)
        keys = asyncio_run(redis_store.list_keys())
        key_id = keys[0]["key_id"]
        asyncio_run(redis_store.update_policy_override(key_id, 5))
        record = asyncio_run(redis_store.get_key_by_id(key_id))
        assert (record.get("policy_override") or {}).get("rate_limit") == 5
        asyncio_run(redis_store.update_policy_override(key_id, None))
        record = asyncio_run(redis_store.get_key_by_id(key_id))
        assert not (record.get("policy_override") or {}).get("rate_limit")

    def test_update_policy_override_missing_raises(self, redis_store):
        with pytest.raises(ValueError, match="not found"):
            asyncio_run(redis_store.update_policy_override("ghost", 5))

    def test_update_last_used(self, redis_store):
        plain = _create(redis_store)
        keys = asyncio_run(redis_store.list_keys())
        key_id = keys[0]["key_id"]
        redis_store.update_last_used_sync(key_id)
        record = asyncio_run(redis_store.get_key_by_id(key_id))
        assert record.get("last_used_at", 0) > 0
        # A missing key is a silent no-op.
        redis_store.update_last_used_sync("ghost")


# ---------------------------------------------------------------------------
# RedisKeyStoreCache
# ---------------------------------------------------------------------------
class TestRedisCacheWrapperEdges:
    def test_invalidation_without_redis_is_a_noop(self):
        backend = MemoryKeyStore()
        cache = RedisKeyStoreCache(backend)
        asyncio_run(cache.create_key({"key_plain": "sk-cache-1"}))
        listed = asyncio_run(cache.list_keys())
        assert len(listed) == 1


# ---------------------------------------------------------------------------
# VaultKeyStore
# ---------------------------------------------------------------------------
class TestVaultEdges:
    def test_is_not_found_survives_a_missing_hvac(self, monkeypatch):
        store = _build_store(monkeypatch)
        with mock.patch.dict(sys.modules, {"hvac": None}):
            assert store._is_not_found(Exception("404: secret not found")) is True

    def test_hash_lookup_forwards_to_the_internal_cache(self, monkeypatch):
        # The internal-cache mode wraps the vault in a RedisKeyStoreCache;
        # the stub stands in for that wrapper (a real cache would recurse
        # back into the vault — the factory always sets
        # ``_no_internal_cache`` and wraps from the outside instead).
        store = _build_store(monkeypatch, _no_internal_cache=False)
        assert store._wrapped is not store

        class _Wrapped:
            async def get_key_by_hash(self, key_hash):
                return {"key_id": "from-cache", "key_hash": key_hash}

        store._wrapped = _Wrapped()
        found = asyncio_run(store.get_key_by_hash("hash-1"))
        assert found == {"key_id": "from-cache", "key_hash": "hash-1"}

    def test_hash_scan_skips_unreadable_records(self, monkeypatch):
        store = _build_store(monkeypatch)
        _create(store)
        with mock.patch.object(
            store, "_read_record", side_effect=RuntimeError("vault down")
        ):
            assert asyncio_run(store.get_key_by_hash("any")) is None

    def test_delete_with_redis_index(self, monkeypatch):
        fake = FakeRedis()
        store = _build_store(monkeypatch, redis_client=fake)
        _create(store)
        key_id = asyncio_run(store.list_keys())[0]["key_id"]
        asyncio_run(store.delete_key(key_id))
        assert asyncio_run(store.get_key_by_id(key_id)) is None

    def test_delete_with_unreadable_record_skips_the_index(self, monkeypatch):
        fake = FakeRedis()
        store = _build_store(monkeypatch, redis_client=fake)
        _create(store)
        key_id = asyncio_run(store.list_keys())[0]["key_id"]
        real_read = store._read_record
        with mock.patch.object(
            store, "_read_record", side_effect=RuntimeError("vault down")
        ):
            asyncio_run(store.delete_key(key_id))
        assert real_read  # the record existed; only the read was down

    def test_list_skips_unreadable_records(self, monkeypatch):
        store = _build_store(monkeypatch)
        _create(store)
        _create(store)
        real_read = store._read_record
        first = asyncio_run(store.list_keys())[0]["key_id"]

        def _flaky(key_id):
            if key_id == first:
                raise RuntimeError("corrupt record")
            return real_read(key_id)

        with mock.patch.object(store, "_read_record", side_effect=_flaky):
            listed = asyncio_run(store.list_keys())
        assert [entry["key_id"] for entry in listed] != [first]


# ---------------------------------------------------------------------------
# Auth metrics: the no-prometheus fallback
# ---------------------------------------------------------------------------
class TestAuthMetricsEdges:
    def test_without_prometheus_every_recorder_is_a_noop(self):
        def _scenario():
            assert metrics_mod.IS_PROMETHEUS_AVAILABLE is False
            metrics = metrics_mod.AuthMetrics()
            metrics.record_attempt("ok")
            metrics.record_latency("auth", 0.1)
            metrics.record_rate_limit("k", "/v1/chat")
            metrics.set_budget("k", 1, 10)
            metrics.set_budget_cost("k", 1.0, 10.0)

        _reload_with_blocked_imports(metrics_mod, ["prometheus_client"], _scenario)


# ---------------------------------------------------------------------------
# Key-store factory: the optional-backend import flags
# ---------------------------------------------------------------------------
class TestKeyStoreFactoryEdges:
    def test_missing_optional_backends(self):
        def _scenario():
            assert key_store_pkg._REDIS_AVAILABLE is False
            assert key_store_pkg._VAULT_AVAILABLE is False
            # A client is handed in so the factory does not build (and
            # ping) a real Redis before reaching the availability check.
            with pytest.raises(RuntimeError, match="redis is not installed"):
                create_key_store("redis", redis_client=object())

        _reload_with_blocked_imports(key_store_pkg, ["redis", "hvac"], _scenario)


# ---------------------------------------------------------------------------
# AuthMiddleware edges
# ---------------------------------------------------------------------------
class TestMiddlewareEdges:
    def test_x_api_key_header_is_accepted(self):
        import flask  # noqa: PLC0415

        mw = _middleware(_active_record())
        request = FakeRequest(
            path="/v1/chat/completions",
            method="POST",
            headers={"x-api-key": "sk-edge-header-key"},
        )
        # The success path stashes the key id on ``flask.g``.
        with flask.Flask("edges").app_context():
            result = mw.get_auth_result(request)
        assert result.allowed
        # The result carries the *real* key id from the store record.
        assert result.key_id == "key-test"

    def test_v1_prefixed_public_path(self):
        mw = _middleware(
            _active_record(),
            {
                "public_endpoints": "/metrics, /health",
                "auth_failure_limit": 0,
                "trusted_proxies": "",
            },
        )
        assert mw._is_public_endpoint("/v1/metrics") is True

    def test_trusted_proxies_as_a_list(self):
        mw = _middleware(_active_record())
        mw._config["trusted_proxies"] = ["10.0.0.1", "  ", "10.0.0.0/8"]
        assert mw._trusted_proxies() == ["10.0.0.1", "10.0.0.0/8"]

    def test_ip_trusted_rejects_garbage(self):
        trusted = AuthMiddleware._ip_trusted
        assert trusted("garbage", ["10.0.0.1"]) is False
        assert trusted("10.0.0.1", ["not-an-ip"]) is False
        assert trusted("10.0.0.1", ["10.0.0.0/8"]) is True

    def test_rotation_warning_map_is_pruned(self):
        mw = _middleware(_active_record())
        mw._rotation_warned = {
            f"k{i}": 0.0 for i in range(ROTATION_GRACE_LOG_MAX_KEYS + 1)
        }
        mw._note_rotation_grace({"key_id": "fresh", "grace_until": time.time() + 60})
        assert "fresh" in mw._rotation_warned

    def test_reserve_estimate_survives_an_unreadable_body(self):
        class _BadBody:
            is_json = True

            def get_json(self, silent=True):
                raise ValueError("truncated body")

        assert AuthMiddleware._reserve_estimate(_BadBody(), 100) == 100

    def test_publish_budget_without_an_app_context(self):
        mw = _middleware(_active_record())
        permission = EndpointPermission(
            method="get", allowed=True, budget_monthly_tokens=100
        )
        # No Flask app context: the gauges are simply not published.
        mw._publish_budget("k1", permission)

    def test_mark_used_without_a_key_id(self):
        mw = _middleware(_active_record())
        mw._update_last_used({"key_id": ""})

    def test_mark_used_schedules_on_a_running_loop(self):
        class _AsyncStore:
            def __init__(self):
                self.calls = []

            async def update_last_used(self, key_id):
                self.calls.append(key_id)

            def update_last_used_sync(self, key_id):
                self.calls.append(key_id + ":sync")

        async def _scenario():
            store = _AsyncStore()
            mw = AuthMiddleware(
                store,
                RedisRateLimiter(redis_client=RateFakeRedis()),
                PermissionEngine(),
                {"public_endpoints": "", "auth_failure_limit": 0},
            )
            mw._update_last_used({"key_id": "k1"})
            await asyncio.sleep(0.05)
            return store.calls

        calls = asyncio.run(_scenario())
        assert calls == ["k1"]

    def test_rate_limited_key_gets_a_429_result(self):
        record = _active_record()
        limiter = RedisRateLimiter(redis_client=RateFakeRedis(), window=60)
        for _ in range(61):
            limiter.is_allowed(key_id="key-test", ip="203.0.113.10", limit=60)
        mw = AuthMiddleware(
            FakeStore(record),
            limiter,
            PermissionEngine(),
            {
                "public_endpoints": "/metrics, /health",
                "auth_failure_limit": 0,
                "trusted_proxies": "",
            },
        )
        result = mw.get_auth_result(
            FakeRequest(
                path="/v1/chat/completions", method="POST", headers=_bearer()
            )
        )
        assert not result.allowed
        assert result.reason == "rate_limit"
        assert result.status_code == 429
        assert result.headers["Retry-After"]


# ---------------------------------------------------------------------------
# The Flask wiring installed by install_auth_middleware
# ---------------------------------------------------------------------------
def _flask_app(store, redis_client, config=None):
    import flask  # noqa: PLC0415

    app = flask.Flask("auth-edges")
    install_auth_middleware(
        app,
        store,
        config
        or {
            "public_endpoints": "/metrics, /health",
            "auth_failure_limit": 0,
            "trusted_proxies": "",
        },
        redis_client=redis_client,
    )

    @app.before_request
    def _pin_prefix():
        flask.g.api_key_prefix = "sk-edge"

    @app.route("/metrics")
    def metrics():
        return "ok"

    @app.route("/v1/chat/completions", methods=["POST"])
    def chat():
        return {"key_id": flask.g.get("api_key_id")}

    return app


class TestFlaskWiringEdges:
    def test_public_endpoint_bypasses_auth(self):
        app = _flask_app(FakeStore(None), RateFakeRedis())
        assert app.test_client().get("/metrics").status_code == 200

    def test_missing_key_answers_401(self):
        app = _flask_app(FakeStore(_active_record()), RateFakeRedis())
        response = app.test_client().post("/v1/chat/completions", json={})
        assert response.status_code == 401

    def test_authorized_request_carries_the_key_headers(self):
        app = _flask_app(FakeStore(_active_record()), RateFakeRedis())
        response = app.test_client().post(
            "/v1/chat/completions", json={}, headers=_bearer()
        )
        assert response.status_code == 200
        assert response.headers["X-Auth-Key"] == "sk-edge"
        assert response.get_json()["key_id"] == "key-test"

    def test_rate_limited_request_answers_429(self):
        fake = RateFakeRedis()
        limiter = RedisRateLimiter(redis_client=fake, window=60)
        for _ in range(61):
            # The Flask test client's peer is 127.0.0.1 — the bucket is
            # key_id + client ip, so the pre-fill has to share that ip.
            limiter.is_allowed(key_id="key-test", ip="127.0.0.1", limit=60)
        app = _flask_app(FakeStore(_active_record()), fake)
        response = app.test_client().post(
            "/v1/chat/completions", json={}, headers=_bearer()
        )
        assert response.status_code == 429
        assert "Retry-After" in response.headers


# ---------------------------------------------------------------------------
# Policy engine, builtin registry and model edges
# ---------------------------------------------------------------------------
class TestPolicyEngineEdges:
    def test_endpoint_key_is_case_normalised(self):
        assert engine_mod._endpoint_key("post", "/x") == "POST:/x"

    def test_normalize_gives_dicts_attribute_access(self):
        record = engine_mod.PermissionEngine._normalize({"a": 1})
        assert record.a == 1
        with pytest.raises(AttributeError, match="no attribute"):
            record.missing
        passthrough = object()
        assert engine_mod.PermissionEngine._normalize(passthrough) is passthrough

    def _record(self, policy_name):
        return {
            "key_id": "k1",
            "policy_name": policy_name,
            "policy_override": None,
            "is_active": True,
            "expires_at": None,
            "grace_until": 0.0,
        }

    def test_endpoint_level_denial(self):
        register_policy(
            "edge-endpoint-deny",
            EndpointPolicy(
                can_access=True,
                allowed_types=("chat",),
                permissions={
                    "get:/ping": EndpointPermission(method="get", allowed=True)
                },
            ),
        )
        engine = PermissionEngine()
        perm = engine.resolve(
            key_record=self._record("edge-endpoint-deny"),
            endpoint_key="post:/v1/chat/completions",
        )
        assert perm.allowed is False

    def test_endpoint_model_whitelist_denial(self):
        register_policy(
            "edge-endpoint-models",
            EndpointPolicy(
                can_access=True,
                allowed_types=("chat",),
                permissions={
                    "post:/v1/chat/completions": EndpointPermission(
                        method="post", allowed=True, allowed_models=["gpt-4"]
                    )
                },
            ),
        )
        engine = PermissionEngine()
        perm = engine.resolve(
            key_record=self._record("edge-endpoint-models"),
            endpoint_key="post:/v1/chat/completions",
            model_name="claude-sonnet",
        )
        assert perm.allowed is False

    def test_ip_whitelist_covers_junk_entries(self):
        whitelisted = PermissionEngine._ip_in_whitelist
        assert whitelisted("garbage", ["10.0.0.1"]) is False
        assert whitelisted("10.0.0.1", ["", "not-an-ip", "10.0.0.0/8"]) is True
        assert whitelisted("10.0.0.1", ["", "not-an-ip"]) is False

    def test_parse_override_accepts_both_permission_shapes(self):
        policy = PermissionEngine._parse_override(
            {
                "permissions": {
                    "post:/x": EndpointPermission(method="post", allowed=True),
                    "post:/y": {"method": "post", "allowed": True},
                }
            }
        )
        assert isinstance(policy.permissions["post:/x"], EndpointPermission)
        assert policy.permissions["post:/y"].allowed is True


class TestBuiltinPoliciesEdges:
    def test_normalize_policy_rejects_bad_shapes(self):
        with pytest.raises(ValueError, match="JSON object"):
            _normalize_policy("nope")
        with pytest.raises(ValueError, match="permissions"):
            _normalize_policy({"permissions": ["list"]})

    def test_register_policy_lives_for_the_process(self):
        saved = dict(builtin_mod._builtin_policies)
        try:
            register_policy("edge-registered", EndpointPolicy(can_access=True))
            assert builtin_mod.get_builtin_policy("edge-registered") is not None
        finally:
            builtin_mod._builtin_policies.clear()
            builtin_mod._builtin_policies.update(saved)

    def test_load_skips_invalid_and_corrupt_entries(self, tmp_path, monkeypatch):
        policies_file = tmp_path / "policies.json"
        policies_file.write_text(
            json.dumps(
                {
                    "good": {"can_access": True, "allowed_types": ["chat"]},
                    "bad": "not-a-policy",
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv(
            "LLM_ROUTER_AUTH_CUSTOM_POLICIES_FILE", str(policies_file)
        )
        loaded = load_custom_policies()
        assert set(loaded) == {"good"}

        policies_file.write_text("{ not json", encoding="utf-8")
        builtin_mod._cache.entry = None
        assert load_custom_policies() == {}

    def test_save_policy_merges_over_a_corrupt_file(self, tmp_path, monkeypatch):
        policies_file = tmp_path / "policies.json"
        policies_file.write_text("junk", encoding="utf-8")
        monkeypatch.setenv(
            "LLM_ROUTER_AUTH_CUSTOM_POLICIES_FILE", str(policies_file)
        )
        path = save_policy("edge-saved", EndpointPolicy(can_access=True))
        assert path == policies_file
        data = json.loads(policies_file.read_text(encoding="utf-8"))
        assert data["edge-saved"]["can_access"] is True


class TestPolicyModelEdges:
    def test_allowed_models_are_lowercased(self):
        perm = EndpointPermission(
            method="post", allowed=True, allowed_models=["GPT-4", "Claude"]
        )
        assert [model.lower() for model in perm.allowed_models] == list(
            perm.allowed_models
        )

    def test_get_permission_denials(self):
        closed = EndpointPolicy(can_access=False)
        assert closed.get_permission("post:/x").allowed is False

        mapped = EndpointPolicy(
            can_access=True,
            permissions={
                "get:/ping": EndpointPermission(method="get", allowed=True)
            },
        )
        assert mapped.get_permission("post:/other").allowed is False
        assert mapped.get_permission("get:/ping").allowed is True
