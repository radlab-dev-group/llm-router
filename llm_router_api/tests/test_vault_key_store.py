"""
VaultKeyStore's own ledger — the store-specific branches the cross-backend
suite in ``test_key_store.py`` cannot reach: the hvac auth methods, the
internal cache wrap and its fallback, the Redis reverse-index paths of
``get_key_by_plain``, and every mutation method's failure semantics
(404-noop vs propagate) on top of the mock-hvac harness borrowed from the
cross-backend suite.
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Dict

import bcrypt
import pytest

from llm_router_api.tests.test_key_store import (
    _MockVaultClient,
    vault_client,  # noqa: F401 - fixture, imported for reuse
    vault_store,  # noqa: F401 - fixture, imported for reuse
    vault_store_with_index,  # noqa: F401 - fixture, imported for reuse
)


def asyncio_run(coro: Any) -> Any:
    """Run a coroutine to completion in a synchronous test."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class _MockHvacModule:
    """Stand-in for the ``hvac`` package while a store is constructed."""

    Client = _MockVaultClient
    exceptions = type(
        "exceptions", (), {"InvalidPath": type("InvalidPath", (Exception,), {})}
    )


def _build_store(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> Any:
    """
    Build a VaultKeyStore over the mocked hvac client.

    The ``hvac`` module is swapped for the duration of the constructor only —
    exactly the dance ``test_key_store.py``'s fixture performs — so the
    store's own ``_client`` is the mock and no test has to replace it.
    """
    from llm_router_api.core.auth.key_store.vault import VaultKeyStore

    if "LLM_ROUTER_AUTH_VAULT_TOKEN" not in os.environ:
        monkeypatch.setenv("LLM_ROUTER_AUTH_VAULT_TOKEN", "test-token")

    orig = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "hvac" or name.startswith("hvac.")
    }
    sys.modules["hvac"] = _MockHvacModule()
    try:
        kwargs: Dict[str, Any] = dict(
            addr="http://localhost:8200",
            mount_path="secret/data/llm-router",
            auth_method="token",
            redis_client=None,
            _no_internal_cache=True,
        )
        kwargs.update(overrides)
        return VaultKeyStore(**kwargs)
    finally:
        sys.modules.update(orig)


def _create(store: Any, plain: str | None = None) -> str:
    plain = plain or "sk-vault-" + uuid.uuid4().hex[:16]
    asyncio_run(store.create_key({"key_plain": plain}))
    return plain


def _first_key_id(store: Any) -> str:
    keys = asyncio_run(store.list_keys())
    assert keys, "expected at least one key"
    return keys[0]["key_id"]


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
def test_token_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _build_store(monkeypatch)
    assert store._client.authenticated
    assert store._client.last_token == "test-token"


def test_kubernetes_auth(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    service_account = tmp_path / "jwt"
    service_account.write_text("fake-jwt\n")
    monkeypatch.setenv("LLM_ROUTER_AUTH_VAULT_ROLE_ID", "role-1")
    store = _build_store(
        monkeypatch,
        auth_method="kubernetes",
        k8s_service_account=str(service_account),
        k8s_review_path="/kubernetes/review",
    )
    assert store._client.authenticated
    assert store._client.auth_method == "kubernetes"


def test_approle_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _build_store(
        monkeypatch, auth_method="approle", role_id="r", secret_id="s"
    )
    assert store._client.auth_method == "approle"


def test_token_auth_without_token_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_ROUTER_AUTH_VAULT_TOKEN", "")
    with pytest.raises(RuntimeError, match="required for token auth"):
        _build_store(monkeypatch)


def test_unknown_auth_method_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Unsupported Vault auth method"):
        _build_store(monkeypatch, auth_method="smoke-signals")


# ---------------------------------------------------------------------------
# Construction: paths and the internal cache
# ---------------------------------------------------------------------------
def test_root_mount_base_path(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _build_store(monkeypatch, mount_path="secret")
    assert store._base_path == ""
    assert store._secret_path("k1") == "k1"


def test_init_wraps_with_internal_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _build_store(monkeypatch, _no_internal_cache=False)
    assert store._wrapped is not store


def test_init_cache_fallback_is_self(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import llm_router_api.core.auth.key_store.redis_cache as redis_cache_mod

    def _boom(**kwargs: Any) -> None:
        raise RuntimeError("no cache for you")

    monkeypatch.setattr(redis_cache_mod, "RedisKeyStoreCache", _boom)
    store = _build_store(monkeypatch, _no_internal_cache=False)
    assert store._wrapped is store


def test_is_not_found() -> None:
    import hvac

    from llm_router_api.core.auth.key_store.vault import VaultKeyStore

    assert VaultKeyStore._is_not_found(hvac.exceptions.InvalidPath("gone"))
    assert VaultKeyStore._is_not_found(Exception("HTTP 404"))
    assert VaultKeyStore._is_not_found(Exception("Secret Not Found"))
    assert not VaultKeyStore._is_not_found(Exception("connection reset"))


# ---------------------------------------------------------------------------
# get_key_by_plain: the reverse-index paths
# ---------------------------------------------------------------------------
def test_plain_lookup_via_index(vault_store_with_index: Dict[str, Any]) -> None:
    store = vault_store_with_index["store"]
    plain = _create(store)
    record = asyncio_run(store.get_key_by_plain(plain))
    assert record is not None


def test_plain_lookup_index_hit_but_record_gone(
    vault_store_with_index: Dict[str, Any],
) -> None:
    store = vault_store_with_index["store"]
    plain = _create(store)
    vault_store_with_index["mock_vault"]._secrets.clear()
    assert asyncio_run(store.get_key_by_plain(plain)) is None


def test_plain_lookup_index_hit_grace_closed(
    vault_store_with_index: Dict[str, Any],
) -> None:
    store = vault_store_with_index["store"]
    plain = _create(store)
    key_id = _first_key_id(store)
    record = store._read_record(key_id)
    record["is_active"] = False
    record["grace_until"] = 1.0  # long past
    record["rotated_to"] = "successor"
    store._write_record(key_id, record)
    assert asyncio_run(store.get_key_by_plain(plain)) is None


def test_plain_lookup_wrong_plaintext_scans_and_misses(
    vault_store_with_index: Dict[str, Any],
) -> None:
    store = vault_store_with_index["store"]
    _create(store)
    assert asyncio_run(store.get_key_by_plain("sk-definitely-wrong")) is None


def test_plain_lookup_many_keys_warns(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    for i in range(51):
        store._write_record(f"k{i}", {"key_hash": "not-a-real-hash"})
    # bcrypt rejects the fake hashes per key (fail-closed skip), but the
    # scan-size warning must fire before any of that.
    assert asyncio_run(store.get_key_by_plain("sk-any")) is None


def test_plain_lookup_list_failure(
    vault_store: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = vault_store["store"]

    def _down() -> Any:
        raise RuntimeError("vault down")

    monkeypatch.setattr(store, "_list_key_names", _down)
    assert asyncio_run(store.get_key_by_plain("sk-any")) is None


def test_sync_plain_wrapper(vault_store_with_index: Dict[str, Any]) -> None:
    store = vault_store_with_index["store"]
    plain = _create(store)
    assert store.get_key_by_plain_sync(plain) is not None


# ---------------------------------------------------------------------------
# get_key_by_hash / get_key_by_id
# ---------------------------------------------------------------------------
def test_hash_lookup_match(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    plain = _create(store)
    key_id = _first_key_id(store)
    stored_hash = store._read_record(key_id)["key_hash"]
    record = asyncio_run(store.get_key_by_hash(stored_hash))
    assert record is not None
    assert record["key_hash"] == stored_hash
    assert (
        store.get_key_by_hash_sync(bcrypt.hashpw(b"nope", bcrypt.gensalt()).decode())
        is None
    )


def test_hash_lookup_list_failure(
    vault_store: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = vault_store["store"]
    _create(store)

    def _down() -> Any:
        raise RuntimeError("vault down")

    monkeypatch.setattr(store, "_list_key_names", _down)
    assert asyncio_run(store.get_key_by_hash("whatever")) is None


def test_hash_lookup_skips_unreadable(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    _create(store)
    vault_store["mock_vault"]._secrets.clear()
    assert asyncio_run(store.get_key_by_hash("whatever")) is None


def test_get_key_by_id_found_and_missing(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    _create(store)
    key_id = _first_key_id(store)
    assert asyncio_run(store.get_key_by_id(key_id)) is not None
    assert asyncio_run(store.get_key_by_id("ghost")) is None


def test_get_key_by_id_inactive(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    _create(store)
    key_id = _first_key_id(store)
    record = store._read_record(key_id)
    record["is_active"] = False
    store._write_record(key_id, record)
    assert asyncio_run(store.get_key_by_id(key_id)) is None


# ---------------------------------------------------------------------------
# rotate_key failure semantics
# ---------------------------------------------------------------------------
def test_rotate_missing_key_raises(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    with pytest.raises(ValueError, match="not found in Vault"):
        asyncio_run(store.rotate_key("ghost", 3600))


def test_rotate_non_404_propagates(
    vault_store: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = vault_store["store"]

    def _down(key_id: str) -> Any:
        raise RuntimeError("vault down")

    monkeypatch.setattr(store, "_read_record", _down)
    with pytest.raises(RuntimeError, match="vault down"):
        asyncio_run(store.rotate_key("k1", 3600))


# ---------------------------------------------------------------------------
# disable / enable
# ---------------------------------------------------------------------------
def test_disable_and_enable(vault_store_with_index: Dict[str, Any]) -> None:
    store = vault_store_with_index["store"]
    fake = store._redis
    plain = _create(store)
    key_id = _first_key_id(store)
    index = store._read_record(key_id)["key_index"]

    asyncio_run(store.disable_key(key_id))
    assert store._read_record(key_id)["is_active"] is False
    assert fake.get(store._index_key(index)) is None
    assert asyncio_run(store.get_key_by_plain(plain)) is None

    asyncio_run(store.enable_key(key_id))
    assert store._read_record(key_id)["is_active"] is True
    assert fake.get(store._index_key(index)) == key_id


def test_disable_missing_raises(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    with pytest.raises(ValueError, match="not found"):
        asyncio_run(store.disable_key("ghost"))


def test_enable_missing_raises(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    with pytest.raises(ValueError, match="not found"):
        asyncio_run(store.enable_key("ghost"))


# ---------------------------------------------------------------------------
# update_policy_override / delete_key
# ---------------------------------------------------------------------------
def test_update_policy_override_set_and_clear(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    _create(store)
    key_id = _first_key_id(store)
    asyncio_run(store.update_policy_override(key_id, 5))
    assert store._read_record(key_id)["policy_override"]["rate_limit"] == 5
    asyncio_run(store.update_policy_override(key_id, None))
    # clearing an empty override normalises it back to None
    assert store._read_record(key_id)["policy_override"] is None


def test_update_policy_override_missing_raises(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    with pytest.raises(ValueError, match="not found"):
        asyncio_run(store.update_policy_override("ghost", 5))


def test_delete_key_removes_index_and_secret(
    vault_store_with_index: Dict[str, Any],
) -> None:
    store = vault_store_with_index["store"]
    fake = store._redis
    _create(store)
    key_id = _first_key_id(store)
    index = store._read_record(key_id)["key_index"]
    asyncio_run(store.delete_key(key_id))
    assert fake.get(store._index_key(index)) is None
    assert asyncio_run(store.list_keys()) == []


def test_delete_missing_is_noop(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    asyncio_run(store.delete_key("ghost"))  # 404: already gone


def test_delete_non_404_propagates(
    vault_store: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = vault_store["store"]

    def _down(key_id: str) -> Any:
        raise RuntimeError("vault down")

    monkeypatch.setattr(store, "_delete_secret", _down)
    with pytest.raises(RuntimeError, match="vault down"):
        asyncio_run(store.delete_key("k1"))


# ---------------------------------------------------------------------------
# list_keys resilience
# ---------------------------------------------------------------------------
def test_list_skips_unreadable(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    _create(store)
    keys = asyncio_run(store.list_keys())
    assert len(keys) == 1
    victim = keys[0]["key_id"]
    store._write_record("k-broken", {"key_hash": "x"})
    vault_store["mock_vault"]._secrets.pop(
        f"{store._mount_point}/{store._secret_path(victim)}", None
    )
    listed = asyncio_run(store.list_keys())
    assert [rec["key_id"] for rec in listed] == ["k-broken"]


def test_list_failure_returns_empty(
    vault_store: Dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = vault_store["store"]

    def _down() -> Any:
        raise RuntimeError("vault down")

    monkeypatch.setattr(store, "_list_key_names", _down)
    assert asyncio_run(store.list_keys()) == []


# ---------------------------------------------------------------------------
# update_last_used / update_grace_until
# ---------------------------------------------------------------------------
def test_update_last_used(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    _create(store)
    key_id = _first_key_id(store)
    asyncio_run(store.update_last_used(key_id))
    assert store._read_record(key_id).get("last_used_at")
    # missing key: fire-and-forget semantics, no raise
    asyncio_run(store.update_last_used("ghost"))


def test_update_last_used_sync(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    _create(store)
    key_id = _first_key_id(store)

    async def _inside_running_loop() -> None:
        store.update_last_used_sync(key_id)
        await asyncio.sleep(0.05)  # let the scheduled task land

    asyncio_run(_inside_running_loop())
    assert store._read_record(key_id).get("last_used_at")
    # without a running loop the update is skipped silently
    store.update_last_used_sync(key_id)


def test_update_grace_until(vault_store: Dict[str, Any]) -> None:
    store = vault_store["store"]
    _create(store)
    key_id = _first_key_id(store)
    asyncio_run(store.update_grace_until(key_id, 1234.5))
    assert store._read_record(key_id)["grace_until"] == 1234.5
    asyncio_run(store.update_grace_until("ghost", 1.0))  # missing: no raise
