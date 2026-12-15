"""
Redis-backed cache layer for any :class:`KeyStoreInterface`.

Reduces latency by serving lookups from Redis instead of going to the
backend (Vault, disk, …) on every request.
"""

from __future__ import annotations

import json
import redis
import secrets
import asyncio

from typing import Any, Coroutine, Dict, List, Optional, TypeVar

from llm_router_api.core.auth.key_store.interface import KeyStoreInterface

_R = TypeVar("_R")


class RedisKeyStoreCache(KeyStoreInterface):
    """
    Thin cache wrapping any key store backend.
    """

    # -- cache key templates ----------------------------------------------------
    _HASH_KEY = "auth:key:hash:{hash}"
    _ID_KEY = "auth:key:id:{key_id}"
    _POLICY_KEY = "auth:policy:{policy_name}"

    def __init__(
        self,
        backend: KeyStoreInterface,
        redis_client: Optional[redis.Redis] = None,
        ttl: int = 300,
        jitter: int = 60,
    ) -> None:
        self._backend = backend
        self._redis = redis_client
        self._ttl = ttl
        self._jitter = jitter

    # -- forwarding helpers -----------------------------------------------------
    def _cache_key_for_hash(self, key_hash: str) -> str:
        return self._HASH_KEY.format(hash=key_hash)

    def _cache_key_for_id(self, key_id: str) -> str:
        return self._ID_KEY.format(key_id=key_id)

    def _set_with_jitter(self, key: str, value: str) -> None:
        if self._redis is None:
            return
        ttl = self._ttl + secrets.randbelow(self._jitter + 1)
        self._redis.set(key, value, ex=ttl)

    def _invalidate(self, key_id: str, key_hash: str) -> None:
        if self._redis is None:
            return
        self._redis.delete(self._cache_key_for_id(key_id))
        self._redis.delete(self._cache_key_for_hash(key_hash))

    @staticmethod
    def _record_to_dict(record: Dict[str, Any]) -> str:
        """
        Serialize record to JSON string for Redis storage.
        """

        # Convert sets/tuples to lists for JSON compatibility
        serializable = {}
        for k, v in record.items():
            if isinstance(v, (set, frozenset)):
                serializable[k] = list(v)
            else:
                serializable[k] = v
        return json.dumps(serializable)

    # -- sync helpers ----------------------------------------------
    @staticmethod
    def _run_async(coro: Coroutine[Any, Any, _R]) -> _R:
        """
        Run an async coroutine from a synchronous context.
        """

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop:
            return asyncio.run_coroutine_threadsafe(coro, loop).result()
        return asyncio.run(coro)

    def get_key_by_hash_sync(self, key_hash: str) -> Optional[Dict[str, Any]]:
        return self._run_async(self.get_key_by_hash(key_hash))

    # -- KeyStoreInterface ------------------------------------------------------
    async def get_key_by_hash(self, key_hash: str) -> Optional[Dict[str, Any]]:
        cache_key = self._cache_key_for_hash(key_hash)

        if self._redis is not None:
            raw = self._redis.get(cache_key)
            if raw is not None:
                cached: Dict[str, Any] = json.loads(raw)
                return cached

        record = await self._backend.get_key_by_hash(key_hash)
        if record and self._redis is not None:
            self._set_with_jitter(cache_key, self._record_to_dict(record))
        return record

    async def get_key_by_id(self, key_id: str) -> Optional[Dict[str, Any]]:
        cache_key = self._cache_key_for_id(key_id)

        if self._redis is not None:
            raw = self._redis.get(cache_key)
            if raw is not None:
                cached: Dict[str, Any] = json.loads(raw)
                return cached

        record = await self._backend.get_key_by_id(key_id)
        if record and self._redis is not None:
            self._set_with_jitter(cache_key, self._record_to_dict(record))
        return record

    async def create_key(self, record: Dict[str, Any]) -> str:
        result = await self._backend.create_key(record)
        # Invalidate caches after write
        if "key_id" in record:
            self._invalidate(record["key_id"], record.get("key_hash", ""))
        return result

    async def rotate_key(self, key_id: str, grace_period: int) -> str:
        old = await self.get_key_by_id(key_id)
        result = await self._backend.rotate_key(key_id, grace_period)
        # Invalidate old key caches
        if old:
            self._invalidate(old["key_id"], old.get("key_hash", ""))
        return result

    async def delete_key(self, key_id: str) -> None:
        old = await self.get_key_by_id(key_id)
        await self._backend.delete_key(key_id)
        if old:
            self._invalidate(key_id, old.get("key_hash", ""))

    async def list_keys(self) -> List[Dict[str, Any]]:
        return await self._backend.list_keys()

    async def disable_key(self, key_id: str) -> None:
        """
        Deactivate a key — forwards to backend and invalidates cache.
        """

        old = await self.get_key_by_id(key_id)
        await self._backend.disable_key(key_id)
        if old:
            self._invalidate(key_id, old.get("key_hash", ""))

    async def enable_key(self, key_id: str) -> None:
        """
        Re-activate a key — forwards to backend and invalidates cache.
        """

        old = await self.get_key_by_id(key_id)
        await self._backend.enable_key(key_id)
        if old:
            self._invalidate(key_id, old.get("key_hash", ""))

    # -- plaintext lookup (bypasses cache since salts are random) -------------
    async def update_policy_override(
        self, key_id: str, rate_limit: Optional[int]
    ) -> None:
        """
        Set or clear the ``rate_limit`` policy override — forwards to backend
        and invalidates the cached record.
        """

        old = await self._backend.get_key_by_id(key_id) or {}
        await self._backend.update_policy_override(key_id, rate_limit)
        if old:
            self._invalidate(key_id, old.get("key_hash", ""))

    async def get_key_by_plain(self, key_plain: str) -> Optional[Dict[str, Any]]:
        """
        Delegate plaintext lookup to backend — cannot be cached (random bcrypt salts).
        """
        return await self._backend.get_key_by_plain(key_plain)

    def get_key_by_plain_sync(self, key_plain: str) -> Optional[Dict[str, Any]]:
        """
        Sync version of :meth:`get_key_by_plain`.
        """

        return self._run_async(self.get_key_by_plain(key_plain))
