"""
Redis key store — stores API keys directly in Redis.

Uses a Redis **string** (JSON-serialized) per key
under ``secret:llm-router:api-keys:<key_id>``.
Suitable for deployments without HashiCorp Vault.
"""

from __future__ import annotations

import json
import time
import uuid
import redis
import bcrypt

from typing import Any, Dict, List, Optional

from llm_router_api.base.constants import LLM_ROUTER_AUTH_REDIS_PROTOCOL
from llm_router_api.core.auth.key_generator import bcrypt_password
from llm_router_api.core.auth.key_store.interface import KeyStoreInterface
from llm_router_api.core.auth.key_store._record_helpers import (
    apply_rate_limit_override,
    gen_key_prefix,
    gen_sha256_index,
    rotation_grace_open,
    rotation_new_record,
    rotation_retired_record,
)

_DEFAULT_REDIS_PREFIX = "secret:llm-router:api-keys"


class RedisKeyStore(KeyStoreInterface):
    """
    Store API keys in Redis.
    """

    def __init__(
        self,
        redis_client: Optional[redis.Redis] = None,
        redis_host: Optional[str] = None,
        redis_port: int = 6379,
        redis_db: int = 0,
        redis_password: Optional[str] = None,
        redis_protocol: int = LLM_ROUTER_AUTH_REDIS_PROTOCOL,
        prefix: str = _DEFAULT_REDIS_PREFIX,
    ) -> None:
        if redis_client is not None:
            self._redis = redis_client
        else:
            self._redis = redis.Redis(
                host=redis_host or "127.0.0.1",
                port=redis_port,
                db=redis_db,
                decode_responses=True,
                password=redis_password,
                protocol=redis_protocol,
            )
        self._prefix = prefix

    def _key(self, key_id: str) -> str:
        return f"{self._prefix}:{key_id}"

    def _index_key(self, key_index: str) -> str:
        """
        Reverse-index key: ``sha256(plaintext) -> key_id`` for O(1) lookup.
        """
        return f"{self._prefix}:index:{key_index}"

    def _read_record(self, key_id: str) -> Optional[Dict[str, Any]]:
        """
        Raw record for *key_id*, with no ``is_active`` filtering.

        :meth:`get_key_by_id` answers with live keys only, which is what a
        listing or an admin read wants — but a plaintext lookup also has to
        see a key that was just retired, because only then does the caller get
        to read ``grace_until`` and honour the rotation window.

        Parameters
        ----------
        key_id : str
            Id of the key.

        Returns
        -------
        Optional[Dict[str, Any]]
            The stored record, or ``None`` when absent or not a JSON object.
        """

        raw = self._redis.get(self._key(key_id))
        if not raw:
            return None
        try:
            record = json.loads(raw)
        except (TypeError, ValueError):
            return None  # corrupt value — treated like a missing key
        return record if isinstance(record, dict) else None

    # -- sync wrappers (inherit _run_async from base class) ---------------
    def get_key_by_hash_sync(self, key_hash: str) -> Optional[Dict[str, Any]]:
        return self._run_async(self.get_key_by_hash(key_hash))

    async def get_key_by_plain(self, key_plain: str) -> Optional[Dict[str, Any]]:
        """
        Look up a key record by its plaintext key.

        O(1) via the SHA-256 reverse index, verified with a single
        constant-time ``bcrypt.checkpw``.  Falls back to a SCAN (bcrypt) for
        legacy keys created before the index existed.
        """

        key_index = gen_sha256_index(key_plain)
        raw_id = self._redis.get(self._index_key(key_index))
        if raw_id:
            key_id = str(raw_id)
            record = self._read_record(key_id)
            if record is not None and rotation_grace_open(record):
                stored_hash = record.get("key_hash")
                if stored_hash and bcrypt.checkpw(
                    bcrypt_password(key_plain), stored_hash.encode()
                ):
                    return record
            return None

        # Legacy fallback: no index entry — scan (constant-time bcrypt).
        cursor = 0
        while True:
            cursor, keys = self._redis.scan(
                cursor, match=f"{self._prefix}:*", count=100
            )
            for key_name in keys:
                if ":index:" in key_name:
                    continue
                raw = self._redis.get(key_name)
                if raw:
                    try:
                        record = json.loads(raw)
                    except (TypeError, ValueError):
                        continue  # corrupt/non-JSON value — skip
                    if not isinstance(record, dict):
                        continue
                    if not rotation_grace_open(record):
                        continue
                    stored_hash = record.get("key_hash")
                    if stored_hash and bcrypt.checkpw(
                        bcrypt_password(key_plain), stored_hash.encode()
                    ):
                        return record
            if cursor == 0:
                break
        return None

    def get_key_by_plain_sync(self, key_plain: str) -> Optional[Dict[str, Any]]:
        """
        Run the async get_key_by_plain coroutine on the event loop.
        """

        return self._run_async(self.get_key_by_plain(key_plain))

    async def get_key_by_hash(self, key_hash: str) -> Optional[Dict[str, Any]]:
        # Scan all keys looking for a matching hash (skip reverse-index keys)
        cursor = 0
        while True:
            cursor, keys = self._redis.scan(
                cursor, match=f"{self._prefix}:*", count=100
            )
            for key in keys:
                if ":index:" in key:
                    continue
                raw = self._redis.get(key)
                if raw:
                    record: Dict[str, Any] = json.loads(raw)
                    if record.get("key_hash") == key_hash and record.get(
                        "is_active"
                    ):
                        return record
            if cursor == 0:
                break
        return None

    async def get_key_by_id(self, key_id: str) -> Optional[Dict[str, Any]]:
        raw = self._redis.get(self._key(key_id))
        if not raw:
            return None
        record: Dict[str, Any] = json.loads(raw)
        if not record.get("is_active"):
            return None
        return record

    async def create_key(self, record: Dict[str, Any]) -> str:
        record = dict(record)  # prevent mutating caller's dict
        key_plain: str = record.pop("key_plain")
        key_hash = bcrypt.hashpw(
            bcrypt_password(key_plain), bcrypt.gensalt()
        ).decode()
        key_index = gen_sha256_index(key_plain)

        key_id = record.get("key_id", f"key-{uuid.uuid4().hex[:8]}")
        now = time.time()
        api_record = {
            "key_id": key_id,
            "key_hash": key_hash,
            "key_index": key_index,
            "key_prefix": gen_key_prefix(key_plain),
            "policy_name": record.get("policy_name", "developer"),
            "policy_override": record.get("policy_override"),
            "created_at": now,
            "expires_at": record.get("expires_at"),
            "last_used_at": None,
            "is_active": True,
            "rotate_at": None,
            "grace_until": None,
            "metadata": record.get("metadata", {}),
        }
        self._redis.set(self._key(key_id), json.dumps(api_record))
        self._redis.set(self._index_key(key_index), key_id)
        return key_plain

    async def rotate_key(self, key_id: str, grace_period: int) -> str:
        old_raw = self._redis.get(self._key(key_id))
        if not old_raw:
            raise ValueError(f"Key {key_id} not found")

        old = json.loads(old_raw)
        new_plain = f"{old['key_prefix']}{uuid.uuid4().hex[:40]}"
        new_hash = bcrypt.hashpw(
            bcrypt_password(new_plain), bcrypt.gensalt()
        ).decode()
        new_index = gen_sha256_index(new_plain)
        new_id = f"{key_id}-rotated-{int(time.time())}"
        now = time.time()

        new_record = rotation_new_record(
            old,
            new_id=new_id,
            key_prefix=gen_key_prefix(new_plain),
            now=now,
            key_hash=new_hash,
            key_index=new_index,
        )
        self._redis.set(self._key(new_id), json.dumps(new_record))
        self._redis.set(self._index_key(new_index), new_id)

        # Retire the old key and keep its index: the grace window is only a
        # window while the old plaintext still resolves to a record — the
        # middleware reads ``grace_until`` off exactly that record.  The old
        # key answers 401 ``key_rotated`` once the window closes, which is the
        # point at which its plaintext stops working.
        retired = rotation_retired_record(
            old, new_id=new_id, now=now, grace_period=grace_period
        )
        self._redis.set(self._key(key_id), json.dumps(retired))

        return new_plain

    async def disable_key(self, key_id: str) -> None:
        """
        Deactivate a key by setting is_active=False.
        """

        raw = self._redis.get(self._key(key_id))
        if not raw:
            raise ValueError(f"Key {key_id} not found")
        record = json.loads(raw)
        record["is_active"] = False
        self._redis.set(self._key(key_id), json.dumps(record))

    async def enable_key(self, key_id: str) -> None:
        """
        Re-activate a previously deactivated key.
        """

        raw = self._redis.get(self._key(key_id))
        if not raw:
            raise ValueError(f"Key {key_id} not found")
        record = json.loads(raw)
        record["is_active"] = True
        self._redis.set(self._key(key_id), json.dumps(record))

    async def update_policy_override(
        self, key_id: str, rate_limit: Optional[int]
    ) -> None:
        """
        Set or clear the ``rate_limit`` policy override (see interface).
        """
        raw = self._redis.get(self._key(key_id))
        if not raw:
            raise ValueError(f"Key {key_id} not found")
        record = apply_rate_limit_override(json.loads(raw), rate_limit)
        self._redis.set(self._key(key_id), json.dumps(record))

    async def delete_key(self, key_id: str) -> None:
        raw = self._redis.get(self._key(key_id))
        if raw:
            old_index = json.loads(raw).get("key_index")
            if old_index:
                self._redis.delete(self._index_key(old_index))
        self._redis.delete(self._key(key_id))

    async def list_keys(self) -> List[Dict[str, Any]]:
        result = []
        cursor = 0
        while True:
            cursor, keys = self._redis.scan(
                cursor, match=f"{self._prefix}:*", count=100
            )
            for key in keys:
                if ":index:" in key:  # skip the sha256 reverse-index entries
                    continue
                raw = self._redis.get(key)
                if raw:
                    record = json.loads(raw)
                    result.append(
                        {
                            "key_id": record["key_id"],
                            "key_prefix": record["key_prefix"],
                            "policy_name": record["policy_name"],
                            "is_active": record["is_active"],
                            "created_at": record["created_at"],
                            "expires_at": record.get("expires_at"),
                            # A listing is where an operator reads the rotation
                            # state, so it has to carry it.
                            "rotate_at": record.get("rotate_at"),
                            "grace_until": record.get("grace_until"),
                            "rotated_to": record.get("rotated_to"),
                        }
                    )
            if cursor == 0:
                break
        return result

    async def update_last_used(self, key_id: str) -> None:
        """
        Update last_used_at for a key.
        """

        raw: Any = self._redis.get(self._key(key_id))
        if not raw:
            return
        record = json.loads(raw)
        record["last_used_at"] = time.time()
        self._redis.set(self._key(key_id), json.dumps(record))

    def update_last_used_sync(self, key_id: str) -> None:
        """
        Sync version of :meth:`update_last_used`.
        """

        return self._run_async(self.update_last_used(key_id))
