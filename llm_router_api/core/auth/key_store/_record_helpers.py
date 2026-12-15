"""
Shared helpers for API key record construction across all KeyStore backends.

All KeyStore implementations (Memory, Redis, Vault) use the same
key-prefix algorithm and default field values — this module centralizes them.
"""

from __future__ import annotations

import uuid
import hashlib
import time

from typing import Any, Dict, Optional

# How many leading characters of a key to keep as the human-readable prefix
# shown in listings. 12 covers the full default key prefix "sk-llmr-live".
KEY_PREFIX_VISIBLE_LEN = 12


def gen_key_prefix(key_plain: str) -> str:
    """
    Return the first ``KEY_PREFIX_VISIBLE_LEN`` characters of *key_plain*, or
    the whole string if shorter.

    The length is chosen so the full default key prefix (``sk-llmr-live``)
    is visible to the user.
    """

    if len(key_plain) <= KEY_PREFIX_VISIBLE_LEN:
        return key_plain
    return key_plain[:KEY_PREFIX_VISIBLE_LEN]


def gen_sha256_index(key_plain: str) -> str:
    """
    Return a deterministic O(1) index key: the hex SHA-256 of the plaintext key.

    All key stores keep a ``sha256(plaintext) -> key_id`` index so that a
    lookup finds the single candidate record in O(1) instead of scanning
    every stored key.  The candidate is then verified with ``bcrypt.checkpw``
    (constant-time) — the SHA-256 index is only a *locator*, never a proof of
    authenticity, so it is safe to store alongside the bcrypt hash.
    """

    return hashlib.sha256(key_plain.encode("utf-8")).hexdigest()


def gen_default_key_id() -> str:
    """
    Generate a default key ID with ``key-`` prefix.
    """

    return f"key-{uuid.uuid4().hex[:8]}"


# Default values for fields that are identical across all backends.
DEFAULT_RECORD_FIELDS = {
    "policy_name": "developer",
    "last_used_at": None,
    "is_active": True,
    "rotate_at": None,
}


def build_key_record(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize a raw key record into the standard ApiKeyRecord shape.

    Fills defaults from :data:`DEFAULT_RECORD_FIELDS` where keys are missing,
    and ensures required interface fields are present. Plaintext is *never*
    included — only available at creation time.
    """
    record = dict(raw)  # avoid mutating caller
    for field, default in DEFAULT_RECORD_FIELDS.items():
        if field not in record:
            record[field] = default
    record.setdefault("key_hash", None)
    record.setdefault("key_plain", None)
    record.setdefault("metadata", {})
    record.setdefault("policy_override", None)
    return record


def apply_rate_limit_override(
    record: Dict[str, Any],
    rate_limit: Any,
) -> Dict[str, Any]:
    """
    Return a copy of *record* with the ``rate_limit`` policy override
    set (or cleared when *rate_limit* is ``None``).

    Other ``policy_override`` fields are preserved.  When clearing leaves
    the override empty, it is normalised to ``None``.
    """
    record = dict(record)
    override = dict(record.get("policy_override") or {})
    if rate_limit is None:
        override.pop("rate_limit", None)
        record["policy_override"] = override or None
    else:
        override["rate_limit"] = int(rate_limit)
        record["policy_override"] = override
    return record


def rotation_new_record(
    old: Dict[str, Any],
    *,
    new_id: str,
    key_prefix: str,
    now: float,
    key_hash: Any = None,
    key_index: Any = None,
    key_plain: Any = None,
) -> Dict[str, Any]:
    """
    Build the record of the key a rotation *issues*.

    A successor inherits the policy, the overrides, the expiry and the
    metadata of the key it replaces — it is the same tenant with a new
    secret — and none of its rotation state: a fresh key starts clean,
    rather than being born already retired.

    Parameters
    ----------
    old : Dict[str, Any]
        Record of the key being rotated.
    new_id : str
        Id of the new key.
    key_prefix : str
        Display prefix of the new plaintext.
    now : float
        Creation timestamp.
    key_hash : Any
        Bcrypt hash of the new plaintext, where the store keeps one.
    key_index : Any
        SHA‑256 locator of the new plaintext, where the store keeps one.
    key_plain : Any
        Plaintext, for the store that carries it in the record (Vault).

    Returns
    -------
    Dict[str, Any]
        The new record; *old* is not mutated.
    """
    record = dict(old)
    record.update(
        {
            "key_id": new_id,
            "key_prefix": key_prefix,
            "created_at": now,
            "is_active": True,
            "last_used_at": None,
            # Rotation state belongs to the key being rotated, not to its
            # successor.
            "rotate_at": None,
            "grace_until": None,
            "rotated_to": None,
        }
    )
    if key_hash is not None:
        record["key_hash"] = key_hash
    if key_index is not None:
        record["key_index"] = key_index
    if key_plain is not None:
        record["key_plain"] = key_plain
    else:
        record.pop("key_plain", None)  # never carry the old plaintext forward
    return record


def rotation_retired_record(
    old: Dict[str, Any],
    *,
    new_id: str,
    now: float,
    grace_period: int,
) -> Dict[str, Any]:
    """
    Build the record of the key a rotation *retires*.

    Inactive, dated, and pointing at its successor — but still **findable**:
    the grace window is only a grace window while the old plaintext still
    resolves to a record, because that is the only way the middleware gets to
    read ``grace_until`` and let the old key through until then.  A store that
    drops the lookup index here has rotated the key with no overlap at all,
    which is what all three of them did.

    Parameters
    ----------
    old : Dict[str, Any]
        Record of the key being rotated.
    new_id : str
        Id of the key that replaced it.
    now : float
        Rotation timestamp — this is what ``rotate_at`` is for.
    grace_period : int
        Seconds the old key stays valid.

    Returns
    -------
    Dict[str, Any]
        The retired record; *old* is not mutated.
    """
    record = dict(old)
    record.update(
        {
            "is_active": False,
            "rotate_at": now,
            "grace_until": now + max(0, int(grace_period)),
            "rotated_to": new_id,
        }
    )
    return record


def _record_field(record: Any, name: str, default: Any = None) -> Any:
    """
    Read *name* off a record that may be a dict or a record object.

    The auth layer hands round both shapes — the stored dict and the
    ``ApiKeyRecord`` dataclass — and the rotation rule has to answer the same
    whichever of them it is given.
    """

    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def rotation_grace_open(record: Dict[str, Any], now: Optional[float] = None) -> bool:
    """
    True while a retired key is still inside its rotation grace window.

    The window is what makes a rotation an *overlap* instead of a cutover: the
    old plaintext keeps working until ``grace_until`` so that a client which
    reads the new key from a config management system does not drop requests
    in the gap between the operator rotating and the client adopting.  It is
    only a window while someone can still reach the record to read
    ``grace_until`` off it — which is why :func:`rotation_retired_record`
    leaves the lookup index in place.

    Parameters
    ----------
    record : Any
        Key record — a stored dict or an ``ApiKeyRecord``; only ``is_active``
        and ``grace_until`` are read.
    now : Optional[float]
        Comparison timestamp, for tests.

    Returns
    -------
    bool
        ``True`` when the record is active, or retired with ``grace_until``
        still in the future.
    """

    if _record_field(record, "is_active", True):
        return True
    grace = _record_field(record, "grace_until")
    if not grace:
        return False
    try:
        return float(grace) > (time.time() if now is None else float(now))
    except (TypeError, ValueError):
        return False
