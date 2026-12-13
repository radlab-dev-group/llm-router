"""
Unit tests for ``llm_router_api.core.auth.key_store._record_helpers``.

Covers the pure helper functions: key prefix generation, SHA-256 index,
default key id generation, record building, rate-limit override application
and the two records a rotation writes.  No external services required.
"""

from __future__ import annotations

import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

import re  # noqa: E402

from llm_router_api.core.auth.key_store._record_helpers import (  # noqa: E402
    DEFAULT_RECORD_FIELDS,
    apply_rate_limit_override,
    build_key_record,
    gen_default_key_id,
    gen_key_prefix,
    gen_sha256_index,
    rotation_grace_open,
    rotation_new_record,
    rotation_retired_record,
)


class TestGenKeyPrefix:
    def test_short_key_returned_as_is(self):
        assert gen_key_prefix("sk-123") == "sk-123"

    def test_long_key_truncated_to_12(self):
        key = "sk-llmr-live-abcdef123456"
        assert gen_key_prefix(key) == key[:12]
        assert len(gen_key_prefix(key)) == 12

    def test_default_prefix_fully_visible(self):
        # 12 chars covers the full default prefix "sk-llmr-live"
        assert gen_key_prefix("sk-llmr-live") == "sk-llmr-live"


class TestGenSha256Index:
    def test_deterministic(self):
        assert gen_sha256_index("sk-abc") == gen_sha256_index("sk-abc")

    def test_is_64_hex_chars(self):
        digest = gen_sha256_index("sk-abc")
        assert re.fullmatch(r"[0-9a-f]{64}", digest) is not None

    def test_different_keys_different_digests(self):
        assert gen_sha256_index("sk-1") != gen_sha256_index("sk-2")


class TestGenDefaultKeyId:
    def test_format(self):
        key_id = gen_default_key_id()
        assert key_id.startswith("key-")
        assert re.fullmatch(r"key-[0-9a-f]{8}", key_id) is not None

    def test_unique(self):
        assert gen_default_key_id() != gen_default_key_id()


class TestBuildKeyRecord:
    def test_defaults_filled(self):
        record = build_key_record({"key_id": "k1"})
        assert record["policy_name"] == "developer"
        assert record["last_used_at"] is None
        assert record["is_active"] is True
        assert record["rotate_at"] is None
        assert record["key_hash"] is None
        assert record["key_plain"] is None
        assert record["metadata"] == {}
        assert record["policy_override"] is None

    def test_explicit_values_preserved(self):
        raw = {
            "key_id": "k1",
            "policy_name": "pro",
            "is_active": False,
            "metadata": {"note": "x"},
            "policy_override": {"rate_limit": 10},
        }
        record = build_key_record(raw)
        assert record["policy_name"] == "pro"
        assert record["is_active"] is False
        assert record["metadata"] == {"note": "x"}
        assert record["policy_override"] == {"rate_limit": 10}

    def test_input_not_mutated(self):
        raw = {"key_id": "k1"}
        build_key_record(raw)
        assert raw == {"key_id": "k1"}

    def test_default_fields_constant(self):
        assert DEFAULT_RECORD_FIELDS["policy_name"] == "developer"
        assert DEFAULT_RECORD_FIELDS["is_active"] is True


class TestApplyRateLimitOverride:
    def test_set_rate_limit(self):
        record = apply_rate_limit_override({"key_id": "k1"}, 50)
        assert record["policy_override"] == {"rate_limit": 50}

    def test_rate_limit_coerced_to_int(self):
        record = apply_rate_limit_override({}, "100")
        assert record["policy_override"]["rate_limit"] == 100
        assert isinstance(record["policy_override"]["rate_limit"], int)

    def test_preserves_other_override_fields(self):
        base = {"policy_override": {"model_whitelist": ["m1"]}}
        record = apply_rate_limit_override(base, 5)
        assert record["policy_override"] == {
            "model_whitelist": ["m1"],
            "rate_limit": 5,
        }

    def test_none_clears_rate_limit(self):
        base = {"policy_override": {"rate_limit": 5}}
        record = apply_rate_limit_override(base, None)
        assert record["policy_override"] is None

    def test_none_preserves_other_fields(self):
        base = {"policy_override": {"rate_limit": 5, "model_whitelist": ["m"]}}
        record = apply_rate_limit_override(base, None)
        assert record["policy_override"] == {"model_whitelist": ["m"]}

    def test_input_not_mutated(self):
        base = {"policy_override": {"rate_limit": 5}}
        apply_rate_limit_override(base, 10)
        assert base == {"policy_override": {"rate_limit": 5}}


def _old_key(**overrides) -> dict:
    record = {
        "key_id": "key-old",
        "key_hash": "$2b$12$old",
        "key_index": "idx-old",
        "key_prefix": "sk-llmr-live",
        "policy_name": "pro",
        "policy_override": {"rate_limit": 5},
        "created_at": 1000.0,
        "expires_at": None,
        "last_used_at": 1500.0,
        "is_active": True,
        "rotate_at": None,
        "grace_until": None,
        "rotated_to": None,
        "metadata": {"tenant": "acme"},
    }
    record.update(overrides)
    return record


class TestRotationNewRecord:
    """
    rotation_new_record: the successor is the same tenant, cleanly dated.
    """

    def test_inherits_the_old_key_state(self):
        record = rotation_new_record(
            _old_key(), new_id="key-new", key_prefix="sk-llmr-live", now=2000.0
        )
        assert record["key_id"] == "key-new"
        assert record["key_prefix"] == "sk-llmr-live"
        assert record["created_at"] == 2000.0
        assert record["is_active"] is True
        assert record["policy_name"] == "pro"
        assert record["policy_override"] == {"rate_limit": 5}
        assert record["metadata"] == {"tenant": "acme"}
        assert record["expires_at"] is None

    def test_starts_with_clean_rotation_state(self):
        """A fresh key is not born already retired."""
        record = rotation_new_record(
            _old_key(rotate_at=1200.0, grace_until=1800.0, rotated_to="x"),
            new_id="key-new",
            key_prefix="sk-llmr-live",
            now=2000.0,
        )
        assert record["rotate_at"] is None
        assert record["grace_until"] is None
        assert record["rotated_to"] is None
        assert record["last_used_at"] is None

    def test_old_plaintext_is_not_carried_forward(self):
        record = rotation_new_record(
            _old_key(key_plain="sk-old-plaintext"),
            new_id="key-new",
            key_prefix="sk-llmr-live",
            now=2000.0,
        )
        assert "key_plain" not in record

    def test_new_key_material_when_given(self):
        record = rotation_new_record(
            _old_key(key_plain="sk-old-plaintext"),
            new_id="key-new",
            key_prefix="sk-llmr-live",
            now=2000.0,
            key_hash="$2b$12$new",
            key_index="idx-new",
            key_plain="sk-new-plaintext",
        )
        assert record["key_hash"] == "$2b$12$new"
        assert record["key_index"] == "idx-new"
        assert record["key_plain"] == "sk-new-plaintext"

    def test_stored_hash_survives_without_plaintext(self):
        record = rotation_new_record(
            _old_key(key_plain="sk-old-plaintext"),
            new_id="key-new",
            key_prefix="sk-llmr-live",
            now=2000.0,
            key_hash="$2b$12$new",
            key_index="idx-new",
        )
        assert record["key_hash"] == "$2b$12$new"
        assert "key_plain" not in record

    def test_input_not_mutated(self):
        old = _old_key()
        rotation_new_record(old, new_id="key-new", key_prefix="p", now=2000.0)
        assert old["is_active"] is True
        assert old["key_id"] == "key-old"


class TestRotationRetiredRecord:
    """
    rotation_retired_record: dated, pointing at its successor, still findable.
    """

    def test_marked_inactive_and_dated(self):
        record = rotation_retired_record(
            _old_key(), new_id="key-new", now=2000.0, grace_period=3600
        )
        assert record["is_active"] is False
        assert record["rotate_at"] == 2000.0
        assert record["grace_until"] == 5600.0
        assert record["rotated_to"] == "key-new"

    def test_keeps_what_the_lookup_needs(self):
        """The grace window is read off this record, so its fields must stay."""
        record = rotation_retired_record(
            _old_key(), new_id="key-new", now=2000.0, grace_period=60
        )
        assert record["key_hash"] == "$2b$12$old"
        assert record["key_index"] == "idx-old"
        assert record["key_prefix"] == "sk-llmr-live"
        assert record["policy_override"] == {"rate_limit": 5}

    def test_zero_grace_closes_the_window_at_once(self):
        record = rotation_retired_record(
            _old_key(), new_id="key-new", now=2000.0, grace_period=0
        )
        assert record["grace_until"] == 2000.0

    def test_negative_grace_is_clamped(self):
        record = rotation_retired_record(
            _old_key(), new_id="key-new", now=2000.0, grace_period=-100
        )
        assert record["grace_until"] == 2000.0

    def test_input_not_mutated(self):
        old = _old_key()
        rotation_retired_record(old, new_id="key-new", now=2000.0, grace_period=60)
        assert old["is_active"] is True
        assert old["grace_until"] is None
        assert old["rotated_to"] is None


class TestRotationGraceOpen:
    """
    rotation_grace_open: the window, and nothing else.
    """

    def test_active_key_is_always_open(self):
        assert rotation_grace_open(_old_key(), now=9999.0) is True

    def test_retired_inside_window(self):
        record = _old_key(is_active=False, grace_until=2000.0)
        assert rotation_grace_open(record, now=1999.0) is True

    def test_retired_past_window(self):
        record = _old_key(is_active=False, grace_until=2000.0)
        assert rotation_grace_open(record, now=2000.5) is False

    def test_retired_without_window(self):
        """A key disabled by hand, not rotated, has no grace at all."""
        record = _old_key(is_active=False, grace_until=None)
        assert rotation_grace_open(record, now=0.0) is False

    def test_boundary_is_closed(self):
        record = _old_key(is_active=False, grace_until=2000.0)
        assert rotation_grace_open(record, now=2000.0) is False

    def test_garbage_window_is_closed(self):
        record = _old_key(is_active=False, grace_until="not-a-time")
        assert rotation_grace_open(record, now=0.0) is False

    def test_reads_the_clock_when_now_omitted(self):
        import time

        record = _old_key(is_active=False, grace_until=time.time() + 300)
        assert rotation_grace_open(record) is True

    def test_is_what_makes_rotation_an_overlap(self):
        """The retired record of a rotation is lookupable until it expires."""
        retired = rotation_retired_record(
            _old_key(), new_id="key-new", now=1000.0, grace_period=3600
        )
        assert rotation_grace_open(retired, now=1000.0) is True
        assert rotation_grace_open(retired, now=4599.0) is True
        assert rotation_grace_open(retired, now=4601.0) is False
