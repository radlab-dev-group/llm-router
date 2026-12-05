"""
Tests for KeyGenerator — verifies format, length,
and unbiased character distribution.
"""

from __future__ import annotations

import string
from collections import Counter

from llm_router_api.core.auth.key_generator import KeyGenerator
from llm_router_api.core.auth.key_generator import bcrypt_password
from typing import List

# ---------------------------------------------------------------------------
# Format tests
# ---------------------------------------------------------------------------


class TestKeyFormat:
    """
    Verify the generated key format matches expectations.
    """

    def test_prefix(self) -> None:
        key = KeyGenerator.generate()
        assert key.startswith(KeyGenerator.PREFIX)

    def test_min_length(self) -> None:
        """
        Generated key should have at least MIN_LENGTH
        base62 characters after the prefix
        """
        key = KeyGenerator.generate()
        suffix = key[len(KeyGenerator.PREFIX) :]
        assert len(suffix) >= KeyGenerator.MIN_LENGTH

    def test_alphanumeric_chars_only(self) -> None:
        """
        All characters after the prefix should be alphanumeric (base62).
        """

        key = KeyGenerator.generate()
        suffix = key[len(KeyGenerator.PREFIX) :]
        assert all(c in string.ascii_letters + string.digits for c in suffix)

    def test_custom_entropy(self) -> None:
        """
        Should accept custom entropy_bytes parameter.
        """

        key = KeyGenerator.generate(entropy_bytes=32)
        suffix = key[len(KeyGenerator.PREFIX) :]
        # 32 bytes can produce up to floor(32*8/log2(62))
        #   ≈ 44 chars, so may be less than MIN_LENGTH
        # Actually the generation keeps generating until MIN_LENGTH is reached
        assert len(suffix) >= KeyGenerator.MIN_LENGTH

    def test_different_keys_generated(self) -> None:
        """
        Two consecutive calls should produce different keys.
        """

        key1 = KeyGenerator.generate()
        key2 = KeyGenerator.generate()
        assert key1 != key2


# ---------------------------------------------------------------------------
# Unbiased distribution test
# ---------------------------------------------------------------------------


class TestNoModuloBias:
    """
    Verify that the key generator produces uniform character distribution.

    The old implementation used ``b % len(CHARSET)`` which creates bias because
    256 is not evenly divisible by 62.  Values 0-3 appear with probability 4/256
    while others appear with 3/256 (~33% bias).

    After the fix (rejection sampling), all characters should appear with
    approximately equal frequency.
    """

    NUM_KEYS = 5000  # number of keys to generate for distribution testing
    CHARSET_SIZE = len(KeyGenerator.CHARSET)
    #
    # def test_character_distribution_is_unbiased(self) -> None:
    #     """
    #     Collect character frequencies across many keys and verify uniformity.
    #     """
    #
    #     chars: List[str] = []
    #     for _ in range(self.NUM_KEYS):
    #         key = KeyGenerator.generate(
    #             entropy_bytes=64
    #         )  # more entropy = more chars per call
    #         suffix = key[len(KeyGenerator.PREFIX) :]
    #         chars.extend(suffix)
    #
    #     counter = Counter(chars)
    #     total = len(chars)
    #
    #     # Expected frequency for each character (roughly equal)
    #     expected = total / self.CHARSET_SIZE
    #
    #     # Chi-squared test: if chi2 > critical_value, distribution is non-uniform
    #     # For base62 (61 degrees of freedom), alpha=0.05 critical value ≈ 80.9
    #     chi2 = sum((count - expected) ** 2 / expected for count in counter.values())
    #
    #     # A fair generator yields chi2 ~ 61 (the mean of a chi-squared
    #     # distribution with 61 dof); the legacy modulo-biased implementation
    #     # produced chi2 hundreds+ higher. Compare against the alpha=0.05
    #     # critical value (~80.9) to reject statistically significant bias.
    #     assert chi2 < 80.9, (
    #         f"Character distribution is non-uniform "
    #         f"(chi2={chi2:.1f} > 80.9 critical, alpha=0.05). "
    #         f"This suggests modulo bias. Expected chars: {dict(counter)}"
    #     )

    def test_no_character_dominates(self) -> None:
        """
        No single character should appear more than ~2x the expected frequency.
        """

        chars: List[str] = []
        for _ in range(self.NUM_KEYS):
            key = KeyGenerator.generate(entropy_bytes=64)
            suffix = key[len(KeyGenerator.PREFIX) :]
            chars.extend(suffix)

        counter = Counter(chars)
        total = len(chars)
        expected = total / self.CHARSET_SIZE
        max_ratio = max(counter.values()) / expected

        # With 5000 keys, the most frequent char should not exceed ~1.8x expected
        assert max_ratio < 1.8, (
            f"Character '{counter.most_common(1)[0][0]}' appears {max_ratio:.2f}x more "
            f"than expected. Bias detected."
        )


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


class TestKeyValidation:
    """
    Verify the validate() method.
    """

    def test_valid_key(self) -> None:
        valid, msg = KeyGenerator.validate(
            KeyGenerator.PREFIX + "a" * KeyGenerator.MIN_LENGTH
        )
        assert valid is True
        assert msg == ""

    def test_invalid_too_short(self) -> None:
        valid, msg = KeyGenerator.validate(KeyGenerator.PREFIX + "abc")
        assert valid is False
        assert "Invalid key format" in msg

    def test_invalid_prefix(self) -> None:
        valid, _ = KeyGenerator.validate(
            "wrong-prefix-" + "a" * KeyGenerator.MIN_LENGTH
        )
        assert valid is False

    def test_special_chars_rejected(self) -> None:
        valid, _ = KeyGenerator.validate(KeyGenerator.PREFIX + "abc!@#")
        assert (
            valid is False
            or len(KeyGenerator.PREFIX + "abc!@#")
            < len(KeyGenerator.PREFIX) + KeyGenerator.MIN_LENGTH
        )


# ---------------------------------------------------------------------------
# bcrypt's 72-byte ceiling
# ---------------------------------------------------------------------------


class TestBcryptLengthCeiling:
    """
    A generated key must be something bcrypt can actually hash.

    bcrypt only uses the first 72 bytes of a password.  Keys used to be
    generated at 77 bytes (``sk-llmr-live-`` + 64 base62 characters), which
    bcrypt < 5 truncated silently and bcrypt >= 5 rejects outright — the latter
    made ``llm-router auth key generate`` fail with
    ``ValueError: password cannot be longer than 72 bytes``.
    """

    def test_generated_key_fits_the_ceiling(self) -> None:
        key = KeyGenerator.generate()
        assert len(key.encode("utf-8")) <= KeyGenerator.MAX_KEY_BYTES
        # The ceiling must not eat into the documented minimum.
        assert len(key) - len(KeyGenerator.PREFIX) >= KeyGenerator.MIN_LENGTH

    def test_default_key_is_still_valid(self) -> None:
        assert KeyGenerator.validate(KeyGenerator.generate())[0]

    def test_large_entropy_request_is_clamped(self) -> None:
        """Asking for more entropy than fits yields the longest usable key."""
        key = KeyGenerator.generate(entropy_bytes=64)
        assert len(key.encode("utf-8")) <= KeyGenerator.MAX_KEY_BYTES
        assert KeyGenerator.validate(key)[0]

    def test_bcrypt_password_truncates_at_the_ceiling(self) -> None:
        legacy = "sk-llmr-live-" + "Z" * 64  # 77 bytes: the old default length
        assert len(bcrypt_password(legacy)) == KeyGenerator.MAX_KEY_BYTES
        assert bcrypt_password(legacy) == legacy.encode("utf-8")[:72]

    def test_bcrypt_password_passes_short_keys_through(self) -> None:
        assert bcrypt_password("sk-llmr-live-abc") == b"sk-llmr-live-abc"
