"""
Unit tests for ``llm_router_api.core.model_config.ApiModelConfig``.

Covers JSON loading, active-model extraction, per-model configuration
building and provider-identifier uniqueness validation.  Config files are
written to ``tmp_path``; no external services required.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

import pytest  # noqa: E402

from typing import Any, Dict  # noqa: E402

from llm_router_api.core.model_config import ApiModelConfig  # noqa: E402


def _write_config(tmp_path, payload) -> str:
    path = tmp_path / "models-config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _provider(provider_id: str, **extra: Any) -> Dict[str, Any]:
    """
    A provider whose shape the file allows: an id, an api type, an address.

    The tests below are about the loader's own rules, so every provider is a
    complete one — a bare ``{"id": ...}`` would be rejected for its shape
    before the rule under test ever ran.
    """
    cfg: Dict[str, Any] = {
        "id": provider_id,
        "api_type": "vllm",
        "api_host": "http://provider.local:7000",
    }
    cfg.update(extra)
    return cfg


class TestValidConfig:
    def test_active_models_and_configs(self, tmp_path):
        path = _write_config(
            tmp_path,
            {
                "active_models": {"openapi": ["m1"], "vllm": ["m2"]},
                "openapi": {"m1": {"providers": [_provider("p1")]}},
                "vllm": {"m2": {"providers": [_provider("p2")]}},
            },
        )
        config = ApiModelConfig(path)
        assert config.active_models == {"openapi": ["m1"], "vllm": ["m2"]}
        assert config.models_configs == {
            "m1": {"providers": [_provider("p1")]},
            "m2": {"providers": [_provider("p2")]},
        }

    def test_empty_active_models_yields_empty(self, tmp_path):
        path = _write_config(tmp_path, {"active_models": {}, "openapi": {}})
        config = ApiModelConfig(path)
        assert config.active_models == {}
        assert config.models_configs == {}

    def test_unique_provider_ids_accepted(self, tmp_path):
        path = _write_config(
            tmp_path,
            {
                "active_models": {"openapi": ["m1", "m2"]},
                "openapi": {
                    "m1": {"providers": [_provider("a")]},
                    "m2": {"providers": [_provider("b")]},
                },
            },
        )
        config = ApiModelConfig(path)  # must not raise
        assert set(config.models_configs) == {"m1", "m2"}


class TestErrorPaths:
    def test_missing_file_raises_file_not_found(self, tmp_path):
        missing = tmp_path / "does-not-exist.json"
        with pytest.raises(FileNotFoundError):
            ApiModelConfig(str(missing))

    def test_invalid_json_raises_runtime_error(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(RuntimeError, match="Invalid JSON format"):
            ApiModelConfig(str(path))

    def test_model_without_providers_raises_key_error(self, tmp_path):
        path = _write_config(
            tmp_path,
            {
                "active_models": {"openapi": ["m1"]},
                "openapi": {"m1": {"api_host": "x"}},
            },
        )
        with pytest.raises(KeyError, match="openapi:m1 has no providers!"):
            ApiModelConfig(path)

    def test_duplicate_provider_ids_raise_value_error(self, tmp_path):
        path = _write_config(
            tmp_path,
            {
                "active_models": {"openapi": ["m1", "m2"]},
                "openapi": {
                    "m1": {"providers": [_provider("dup"), _provider("other")]},
                    "m2": {"providers": [_provider("dup")]},
                },
            },
        )
        with pytest.raises(ValueError) as excinfo:
            ApiModelConfig(path)
        # The offending provider id is listed in the message.
        assert "dup" in str(excinfo.value)


class TestFallbackModelValidation:
    """Model-level ``fallback_model`` targets are validated when loaded."""

    def test_valid_fallback_chain_accepted(self, tmp_path):
        path = _write_config(
            tmp_path,
            {
                "active_models": {"openapi": ["m1", "m2", "m3"]},
                "openapi": {
                    "m1": {"providers": [_provider("p1")], "fallback_model": "m2"},
                    "m2": {"providers": [_provider("p2")], "fallback_model": "m3"},
                    "m3": {"providers": [_provider("p3")]},
                },
            },
        )
        config = ApiModelConfig(path)  # must not raise
        assert ApiModelConfig.fallback_model_of(config.models_configs["m1"]) == "m2"
        assert ApiModelConfig.fallback_model_of(config.models_configs["m3"]) is None

    @pytest.mark.parametrize("blank", [None, "", "   "])
    def test_blank_fallback_is_treated_as_absent(self, tmp_path, blank):
        path = _write_config(
            tmp_path,
            {
                "active_models": {"openapi": ["m1"]},
                "openapi": {
                    "m1": {"providers": [_provider("p1")], "fallback_model": blank}
                },
            },
        )
        config = ApiModelConfig(path)  # must not raise
        assert ApiModelConfig.fallback_model_of(config.models_configs["m1"]) is None

    @pytest.mark.parametrize("cfg", [None, {}, {"providers": []}])
    def test_fallback_model_of_handles_missing_values(self, cfg):
        assert ApiModelConfig.fallback_model_of(cfg) is None

    def test_unknown_fallback_target_rejected(self, tmp_path):
        path = _write_config(
            tmp_path,
            {
                "active_models": {"openapi": ["m1"]},
                "openapi": {
                    "m1": {"providers": [_provider("p1")], "fallback_model": "ghost"}
                },
            },
        )
        with pytest.raises(ValueError, match="unknown fallback_model 'ghost'"):
            ApiModelConfig(path)

    def test_self_referencing_fallback_rejected(self, tmp_path):
        path = _write_config(
            tmp_path,
            {
                "active_models": {"openapi": ["m1"]},
                "openapi": {
                    "m1": {"providers": [_provider("p1")], "fallback_model": "m1"}
                },
            },
        )
        with pytest.raises(ValueError) as excinfo:
            ApiModelConfig(path)
        assert "Circular fallback_model reference: m1 -> m1" in str(excinfo.value)

    def test_fallback_cycle_rejected(self, tmp_path):
        path = _write_config(
            tmp_path,
            {
                "active_models": {"openapi": ["m1", "m2", "m3"]},
                "openapi": {
                    "m1": {"providers": [_provider("p1")], "fallback_model": "m2"},
                    "m2": {"providers": [_provider("p2")], "fallback_model": "m3"},
                    "m3": {"providers": [_provider("p3")], "fallback_model": "m1"},
                },
            },
        )
        with pytest.raises(ValueError) as excinfo:
            ApiModelConfig(path)
        assert "Circular fallback_model reference" in str(excinfo.value)
        assert "m1 -> m2 -> m3 -> m1" in str(excinfo.value)

    @pytest.mark.parametrize("value", [123, ["m2"], True])
    def test_non_string_fallback_rejected(self, tmp_path, value):
        path = _write_config(
            tmp_path,
            {
                "active_models": {"openapi": ["m1"]},
                "openapi": {
                    "m1": {"providers": [_provider("p1")], "fallback_model": value}
                },
            },
        )
        with pytest.raises(ValueError, match="non-string fallback_model"):
            ApiModelConfig(path)
