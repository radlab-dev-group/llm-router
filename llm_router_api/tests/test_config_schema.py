"""
Unit tests for :mod:`llm_router_api.core.config_schema` — the shape of
``models-config.json``.

Three layers are exercised: the schema file itself (is it a valid schema, do
the shipped configs pass it), the rules a JSON Schema cannot express (an
``api_type`` the dispatcher does not resolve, a model ``active_models`` names
but its group does not define), and the wiring — the ``LLM_ROUTER_MODELS_CONFIG_SCHEMA``
switch, the CLI's exit codes, and the check :class:`~llm_router_api.core.model_config.ApiModelConfig`
runs when it loads a file.

Everything is offline: the shipped configs are read from the repository, the
broken ones are written to ``tmp_path``.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import sys

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from pathlib import Path  # noqa: E402
from typing import Any, Dict, List  # noqa: E402

import pytest  # noqa: E402

from llm_router_api.base import constants  # noqa: E402
from llm_router_api.core import config_schema  # noqa: E402
from llm_router_api.core.config_schema import (  # noqa: E402
    ACTIVE_MODELS_KEY,
    MAX_REPORTED_PROBLEMS,
    OFF_VALUES,
    ConfigSchemaError,
    format_problems,
    known_api_types,
    load_schema,
    schema_enabled,
    schema_path,
    validate_config_file,
    validate_models_config,
)
from llm_router_api.core.model_config import ApiModelConfig  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "resources" / "schemas" / "models-config.schema.json"
LOGGER_NAME = "llm_router_api.core.config_schema"

#: Configs shipped in the repository that the router serves from.
SHIPPED_CONFIGS = (
    "resources/configs/models-config.json",
    "resources/configs/models-config-with-llamaindex-mapping.json",
    "resources/configs/specific/models-config-local-ollama.json",
)

#: One that is gitignored and only exists where someone keeps a personal copy.
PERSONAL_CONFIG = (
    "resources/configs/models-config-full-with-llamaindex-mapping-pkedzia.json"
)


def _config() -> Dict[str, Any]:
    """
    A small but complete config: an API model and a mock one.

    Returns
    -------
    Dict[str, Any]
        The parsed configuration; callers mutate a copy of it.
    """
    return {
        ACTIVE_MODELS_KEY: {
            "openai_models": ["gpt-4o"],
            "mock_models": ["mock/echo"],
        },
        "openai_models": {
            "gpt-4o": {
                "providers": [
                    {
                        "id": "openai-us",
                        "api_host": "https://api.openai.com/v1",
                        "api_type": "openai",
                        "api_token": "sk-xxx",
                        "input_size": 128000,
                        "pricing": {"input": 2.5, "output": 10.0},
                    }
                ]
            }
        },
        "mock_models": {
            "mock/echo": {
                "providers": [
                    {
                        "id": "mock-echo",
                        "api_host": None,
                        "api_type": "mock",
                        "provider_options": {"mock": {"reply": "hi", "chunks": 2}},
                    }
                ]
            }
        },
    }


def _schema() -> Dict[str, Any]:
    """The shipped schema, read once per test."""
    schema = load_schema(str(SCHEMA_PATH))
    assert schema is not None
    return schema


def _locations(problems: List[str]) -> List[str]:
    """The place each *problem* names, without its message."""
    return [problem.split(":", 1)[0] for problem in problems]


def _check(config: Dict[str, Any], schema: Any = ...) -> List[str]:
    """Validate a copy of *_config* against the shipped schema by default."""
    if schema is ...:
        schema = _schema()
    return validate_models_config(copy.deepcopy(config), schema)


def _provider(**overrides: Any) -> Dict[str, Any]:
    """One provider of the config under test, with *overrides* applied."""
    provider: Dict[str, Any] = {
        "id": "openai-us",
        "api_host": "https://api.openai.com/v1",
        "api_type": "openai",
    }
    provider.update(overrides)
    return provider


# --------------------------------------------------------------------------- #
# the schema file
# --------------------------------------------------------------------------- #


class TestTheSchemaFile:
    def test_is_a_valid_draft_2020_12_schema(self):
        from jsonschema import Draft202012Validator

        Draft202012Validator.check_schema(_schema())

    @pytest.mark.parametrize("relative", SHIPPED_CONFIGS)
    def test_a_shipped_config_passes(self, relative):
        assert validate_config_file(str(REPO_ROOT / relative)) == []

    @pytest.mark.parametrize("relative", [PERSONAL_CONFIG])
    def test_a_personal_config_passes(self, relative):
        path = REPO_ROOT / relative
        if not path.exists():
            pytest.skip("no personal config in this checkout")
        assert validate_config_file(str(path)) == []

    def test_the_schema_names_the_file_it_describes(self):
        schema = _schema()
        assert schema["$id"].endswith("models-config.schema.json")
        assert "active_models" in schema["required"]

    def test_a_config_with_a_name_that_is_not_defined_is_caught(self):
        """The shipped example of a hand-edited file has typos in it."""
        problems = validate_config_file(
            str(
                REPO_ROOT / "resources" / "configs" / "models-config-fake-names.json"
            )
        )
        assert (
            "active_models.google_models: 'google/chmura' is not defined in the group"
            in problems
        )


# --------------------------------------------------------------------------- #
# the structure: what the JSON Schema reports
# --------------------------------------------------------------------------- #


class TestStructure:
    def test_a_complete_config_has_no_problems(self):
        assert _check(_config()) == []

    def test_active_models_is_required(self):
        config = _config()
        del config[ACTIVE_MODELS_KEY]
        assert _locations(_check(config)) == ["<root>"]

    def test_active_models_must_be_an_object(self):
        config = _config()
        config[ACTIVE_MODELS_KEY] = "openai_models"
        assert _locations(_check(config)) == ["active_models"]

    def test_a_model_name_list_must_be_a_list(self):
        config = _config()
        config[ACTIVE_MODELS_KEY]["openai_models"] = "gpt-4o"
        problems = _check(config)
        assert _locations(problems) == ["active_models.openai_models"]

    def test_a_model_name_must_be_a_string(self):
        config = _config()
        config[ACTIVE_MODELS_KEY]["openai_models"] = [42]
        assert _locations(_check(config)) == ["active_models.openai_models[0]"]

    def test_a_group_of_models_must_be_an_object(self):
        """A group that is a string is not a group — twice over."""
        config = _config()
        config["openai_models"] = "gpt-4o"
        problems = _check(config)
        assert "openai_models" in _locations(problems)
        assert any(
            "the group is not defined in this file" in problem
            for problem in problems
        )

    def test_providers_are_required(self):
        config = _config()
        del config["openai_models"]["gpt-4o"]["providers"]
        assert _locations(_check(config)) == ["openai_models.gpt-4o"]

    @pytest.mark.parametrize("missing", ["id", "api_host", "api_type"])
    def test_a_provider_without_a_key_it_needs(self, missing):
        config = _config()
        del config["openai_models"]["gpt-4o"]["providers"][0][missing]
        problems = _check(config)
        assert problems
        assert all(
            problem.startswith("openai_models.gpt-4o.providers[0]")
            for problem in problems
        )
        assert any(missing in problem for problem in problems)

    def test_input_size_must_be_a_count(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["input_size"] = "many"
        assert _locations(_check(config)) == [
            "openai_models.gpt-4o.providers[0].input_size"
        ]

    def test_a_numeric_string_count_is_accepted(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["input_size"] = "128000"
        assert _check(config) == []

    def test_a_boolean_must_be_a_boolean(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["is_embedding"] = "yes"
        assert _locations(_check(config)) == [
            "openai_models.gpt-4o.providers[0].is_embedding"
        ]

    def test_a_weight_may_not_be_negative(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["weight"] = -2
        assert _locations(_check(config)) == [
            "openai_models.gpt-4o.providers[0].weight"
        ]

    def test_a_price_may_not_be_negative(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["pricing"]["input"] = -1.0
        assert _locations(_check(config)) == [
            "openai_models.gpt-4o.providers[0].pricing.input"
        ]

    def test_a_price_of_zero_is_a_price(self):
        """A self-hosted box is free, not unpriced."""
        config = _config()
        config["openai_models"]["gpt-4o"]["pricing"] = {"input": 0, "output": 0}
        assert _check(config) == []

    def test_an_output_only_price_is_enough(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["pricing"] = {
            "output": 0.4
        }
        assert _check(config) == []

    def test_a_currency_must_not_be_empty(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["pricing"] = {"input": 1.0, "currency": ""}
        assert _locations(_check(config)) == [
            "openai_models.gpt-4o.pricing.currency"
        ]

    @pytest.mark.parametrize("value", [0, -3])
    def test_the_mock_chunks_must_be_positive(self, value):
        config = _config()
        config["mock_models"]["mock/echo"]["providers"][0]["provider_options"][
            "mock"
        ]["chunks"] = value
        assert _locations(_check(config)) == [
            "mock_models.mock/echo.providers[0].provider_options.mock.chunks"
        ]

    def test_the_mock_dimensions_must_be_a_count(self):
        config = _config()
        config["mock_models"]["mock/echo"]["providers"][0]["provider_options"][
            "mock"
        ]["dimensions"] = "sixteen"
        assert _locations(_check(config)) == [
            "mock_models.mock/echo.providers[0].provider_options.mock.dimensions"
        ]

    def test_an_unknown_provider_option_is_left_alone(self):
        """The api types own their own options; the schema only knows mock's."""
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["provider_options"] = {
            "vertex_ai": {"project": "x", "region": "europe-west1"}
        }
        assert _check(config) == []

    def test_every_problem_of_a_file_is_reported(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"] = [{"id": "half"}]
        config["mock_models"] = {}
        problems = _check(config)
        assert len(problems) >= 3


# --------------------------------------------------------------------------- #
# the rules a JSON Schema cannot express
# --------------------------------------------------------------------------- #


class TestTheDeclaredRules:
    def test_they_run_without_a_schema(self):
        """An empty schema checks nothing; a name that is nowhere still is."""
        config = _config()
        config[ACTIVE_MODELS_KEY]["openai_models"] = ["gpt-4o", "gpt-4o-mini"]
        problems = validate_models_config(config, {})
        assert problems == [
            "active_models.openai_models: 'gpt-4o-mini' is not defined in the group"
        ]

    def test_an_unknown_api_type_is_named(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["api_type"] = "chatgpt"
        problems = _check(config)
        assert any(
            problem.startswith("openai_models.gpt-4o.providers[0]")
            and "unknown api_type 'chatgpt'" in problem
            for problem in problems
        )

    def test_the_message_lists_what_is_supported(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["api_type"] = "chatgpt"
        problems = _check(config)
        problem = next(p for p in problems if "unknown api_type" in p)
        for api_type in ("openai", "ollama", "mock", "builtin"):
            assert api_type in problem

    def test_an_api_type_is_matched_loudly_and_trimmed(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["api_type"] = " OpenAI "
        assert _check(config) == []

    def test_the_registry_knows_llama_cpp_which_the_list_does_not(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["api_type"] = "llama.cpp"
        assert _check(config) == []

    def test_a_dialled_provider_needs_an_address(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["api_host"] = None
        problems = _check(config)
        assert any(
            "api_type 'openai' dials a host and no api_host is set" in problem
            for problem in problems
        )

    @pytest.mark.parametrize("host", [None, "", "   "])
    def test_a_blank_address_is_no_address(self, host):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["api_host"] = host
        assert any("dials a host" in problem for problem in _check(config))

    def test_a_missing_address_is_no_address(self):
        config = _config()
        del config["openai_models"]["gpt-4o"]["providers"][0]["api_host"]
        # the schema says the key is required, the rule says it is needed
        assert any("dials a host" in problem for problem in _check(config))

    @pytest.mark.parametrize("api_type", ["builtin", "mock"])
    def test_a_provider_that_does_not_dial_may_omit_an_address(self, api_type):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["api_type"] = api_type
        assert _check(config) == []

    def test_the_sleeping_providers_are_checked_too(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers_sleep"] = [
            {"id": "parked", "api_host": "", "api_type": "vllm"}
        ]
        problems = _check(config)
        assert any(
            problem.startswith("openai_models.gpt-4o.providers_sleep[0]")
            for problem in problems
        )

    def test_a_model_active_but_not_defined_is_a_typo(self):
        config = _config()
        config[ACTIVE_MODELS_KEY]["openai_models"] = ["gpt-4o", "gpt-4o-mini"]
        problems = _check(config)
        assert (
            "active_models.openai_models: 'gpt-4o-mini' is not defined in the group"
            in problems
        )

    def test_a_group_active_but_not_defined_is_a_typo(self):
        config = _config()
        config[ACTIVE_MODELS_KEY]["azure_models"] = ["gpt-4o"]
        problems = _check(config)
        assert (
            "active_models.azure_models: the group is not defined in this file"
            in problems
        )

    def test_an_empty_list_of_an_unknown_group_is_a_placeholder(self):
        config = _config()
        config[ACTIVE_MODELS_KEY]["azure_models"] = []
        assert _check(config) == []

    def test_an_empty_group_in_the_file_is_a_placeholder(self):
        config = _config()
        config["azure_models"] = {}
        config[ACTIVE_MODELS_KEY]["azure_models"] = []
        assert _check(config) == []

    def test_a_value_that_is_not_a_list_is_left_to_the_schema(self):
        config = _config()
        config[ACTIVE_MODELS_KEY]["openai_models"] = "gpt-4o"
        problems = _check(config)
        assert _locations(problems) == ["active_models.openai_models"]

    def test_a_provider_that_is_not_a_dict_is_left_to_the_schema(self):
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"] = ["openai-us"]
        problems = _check(config)
        assert not any("dials a host" in problem for problem in problems)

    def test_the_schema_pointer_is_allowed(self):
        """A config may name the schema an editor should check it against."""
        config = _config()
        config["$schema"] = "../schemas/models-config.schema.json"
        assert _check(config) == []

    def test_a_config_that_is_not_an_object(self):
        problems = validate_models_config(["openai_models"], _schema())
        assert _locations(problems) == ["<root>"]


# --------------------------------------------------------------------------- #
# the switch
# --------------------------------------------------------------------------- #


class TestTheSwitch:
    def test_it_is_on_by_default(self, monkeypatch):
        monkeypatch.setattr(
            constants, "MODELS_CONFIG_SCHEMA", str(SCHEMA_PATH), raising=False
        )
        assert schema_enabled() is True
        assert schema_path() == str(SCHEMA_PATH)

    @pytest.mark.parametrize("value", OFF_VALUES)
    def test_the_off_values_turn_it_off(self, monkeypatch, value):
        monkeypatch.setattr(constants, "MODELS_CONFIG_SCHEMA", value, raising=False)
        assert schema_path() is None
        assert schema_enabled() is False

    @pytest.mark.parametrize("value", ["Off", "NONE", " off "])
    def test_the_off_values_are_matched_loudly(self, monkeypatch, value):
        monkeypatch.setattr(constants, "MODELS_CONFIG_SCHEMA", value, raising=False)
        assert schema_enabled() is False

    def test_a_path_is_not_an_off_value(self, monkeypatch):
        monkeypatch.setattr(
            constants, "MODELS_CONFIG_SCHEMA", str(SCHEMA_PATH), raising=False
        )
        assert schema_path() == str(SCHEMA_PATH)
        assert load_schema() is not None

    def test_an_empty_value_turns_it_off(self, monkeypatch):
        monkeypatch.setattr(constants, "MODELS_CONFIG_SCHEMA", "", raising=False)
        assert schema_enabled() is False

    def test_a_missing_file_is_not_an_error(self, monkeypatch, caplog):
        monkeypatch.setattr(constants, "MODELS_CONFIG_SCHEMA", "/nope/schema.json")
        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            assert load_schema() is None
        assert "is not there" in caplog.text

    def test_invalid_json_is_reported_and_survived(self, tmp_path, caplog):
        path = tmp_path / "schema.json"
        path.write_text("{not json", encoding="utf-8")
        assert load_schema(str(path)) is None
        assert "could not be read" in caplog.text

    def test_a_schema_that_is_not_an_object_is_reported(self, tmp_path, caplog):
        path = tmp_path / "schema.json"
        path.write_text("[1, 2]", encoding="utf-8")
        assert load_schema(str(path)) is None
        assert "not a JSON object" in caplog.text

    def test_an_explicit_path_wins(self, tmp_path):
        path = tmp_path / "schema.json"
        path.write_text(json.dumps({"type": "object"}), encoding="utf-8")
        assert load_schema(str(path)) == {"type": "object"}

    def test_load_schema_without_a_path(self, monkeypatch):
        monkeypatch.setattr(constants, "MODELS_CONFIG_SCHEMA", "off", raising=False)
        assert load_schema() is None

    def test_a_structural_problem_disappears_when_the_check_is_off(
        self, monkeypatch
    ):
        monkeypatch.setattr(constants, "MODELS_CONFIG_SCHEMA", "off", raising=False)
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["input_size"] = "many"
        assert validate_models_config(config) == []  # nothing to check it with

    def test_jsonschema_absent_leaves_the_declared_rules(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "jsonschema", None)
        config = _config()
        config["openai_models"]["gpt-4o"]["providers"][0]["input_size"] = "many"
        config["openai_models"]["gpt-4o"]["providers"][0]["api_type"] = "chatgpt"
        problems = validate_models_config(config)
        assert any("unknown api_type" in problem for problem in problems)
        assert not any("input_size" in problem for problem in problems)

    def test_a_validator_that_cannot_be_built_is_survived(self, monkeypatch, caplog):
        """A broken schema costs the check, not the startup."""
        import jsonschema

        def _boom(*_args: Any, **_kwargs: Any) -> None:
            raise ValueError("no such draft")

        monkeypatch.setattr(jsonschema, "Draft202012Validator", _boom)
        config = _config()
        del config[ACTIVE_MODELS_KEY]  # broken, and nothing is left to say so
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            assert validate_models_config(config) == []
        assert "not usable" in caplog.text


# --------------------------------------------------------------------------- #
# known api types
# --------------------------------------------------------------------------- #


class TestKnownApiTypes:
    def test_it_lists_the_registry(self):
        from llm_router_api.core.api_types.dispatcher import (
            API_TYPES,
            ApiTypesDispatcher,
        )

        names = known_api_types()
        for api_type in API_TYPES:
            assert api_type in names
        assert "llama.cpp" in names
        assert "llama.cpp" in {
            name.strip().lower() for name in ApiTypesDispatcher.known_api_types()
        }

    def test_it_is_sorted_and_lowercase(self):
        names = known_api_types()
        assert names == sorted(names)
        assert names == [name.lower() for name in names]


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #


class TestRendering:
    def test_an_empty_list_renders_as_nothing(self):
        assert format_problems([]) == ""

    def test_one_problem_per_line(self):
        assert format_problems(["a", "b"]) == "  - a\n  - b"

    def test_the_rest_are_counted(self):
        problems = [f"problem {index}" for index in range(MAX_REPORTED_PROBLEMS + 3)]
        rendered = format_problems(problems)
        assert "problem 0" in rendered
        assert f"problem {MAX_REPORTED_PROBLEMS - 1}" in rendered
        assert "… and 3 more" in rendered

    def test_a_limit_can_be_given(self):
        assert format_problems(["a", "b", "c"], limit=1) == "  - a\n  - … and 2 more"

    def test_a_json_pointer_becomes_a_place(self):
        place = config_schema._location(["openai_models", "gpt-4o", "providers", 0])
        assert place == "openai_models.gpt-4o.providers[0]"

    def test_the_root_still_has_a_name(self):
        assert config_schema._location([]) == "<root>"


# --------------------------------------------------------------------------- #
# one file at a time
# --------------------------------------------------------------------------- #


class TestOneFile:
    def test_a_good_file(self, tmp_path):
        path = tmp_path / "models-config.json"
        path.write_text(json.dumps(_config()), encoding="utf-8")
        assert validate_config_file(str(path)) == []

    def test_a_file_that_is_not_there(self, tmp_path):
        problems = validate_config_file(str(tmp_path / "nope.json"))
        assert problems == [f"{tmp_path / 'nope.json'}: the file does not exist"]

    def test_invalid_json(self, tmp_path):
        path = tmp_path / "models-config.json"
        path.write_text("{oops", encoding="utf-8")
        assert "invalid JSON" in validate_config_file(str(path))[0]

    def test_a_file_that_is_not_an_object(self, tmp_path):
        path = tmp_path / "models-config.json"
        path.write_text("[1, 2]", encoding="utf-8")
        assert validate_config_file(str(path)) == [
            f"{path}: the file is not a JSON object"
        ]


# --------------------------------------------------------------------------- #
# the loader
# --------------------------------------------------------------------------- #


class TestTheLoaderChecksToo:
    def _write(self, tmp_path, payload) -> str:
        path = tmp_path / "models-config.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    def test_a_good_file_loads(self, tmp_path):
        config = ApiModelConfig(self._write(tmp_path, _config()))
        assert sorted(config.models_configs) == ["gpt-4o", "mock/echo"]

    def test_a_file_with_the_wrong_shape_is_refused(self, tmp_path):
        payload = _config()
        payload["openai_models"]["gpt-4o"]["providers"][0]["api_type"] = "chatgpt"
        with pytest.raises(ConfigSchemaError) as excinfo:
            ApiModelConfig(self._write(tmp_path, payload))
        message = str(excinfo.value)
        assert "1 problem(s) in" in message
        assert "LLM_ROUTER_MODELS_CONFIG_SCHEMA=off" in message
        assert "unknown api_type 'chatgpt'" in message

    def test_the_message_lists_every_problem(self, tmp_path):
        payload = _config()
        payload["openai_models"]["gpt-4o"]["providers"][0]["api_type"] = "chatgpt"
        payload["openai_models"]["gpt-4o"]["providers_sleep"] = [
            {"id": "parked", "api_host": "http://p.local", "api_type": "nope"}
        ]
        with pytest.raises(ConfigSchemaError) as excinfo:
            ApiModelConfig(self._write(tmp_path, payload))
        message = str(excinfo.value)
        assert "2 problem(s) in" in message
        assert "unknown api_type 'chatgpt'" in message
        assert "providers_sleep[0]: unknown api_type 'nope'" in message

    def test_the_switch_turns_the_structural_half_off(self, tmp_path, monkeypatch):
        """``off`` drops the schema, not the rules that need no schema."""
        monkeypatch.setattr(constants, "MODELS_CONFIG_SCHEMA", "off", raising=False)
        payload = _config()
        provider = payload["openai_models"]["gpt-4o"]["providers"][0]
        provider["input_size"] = "many"  # structural
        provider["api_type"] = "chatgpt"  # a rule
        with pytest.raises(ConfigSchemaError) as excinfo:
            ApiModelConfig(self._write(tmp_path, payload))
        message = str(excinfo.value)
        assert "1 problem(s)" in message
        assert "unknown api_type 'chatgpt'" in message
        assert "input_size" not in message

    def test_a_config_with_a_provider_of_no_shape_at_all(self, tmp_path):
        """A bare ``{"id": …}`` is refused for its shape, not for a KeyError."""
        payload = {
            ACTIVE_MODELS_KEY: {"openai": ["m1"]},
            "openai": {"m1": {"providers": [{"id": "p1"}]}},
        }
        with pytest.raises(ConfigSchemaError) as excinfo:
            ApiModelConfig(self._write(tmp_path, payload))
        assert "providers[0]" in str(excinfo.value)

    def test_it_is_a_value_error(self):
        """The Flask registrar already maps that to a 400."""
        assert issubclass(ConfigSchemaError, ValueError)
