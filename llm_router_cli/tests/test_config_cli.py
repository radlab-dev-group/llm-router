"""
Tests for the ``llm-router config`` CLI command (discover / merge / validate).

``discover`` is exercised against an unreachable loopback port so the probe
failure path (and its verbose trace) is deterministic and offline.  ``validate``
is the schema check the server runs at load time, without starting one.
"""

from __future__ import annotations

import json
from pathlib import Path

from llm_router_cli.cli.commands.config import ConfigCommand

# ---- help / dispatch ------------------------------------------------------


def test_discover_help_has_verbose(capsys):
    assert ConfigCommand.run(["discover", "--help"]) == 0
    assert "--verbose" in capsys.readouterr().out


def test_merge_help_has_verbose(capsys):
    assert ConfigCommand.run(["merge", "--help"]) == 0
    assert "--verbose" in capsys.readouterr().out


def test_bare_config_shows_help(capsys):
    assert ConfigCommand.run([]) == 0
    out = capsys.readouterr().out
    assert "discover" in out and "merge" in out


# ---- verbose --------------------------------------------------------------


def test_discover_verbose_logs_probes(capsys, caplog):
    """A dead loopback port must produce a visible probe trace."""
    rc = ConfigCommand.run(["discover", "127.0.0.1:9", "--verbose"])
    assert rc == 0  # empty config + warning on stderr is the contract
    err = capsys.readouterr().err
    assert "no local providers found" in err

    log_text = "\n".join(r.getMessage() for r in caplog.records)
    # the discovery trace: which host was probed and how the probes failed
    assert "Discovering on 1 host(s): 127.0.0.1:9" in log_text
    assert "127.0.0.1:9" in log_text and "Probe" in log_text
    assert "Discover complete: 0 model group(s)" in log_text


def test_merge_verbose_logs_per_file_and_summary(tmp_path, capsys, caplog):
    def _cfg(name: str, model: str) -> None:
        path = tmp_path / name
        path.write_text(
            json.dumps(
                {
                    f"{model}_models": {
                        model: {
                            "providers": [
                                {
                                    "id": f"{model}_p1",
                                    "api_host": "http://localhost:11434",
                                    "api_type": "ollama",
                                }
                            ],
                            "providers_sleep": [],
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

    _cfg("a.json", "alpha")
    _cfg("b.json", "beta")

    rc = ConfigCommand.run(
        ["merge", str(tmp_path / "a.json"), str(tmp_path / "b.json"), "--verbose"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    merged = json.loads(out)
    assert "alpha_models" in merged and "beta_models" in merged

    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert "Merge: loaded" in log_text
    assert "Merge complete: 2 group(s) from 2 file(s), 0 skipped" in log_text


def test_merge_verbose_reports_skipped_file(tmp_path, capsys, caplog):
    good = tmp_path / "good.json"
    good.write_text(
        json.dumps({"x_models": {"m": {"providers": []}}}), encoding="utf-8"
    )
    bad = tmp_path / "bad.json"
    bad.write_text("not json", encoding="utf-8")

    rc = ConfigCommand.run(["merge", str(good), str(bad), "--verbose"])
    assert rc == 0
    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert "skipping" in log_text and str(bad) in log_text
    assert "Merge complete: 1 group(s) from 2 file(s), 1 skipped" in log_text


# ---- the editor pointer -----------------------------------------------------


def test_merge_carries_the_schema_pointer(tmp_path, capsys):
    """A merged config is still checked while it is edited."""
    first = {
        "$schema": "../schemas/models-config.schema.json",
        **_good_config(),
    }
    first_path = tmp_path / "first.json"
    first_path.write_text(json.dumps(first), encoding="utf-8")
    second_path = _config(tmp_path, _bad_config(), name="second.json")

    assert ConfigCommand.run(["merge", str(first_path), str(second_path)]) == 0
    merged = json.loads(capsys.readouterr().out)
    assert merged["$schema"] == "../schemas/models-config.schema.json"
    assert list(merged)[0] == "$schema"


# ---- validate ---------------------------------------------------------------


def _config(tmp_path, payload, name: str = "models-config.json") -> str:
    """Write a models config to *tmp_path* and return its path."""
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _good_config() -> dict:
    """A config with the shape the schema asks for."""
    return {
        "active_models": {"mock_models": ["mock/echo"]},
        "mock_models": {
            "mock/echo": {
                "providers": [
                    {
                        "id": "mock-echo",
                        "api_host": None,
                        "api_type": "mock",
                        "provider_options": {"mock": {"reply": "hi"}},
                    }
                ]
            }
        },
    }


def test_validate_help_has_the_subcommand(capsys):
    assert ConfigCommand.run(["validate", "--help"]) == 0
    out = capsys.readouterr().out
    assert "--schema" in out and "configs" in out


def test_bare_config_lists_validate(capsys):
    assert ConfigCommand.run([]) == 0
    assert "validate" in capsys.readouterr().out


def _bad_config() -> dict:
    """A config whose provider is missing what the router needs from one."""
    return {
        "active_models": {"openapi": ["m1"]},
        "openapi": {"m1": {"providers": [{"id": "p1"}]}},
    }


def test_validate_reports_a_good_config(tmp_path, capsys):
    path = _config(tmp_path, _good_config())
    assert ConfigCommand.run(["validate", path]) == 0
    assert capsys.readouterr().out == f"{path}: ok\n"


def test_validate_reports_every_problem(tmp_path, capsys):
    path = _config(
        tmp_path,
        {
            "active_models": {"openapi": ["m1"]},
            "openapi": {
                "m1": {
                    "providers": [{"id": "p1"}],
                    "fallback_model": "ghost",
                }
            },
        },
    )
    assert ConfigCommand.run(["validate", path]) == 1
    out = capsys.readouterr().out
    assert f"{path}: 2 problem(s)" in out
    assert "providers[0]: 'api_host' is a required property" in out
    assert "providers[0]: 'api_type' is a required property" in out


def test_validate_accepts_several_files(tmp_path, capsys):
    good = _config(tmp_path, _good_config(), name="good.json")
    bad = _config(tmp_path, _bad_config(), name="bad.json")
    assert ConfigCommand.run(["validate", good, bad]) == 1
    out = capsys.readouterr().out
    assert f"{good}: ok" in out
    assert f"{bad}: 2 problem(s)" in out


def test_validate_reports_a_file_that_is_not_there(tmp_path, capsys):
    missing = str(tmp_path / "nope.json")
    assert ConfigCommand.run(["validate", missing]) == 1
    assert "the file does not exist" in capsys.readouterr().err


def test_validate_reports_invalid_json(tmp_path, capsys):
    path = tmp_path / "models-config.json"
    path.write_text("{oops", encoding="utf-8")
    assert ConfigCommand.run(["validate", str(path)]) == 1
    assert "invalid JSON" in capsys.readouterr().err


def test_validate_uses_the_schema_it_is_given(tmp_path, capsys, monkeypatch):
    from llm_router_api.base import constants

    monkeypatch.setattr(constants, "MODELS_CONFIG_SCHEMA", "off", raising=False)
    path = _config(
        tmp_path,
        {"active_models": {"openapi": ["m1"]}, "openapi": {"m1": {"providers": []}}},
    )
    assert ConfigCommand.run(["validate", path]) == 2  # nothing to check with
    assert "no schema to check" in capsys.readouterr().err

    schema = str(
        Path(__file__).resolve().parents[2]
        / "resources"
        / "schemas"
        / "models-config.schema.json"
    )
    assert ConfigCommand.run(["validate", path, "--schema", schema]) == 0
    assert capsys.readouterr().out == f"{path}: ok\n"


def test_validate_with_the_check_switched_off(tmp_path, capsys, monkeypatch):
    """The rules that need no schema still run; the exit code says so."""
    from llm_router_api.base import constants

    monkeypatch.setattr(constants, "MODELS_CONFIG_SCHEMA", "off", raising=False)
    payload = _good_config()
    payload["mock_models"]["mock/echo"]["providers"][0]["api_type"] = "chatgpt"
    path = _config(tmp_path, payload)
    assert ConfigCommand.run(["validate", path]) == 1
    assert "unknown api_type 'chatgpt'" in capsys.readouterr().out


def test_validate_verbose_logs_the_summary(tmp_path, capsys, caplog):
    good = _config(tmp_path, _good_config(), name="good.json")
    bad = _config(tmp_path, _bad_config(), name="bad.json")
    assert ConfigCommand.run(["validate", good, bad, "--verbose"]) == 1
    log_text = "\n".join(record.getMessage() for record in caplog.records)
    assert "Validate: 1 file(s) ok, 1 with problems" in log_text


# ---- edges ---------------------------------------------------------------

import sys  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402


def test_health_check_success_and_server_error():
    resp = mock.Mock(status_code=200)
    with mock.patch(
        "llm_router_cli.cli.commands.config.requests.get", return_value=resp
    ):
        assert ConfigCommand._health_check("h", 1) is True
    resp.status_code = 503
    with mock.patch(
        "llm_router_cli.cli.commands.config.requests.get", return_value=resp
    ):
        assert ConfigCommand._health_check("h", 1) is False


def test_get_json_dict_list_and_failure():
    good = mock.Mock()
    good.json.return_value = {"data": 1}
    with mock.patch(
        "llm_router_cli.cli.commands.config.requests.get", return_value=good
    ):
        assert ConfigCommand._get_json("http://x/v1/models") == {"data": 1}

    not_a_dict = mock.Mock()
    not_a_dict.json.return_value = [1, 2]
    with mock.patch(
        "llm_router_cli.cli.commands.config.requests.get",
        return_value=not_a_dict,
    ):
        assert ConfigCommand._get_json("http://x/v1/models") is None

    import requests as requests_mod

    with mock.patch(
        "llm_router_cli.cli.commands.config.requests.get",
        side_effect=requests_mod.RequestException("down"),
    ):
        assert ConfigCommand._get_json("http://x/v1/models") is None


def test_lmstudio_builds_an_openai_response_format(monkeypatch):
    monkeypatch.setattr(
        ConfigCommand,
        "_fetch_openai_style_models",
        staticmethod(lambda host, port, protocol="http": [{"name": "m1"}]),
    )
    group_name, group = ConfigCommand._build_config_for_provider(
        {
            "api_type": "lmstudio",
            "group_name": "lmstudio",
            "model_name_key": "name",
            "fetch_type": "openai_style",
        },
        "h",
        1234,
    )
    assert group_name == "lmstudio"
    assert group["m1"]["response_format"] == "openai"


def test_accumulate_group_merges_providers_of_one_model():
    config = {
        "lmstudio": {
            "m1": {
                "providers": [{"api_host": "http://a:1"}],
                "providers_sleep": [],
            }
        }
    }
    group = {
        "m1": {
            "providers": [{"api_host": "http://b:2"}],
            "providers_sleep": [],
        }
    }
    ConfigCommand._accumulate_group(config, "lmstudio", group)
    hosts = [p["api_host"] for p in config["lmstudio"]["m1"]["providers"]]
    assert hosts == ["http://a:1", "http://b:2"]


def test_generate_config_with_a_single_task_runs_sequentially(monkeypatch):
    provider_def = {
        "api_type": "lmstudio",
        "group_name": "lmstudio",
        "model_name_key": "name",
    }
    monkeypatch.setattr(ConfigCommand, "PROVIDER_DEFINITIONS", [provider_def])
    monkeypatch.setattr(
        ConfigCommand,
        "_scan_provider",
        staticmethod(
            lambda host, port, protocol, prov, collect_all=False: [
                {
                    "m1": {
                        "providers": [{"api_host": "http://h:1"}],
                        "providers_sleep": [],
                    }
                }
            ]
        ),
    )

    config = ConfigCommand._generate_config([("h", 1, "http")])

    assert "m1" in config["lmstudio"]


def test_merge_adds_active_models_missing_from_the_groups(tmp_path):
    first = _config(
        tmp_path,
        {"lmstudio": {"m-real": {"providers": [], "providers_sleep": []}}},
        name="a.json",
    )
    second = _config(
        tmp_path,
        {"active_models": {"lmstudio": ["m-active"]}},
        name="b.json",
    )
    out = tmp_path / "merged.json"

    rc = ConfigCommand._do_merge(
        SimpleNamespace(configs=[first, second], output_config_file=str(out))
    )

    assert rc == 0
    merged = json.loads(out.read_text(encoding="utf-8"))
    active = merged["active_models"]["lmstudio"]
    assert "m-real" in active and "m-active" in active


def test_validate_counts_an_unopenable_file_as_broken(tmp_path, capsys):
    rc = ConfigCommand._do_validate(
        SimpleNamespace(configs=[str(tmp_path)], schema=None)
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "broken" in err.lower() or str(tmp_path) in err
