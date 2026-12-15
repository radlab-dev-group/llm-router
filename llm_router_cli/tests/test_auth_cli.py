"""
Tests for the ``llm-router auth`` CLI command.

Covers the single-parse dispatch (no argv re-scanning), the key lifecycle
(generate / list / rotate / disable / enable / delete), rate-limit preset
apply / remove across the store backends, and the Vault kwargs wiring.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from pathlib import Path

from llm_router_cli.cli.commands.auth import AuthCommand


def _read_seed(seed_file: str) -> list:
    return json.loads(Path(seed_file).read_text(encoding="utf-8"))


def _active_key_id(seed_file: str) -> str:
    recs = _read_seed(seed_file)
    active = [r for r in recs if r.get("is_active")]
    assert active, f"expected an active key in {seed_file}"
    return active[0]["key_id"]


# ---- help / dispatch ----------------------------------------------------


def test_help_rc0(auth_home, capsys):
    assert AuthCommand.run([]) == 0
    out = capsys.readouterr().out
    assert "key" in out and "policy" in out and "rate-limit" in out


def test_key_without_subcommand_fails(auth_home, capsys):
    assert AuthCommand.run(["key"]) == 1


def test_rate_limit_list(auth_home, capsys):
    assert AuthCommand.run(["rate-limit", "list"]) == 0
    out = capsys.readouterr().out
    assert "free" in out and "pro" in out


def test_policy_list(auth_home, capsys):
    assert AuthCommand.run(["policy", "list"]) == 0
    out = capsys.readouterr().out
    assert "developer" in out


# ---- key generate -------------------------------------------------------


def test_generate_default_policy(auth_home, capsys):
    assert AuthCommand.run(["key", "generate"]) == 0
    recs = _read_seed(auth_home)
    assert len(recs) == 1
    assert recs[0]["policy_name"] == "developer"
    assert recs[0]["key_hash"], "plaintext must never be persisted"


def test_generate_with_expires(auth_home, capsys):
    assert AuthCommand.run(["key", "generate", "--expires", "1800000000"]) == 0
    recs = _read_seed(auth_home)
    assert recs[0]["expires_at"] == 1800000000.0


def test_generate_bad_expires_fails(auth_home, capsys):
    assert AuthCommand.run(["key", "generate", "--expires", "not-a-number"]) == 1


def test_generate_unknown_policy_fails(auth_home, capsys):
    assert AuthCommand.run(["key", "generate", "--policy", "does-not-exist"]) == 1


def test_generate_output_file(auth_home, tmp_path, capsys):
    out = tmp_path / "key.txt"
    assert AuthCommand.run(["key", "generate", "--output", str(out)]) == 0
    key = out.read_text(encoding="utf-8").strip()
    assert key.startswith("sk-")
    captured = capsys.readouterr().out
    assert str(out) in captured
    assert key not in captured, "full key must not be echoed to stdout with --output"
    # key material: file must not be world-readable
    mode = out.stat().st_mode & 0o777
    assert mode == 0o600, f"expected 0o600, got {oct(mode)}"


def test_generate_prints_key_id(auth_home, capsys):
    assert AuthCommand.run(["key", "generate"]) == 0
    out = capsys.readouterr().out
    assert "Key ID:" in out
    kid = [
        line.split("Key ID:", 1)[1].strip()
        for line in out.splitlines()
        if line.startswith("Key ID:")
    ][0]
    assert kid, "Key ID must be non-empty"
    # The printed ID must match the persisted record's ID.
    assert _read_seed(auth_home)[0]["key_id"] == kid


# ---- key list -----------------------------------------------------------


def test_list_empty(auth_home, capsys):
    assert AuthCommand.run(["key", "list"]) == 0
    assert "No API keys found." in capsys.readouterr().out


def test_list_table_and_json(auth_home, capsys):
    assert AuthCommand.run(["key", "generate"]) == 0
    capsys.readouterr()

    assert AuthCommand.run(["key", "list"]) == 0
    out = capsys.readouterr().out
    assert "KEY_ID" in out and "POLICY" in out

    assert AuthCommand.run(["key", "list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data, list) and len(data) == 1
    assert data[0]["key_id"]


# ---- key rotate / disable / enable / delete -----------------------------


def test_rotate(auth_home, capsys):
    AuthCommand.run(["key", "generate"])
    kid = _active_key_id(auth_home)
    assert AuthCommand.run(["key", "rotate", kid]) == 0
    recs = _read_seed(auth_home)
    old = [r for r in recs if r["key_id"] == kid][0]
    assert old["is_active"] is False, "old key must be deactivated on rotate"
    # A new active key id must have been created (``<kid>-rotated-<ts>``).
    new_active = [r for r in recs if r.get("is_active") and r["key_id"] != kid]
    assert len(new_active) == 1
    assert new_active[0]["key_id"].startswith(kid + "-rotated-")


def test_rotate_missing_key_fails(auth_home, capsys):
    assert AuthCommand.run(["key", "rotate", "no-such-key"]) == 1


def test_rotate_says_until_the_old_key_works(auth_home, capsys):
    """The overlap is the point of a rotation — print when it ends."""

    AuthCommand.run(["key", "generate"])
    kid = _active_key_id(auth_home)
    capsys.readouterr()

    started = time.time()
    assert AuthCommand.run(["key", "rotate", kid, "--grace", "600"]) == 0
    out = capsys.readouterr().out
    assert "keeps working until" in out
    printed = re.search(r"\((\d+)\)", out)
    assert printed, f"grace deadline must be printed, got: {out!r}"
    # The deadline is ``--grace`` seconds from the moment of the rotation, and
    # is printed rounded to the second — so within a second of it either way.
    assert abs(int(printed.group(1)) - (started + 600)) <= 1


def test_key_list_shows_the_rotation_state(auth_home, capsys):
    """``key list`` is where an operator sees which keys overlap."""

    AuthCommand.run(["key", "generate"])
    kid = _active_key_id(auth_home)
    capsys.readouterr()

    AuthCommand.run(["key", "rotate", kid, "--grace", "600"])
    capsys.readouterr()

    assert AuthCommand.run(["key", "list"]) == 0
    out = capsys.readouterr().out
    assert "ROTATION" in out
    assert "grace" in out, f"the retired key must show its window: {out!r}"

    assert AuthCommand.run(["key", "list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    retired = [r for r in data if r["key_id"] == kid][0]
    assert retired["rotated_to"].startswith(kid + "-rotated-")
    assert retired["grace_until"] > time.time()


def test_key_list_marks_a_key_disabled_by_hand(auth_home, capsys):
    """Disabled without a successor is not "rotated"."""

    AuthCommand.run(["key", "generate"])
    kid = _active_key_id(auth_home)
    capsys.readouterr()

    AuthCommand.run(["key", "disable", kid])
    capsys.readouterr()

    assert AuthCommand.run(["key", "list"]) == 0
    out = capsys.readouterr().out
    assert "disabled" in out
    assert "grace" not in out


def test_disable_enable(auth_home, capsys):
    AuthCommand.run(["key", "generate"])
    kid = _active_key_id(auth_home)

    assert AuthCommand.run(["key", "disable", kid]) == 0
    assert _read_seed(auth_home)[0]["is_active"] is False

    assert AuthCommand.run(["key", "enable", kid]) == 0
    assert _read_seed(auth_home)[0]["is_active"] is True


def test_disable_missing_key_fails(auth_home, capsys):
    assert AuthCommand.run(["key", "disable", "no-such-key"]) == 1


def test_delete(auth_home, capsys):
    AuthCommand.run(["key", "generate"])
    kid = _active_key_id(auth_home)
    assert AuthCommand.run(["key", "delete", kid]) == 0
    assert _read_seed(auth_home) == []


# ---- rate-limit apply / remove (memory store) ---------------------------


def test_rate_limit_apply_and_remove(auth_home, capsys):
    AuthCommand.run(["key", "generate"])
    kid = _active_key_id(auth_home)

    assert AuthCommand.run(["rate-limit", "apply", kid, "--preset", "pro"]) == 0
    rec = [r for r in _read_seed(auth_home) if r["key_id"] == kid][0]
    assert rec["policy_override"] == {"rate_limit": 120}

    assert AuthCommand.run(["rate-limit", "remove", kid]) == 0
    rec = [r for r in _read_seed(auth_home) if r["key_id"] == kid][0]
    assert rec.get("policy_override") in (None, {})


def test_rate_limit_apply_unknown_preset_fails(auth_home, capsys):
    AuthCommand.run(["key", "generate"])
    kid = _active_key_id(auth_home)
    assert AuthCommand.run(["rate-limit", "apply", kid, "--preset", "nope"]) == 1


def test_rate_limit_apply_missing_key_fails(auth_home, capsys):
    assert (
        AuthCommand.run(["rate-limit", "apply", "no-such-key", "--preset", "pro"])
        == 1
    )


def test_rate_limit_remove_missing_key_fails(auth_home, capsys):
    assert AuthCommand.run(["rate-limit", "remove", "no-such-key"]) == 1


# ---- policy create ------------------------------------------------------


def test_policy_create_valid(auth_home, capsys):
    from llm_router_api.core.auth.policies import builtin

    rc = AuthCommand.run(
        [
            "policy",
            "create",
            "myteam",
            json.dumps(
                {"can_access": True, "allowed_types": ["chat"], "rate_limit": 30}
            ),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "created" in out
    # the policy must be visible to this process ...
    assert builtin.get_builtin_policy("myteam") is not None
    # ... and persisted to the custom-policies file.
    policy_file = Path(os.environ["LLM_ROUTER_AUTH_CUSTOM_POLICIES_FILE"])
    assert policy_file.is_file()
    assert "myteam" in json.loads(policy_file.read_text(encoding="utf-8"))
    # do not leak the custom policy into other tests
    builtin._builtin_policies.pop("myteam", None)


def test_policy_create_persists_across_processes(auth_home, capsys):
    """A policy created in one process must be resolvable by a later one."""
    from llm_router_api.core.auth.policies import builtin

    policy_file = Path(os.environ["LLM_ROUTER_AUTH_CUSTOM_POLICIES_FILE"])

    assert (
        AuthCommand.run(
            [
                "policy",
                "create",
                "persisted",
                json.dumps({"can_access": True, "allowed_types": ["chat"]}),
            ]
        )
        == 0
    )
    # simulate a fresh process: drop in-process state, keep the file
    builtin._builtin_policies.pop("persisted", None)
    builtin._cache.entry = None

    policy = builtin.get_builtin_policy("persisted")
    assert policy is not None
    assert policy.grants_type("chat")
    assert not policy.grants_type("embedding")

    # and it must show up in ``auth policy list`` as custom
    assert AuthCommand.run(["policy", "list"]) == 0
    out = capsys.readouterr().out
    assert "persisted (custom)" in out
    policy_file.unlink(missing_ok=True)


def test_policy_create_from_file(tmp_path, auth_home, capsys):
    policy_file = Path(os.environ["LLM_ROUTER_AUTH_CUSTOM_POLICIES_FILE"])
    policy_json = tmp_path / "policy.json"
    policy_json.write_text(
        json.dumps({"can_access": True, "allowed_types": ["chat"]}), encoding="utf-8"
    )

    assert (
        AuthCommand.run(["policy", "create", "fromfile", "--file", str(policy_json)])
        == 0
    )
    assert "fromfile" in json.loads(policy_file.read_text(encoding="utf-8"))

    # missing --file target is a clean error, not a traceback
    assert (
        AuthCommand.run(
            ["policy", "create", "nope", "--file", str(tmp_path / "x.json")]
        )
        == 1
    )
    assert "Cannot read policy file" in capsys.readouterr().err
    policy_file.unlink(missing_ok=True)


def test_policy_create_from_stdin(tmp_path, auth_home, capsys, monkeypatch):
    payload = json.dumps({"can_access": True, "allowed_types": ["embedding"]})
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    assert AuthCommand.run(["policy", "create", "fromstdin", "--file", "-"]) == 0
    policy_file = Path(os.environ["LLM_ROUTER_AUTH_CUSTOM_POLICIES_FILE"])
    assert "fromstdin" in json.loads(policy_file.read_text(encoding="utf-8"))
    policy_file.unlink(missing_ok=True)


def test_policy_create_without_definition_fails(auth_home, capsys):
    assert AuthCommand.run(["policy", "create", "empty"]) == 1
    assert "No policy definition given" in capsys.readouterr().err


def test_policy_create_bad_json_fails(auth_home, capsys):
    assert AuthCommand.run(["policy", "create", "myteam", "{not json"]) == 1


# ---- vault kwargs wiring ------------------------------------------------


def test_vault_requires_addr(monkeypatch, auth_home, capsys):
    monkeypatch.delenv("LLM_ROUTER_AUTH_VAULT_ADDR", raising=False)
    assert AuthCommand.run(["key", "generate", "--store", "vault"]) == 1
    assert "LLM_ROUTER_AUTH_VAULT_ADDR" in capsys.readouterr().err


def test_vault_kwargs_passed_to_factory(monkeypatch, auth_home):
    import llm_router_api.core.auth.key_store as ks

    monkeypatch.setenv("LLM_ROUTER_AUTH_VAULT_ADDR", "http://vault:8200")
    monkeypatch.setenv("LLM_ROUTER_AUTH_VAULT_PATH", "secret/data/keys")
    monkeypatch.setenv("LLM_ROUTER_AUTH_VAULT_AUTH_METHOD", "approle")
    monkeypatch.setenv("LLM_ROUTER_AUTH_VAULT_ROLE_ID", "role-1")
    monkeypatch.setenv("LLM_ROUTER_AUTH_VAULT_SECRET_ID", "sec-1")

    captured = {}

    class _FakeStore:
        async def create_key(self, record):
            return "sk-vault-fake"

    def _fake_factory(store_type="memory", **kwargs):
        captured["store_type"] = store_type
        captured["kwargs"] = kwargs
        return _FakeStore(), None

    monkeypatch.setattr(ks, "create_key_store", _fake_factory)

    assert AuthCommand.run(["key", "generate", "--store", "vault"]) == 0
    assert captured["store_type"] == "vault"
    assert captured["kwargs"] == {
        "addr": "http://vault:8200",
        "mount_path": "secret/data/keys",
        "auth_method": "approle",
        "role_id": "role-1",
        "secret_id": "sec-1",
    }


# ---- top-level main() single-parse entry point --------------------------


def test_main_dispatches_auth(auth_home, capsys):
    from llm_router_cli.cli import main

    assert main(["auth", "key", "generate"]) == 0
    capsys.readouterr()
    assert main(["auth", "key", "list"]) == 0
    assert main(["auth", "rate-limit", "list"]) == 0
    assert main([]) == 0


# ---- --verbose ----------------------------------------------------------


def test_key_generate_help_has_verbose(capsys):
    assert AuthCommand.run(["key", "generate", "--help"]) == 0
    assert "--verbose" in capsys.readouterr().out


def test_key_list_help_has_verbose(capsys):
    assert AuthCommand.run(["key", "list", "--help"]) == 0
    assert "--verbose" in capsys.readouterr().out


def test_generate_verbose_logs_store_but_never_the_key(auth_home, capsys, caplog):
    assert AuthCommand.run(["key", "generate", "--verbose"]) == 0
    out_lines = capsys.readouterr().out.splitlines()
    # stdout: the generated key is on the line after the "Generated key ..." header
    key_line = next(
        i for i, line in enumerate(out_lines) if line.startswith("Generated key")
    )
    plaintext_key = out_lines[key_line + 1].strip()
    assert plaintext_key, "expected a generated key on stdout"

    log_text = "\n".join(r.getMessage() for r in caplog.records)
    # diagnostics: store backend + the (masked) store call are visible
    assert "Key store backend: memory" in log_text
    assert "create_key" in log_text and "***" in log_text
    # ... but the secret key must never appear in the logs
    assert plaintext_key not in log_text


def test_key_rotate_verbose_logs_key_id_not_key_material(auth_home, caplog):
    """rotate logs the key *id* (identifier); no key material may reach logs."""
    assert AuthCommand.run(["key", "generate"]) == 0
    kid = _active_key_id(auth_home)
    assert AuthCommand.run(["key", "rotate", kid, "--verbose"]) == 0
    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert f"Rotating key {kid}" in log_text
    assert f"rotate_key('{kid}', 3600)" in log_text
    # key material (plaintext / rotated keys) must never appear in the logs
    assert "sk-llmr-live" not in log_text
