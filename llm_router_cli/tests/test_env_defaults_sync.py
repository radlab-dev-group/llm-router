"""
The mirrored launch defaults must match the production script.

``llm_router_cli.cli.env_defaults.DEFAULT_ENV`` and the ``export`` block of
``run-rest-api-gunicorn.sh`` are two hand-maintained copies of the same
launch configuration: the CLI's ``server start`` applies the Python mirror
with :func:`~llm_router_cli.cli.env_defaults.apply_default_env`, while the
shell wrapper bakes the same defaults into the environment.  Nothing forced
the two to agree, and they already drifted once (``LLM_ROUTER_IN_DEBUG``:
``1`` in the mirror, ``0`` in the script and the Dockerfile).

The drift guard is a test, not a workflow: it parses the script's
``export VAR=${VAR:-default}`` lines and pins the mirror to them, so a
one-sided edit fails pytest in every matrix cell.
"""

from __future__ import annotations

import re
from pathlib import Path

from llm_router_cli.cli.env_defaults import DEFAULT_ENV

SCRIPT = Path(__file__).resolve().parents[2] / "run-rest-api-gunicorn.sh"

#: ``export FOO=${FOO:-default}``, with the default optionally quoted
#: (``:-"default"``) or empty (``:-""``).  The backreference pins the
#: fallback to the same variable; ``LLM_ROUTER_INSTANCE`` (no ``:-``) and
#: anything not mirrored simply does not match.
_EXPORT_RE = re.compile(r'^export ([A-Z_][A-Z0-9_]*)=\$\{\1:-"?(.*?)"?\}$')


def _script_defaults() -> dict:
    """Parse the ``${VAR:-default}`` defaults out of the shell script."""
    defaults = {}
    for line in SCRIPT.read_text(encoding="utf-8").splitlines():
        match = _EXPORT_RE.match(line)
        if match:
            defaults[match.group(1)] = match.group(2)
    return defaults


def test_the_script_was_parsed_at_all():
    # A regex that silently matches nothing would make every other test here
    # vacuously true.
    assert len(_script_defaults()) > 50


def test_every_mirror_key_exists_in_the_script():
    missing = sorted(set(DEFAULT_ENV) - set(_script_defaults()))
    assert missing == [], (
        f"{SCRIPT.name} no longer carries a default for: {missing} - either "
        "add it there or drop it from DEFAULT_ENV"
    )


def test_mirror_values_match_the_script():
    script = _script_defaults()
    drifted = {
        name: (value, script[name])
        for name, value in DEFAULT_ENV.items()
        if name in script and value != script[name]
    }
    assert drifted == {}, (
        f"DEFAULT_ENV and {SCRIPT.name} disagree: {drifted} - the two copies "
        "of the launch defaults must stay equal"
    )
