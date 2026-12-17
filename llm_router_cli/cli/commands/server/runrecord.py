"""
Run-record helpers (``<pidfile>.run`` next to the PID file) and the
log-path resolution they carry.
"""

from __future__ import annotations

import argparse
import json

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional

from llm_router_cli.cli.env_defaults import DEFAULT_LOG_FILENAME

if TYPE_CHECKING:
    from .instances import InstancePaths


def run_file_for(pid_file: Path) -> Path:
    """Return the run-record path derived from *pid_file* (e.g. ``server.pid.run``)."""
    pid_file = Path(pid_file)
    return pid_file.parent / (pid_file.name + ".run")


def write_run_file(path: Path, record: Dict[str, Any]) -> None:
    """Write *record* as pretty-printed JSON to *path*."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def read_run_file(path: Path) -> Optional[Dict[str, Any]]:
    """Load the run record from *path*; ``None`` if missing or corrupt."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def resolve_app_log_path(env: Dict[str, Any]) -> str:
    """
    Absolute path of the application's own (rotating) log file.

    ``LLM_ROUTER_LOG_FILENAME`` is often just a file name with no directory
    part; the server then creates it in the CWD from which it was launched,
    so the recorded path must be anchored to :func:`Path.cwd` to point at the
    real file.
    """
    name = env.get("LLM_ROUTER_LOG_FILENAME") or DEFAULT_LOG_FILENAME
    return anchor_log_name(name)


def anchor_log_name(name: str) -> str:
    """Anchor a bare log file name to the CWD; keep absolute paths as-is."""
    path = Path(name).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return str(path)


def resolve_instance_app_log(
    instance: InstancePaths, value: Optional[str], create: bool = True
) -> str:
    """
    Anchor the application-log *value* inside *instance*'s state directory.

    A named instance must never share its application log with another one.
    Launch scripts usually export a bare ``LLM_ROUTER_LOG_FILENAME`` (just
    ``llm-router.log``), which the server resolves against its CWD: every
    instance started from the same directory would then append to one file,
    where two rotating handlers truncate each other and silently lose entries.

    Absolute paths and ``~``-relative ones are honored as given; a relative
    value (bare file name or with subdirectories) is placed under
    :attr:`InstancePaths.dir`, with ``.``/``..`` components dropped so it
    cannot escape the instance tree. An empty *value* selects the instance's
    own default log name. *create* also creates the parent directory.
    """
    fallback = instance.app_log or Path(DEFAULT_LOG_FILENAME)
    if value is None or not str(value).strip():
        path = fallback
    else:
        candidate = Path(str(value)).expanduser()
        if candidate.is_absolute():
            path = candidate
        else:
            parts = [part for part in candidate.parts if part not in (".", "..")]
            path = instance.dir.joinpath(*parts) if parts else fallback
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


def resolve_models_config_path(env: Mapping[str, Any]) -> str:
    """
    Absolute path of the models configuration file.

    ``LLM_ROUTER_MODELS_CONFIG`` is often a path relative to the launch CWD
    (e.g. ``resources/configs/models-config.json``); the server loads it
    from there, so the recorded path is anchored to :func:`Path.cwd`.
    Empty string when the variable is unset.
    """
    name = env.get("LLM_ROUTER_MODELS_CONFIG") or ""
    if not name:
        return ""
    return anchor_log_name(name)


def resolve_start_log_file(
    cli_value: Optional[str],
    shell_log_filename: Optional[str],
    default_log: Optional[Path] = None,
) -> Path:
    """
    Resolve the daemon log file for ``start``.

    An explicit ``--log-file`` wins. Otherwise, if the user exported
    ``LLM_ROUTER_LOG_FILENAME``, that path is used — a bare file name is
    anchored to the CWD, where the server process actually writes its log.
    Only when the variable is unset do we fall back to the per-user default
    under ``~/.llm-router``. ``shell_log_filename`` must be captured *before*
    :func:`apply_default_env` fills in the ``DEFAULT_ENV`` value.

    *default_log* replaces that fallback for named instances, whose daemon log
    lives inside their own state directory.
    """
    if cli_value:
        return Path(cli_value).expanduser()
    if shell_log_filename:
        return Path(anchor_log_name(shell_log_filename))
    if default_log is not None:
        return Path(default_log)
    from .instances import DEFAULT_LOG_FILE

    return DEFAULT_LOG_FILE


def log_file_for(
    args: argparse.Namespace,
    instance: InstancePaths,
    shell_log_filename: Optional[str] = None,
) -> Path:
    """
    Resolve the daemon log for *instance*.

    A named instance never follows the shell's ``LLM_ROUTER_LOG_FILENAME``:
    that variable names the *application's* log, which for a named instance
    lives inside its own state directory. Only the ``default`` instance keeps
    the historical behavior of honoring the shell variable.
    """
    return resolve_start_log_file(
        args.log_file,
        None if instance.named else shell_log_filename,
        instance.daemon_log if instance.named else None,
    )


class RunRecord:
    """
    The ``<pidfile>.run`` JSON document beside a PID file.

    A domain object over the module primitives: actions hold one *RunRecord*
    for the instance they act on instead of juggling the path themselves.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @classmethod
    def for_pid_file(cls, pid_file: Path) -> "RunRecord":
        """The record that lives next to *pid_file*."""
        return cls(run_file_for(pid_file))

    def read(self) -> Dict[str, Any]:
        """The recorded record; ``{}`` when it is missing or corrupt."""
        return read_run_file(self.path) or {}

    def write(self, record: Dict[str, Any]) -> None:
        """Write *record* as pretty-printed JSON."""
        write_run_file(self.path, record)

    def remove(self) -> None:
        """Remove the record (a missing file is not an error)."""
        try:
            self.path.unlink()
        except OSError:
            pass
