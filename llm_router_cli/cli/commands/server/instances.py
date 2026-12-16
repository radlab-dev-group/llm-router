"""
One state tree per concurrently running server instance.

Every instance (``-i NAME`` / ``$LLM_ROUTER_INSTANCE``) gets its own PID
file, run record, daemon log, ``config.env`` overrides, metrics dir and
application log under ``~/.llm-router/instances/NAME``; the built-in
``default`` instance keeps the historical single-instance layout.  Also the
start lock and the port probe that guard ``server start``.
"""

from __future__ import annotations

import argparse
import errno
import os
import re
import socket
import sys
import time

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from llm_router_cli.cli.commands.base import BaseCommand
from llm_router_cli.cli.env_defaults import DEFAULT_LOG_FILENAME

from .runrecord import run_file_for

_STATE_DIR = BaseCommand.STATE_DIR
DEFAULT_PID_FILE = _STATE_DIR / "server.pid"
DEFAULT_LOG_FILE = _STATE_DIR / "server.log"


#: Name of the legacy single-instance layout: its state stays directly in
#: ``~/.llm-router`` (``server.pid`` / ``server.pid.run`` / ``server.log``).
DEFAULT_INSTANCE = "default"

#: Environment variable read when ``--instance`` is not given, so a shell
#: session (or a systemd unit) can pin every command to one instance.
INSTANCE_ENV_VAR = "LLM_ROUTER_INSTANCE"

#: Instance names are used verbatim as state-directory names, so they are
#: restricted to a filesystem-safe slug (no separators, no ``..``).
_INSTANCE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

#: Directory (under ``_STATE_DIR``) holding every named instance's state tree.
_INSTANCES_DIRNAME = "instances"

#: Per-instance lock guarding concurrent ``start`` calls (PID-file creation
#: is not atomic with the ``is it alive?`` check).
_START_LOCK_SUFFIX = "server.start.lock"

#: A start lock older than this is treated as abandoned (a killed ``start``)
#: and broken, so an instance never stays wedged by a crashed CLI run.
_START_LOCK_TIMEOUT_SECONDS = 60

#: Per-instance overrides file, applied between the shell env and the defaults.
_CONFIG_ENV_FILENAME = "config.env"


def instances_dir() -> Path:
    """Return the root of the named-instance state trees."""
    return _STATE_DIR / _INSTANCES_DIRNAME


# -------------------------------------------------------------------------- #
# Instances (one state tree per concurrently running server)
# -------------------------------------------------------------------------- #
@dataclass(frozen=True)
class InstancePaths:
    """Filesystem layout of a single router instance."""

    name: str
    dir: Path
    pid_file: Path
    run_file: Path
    daemon_log: Path
    config_env: Path
    metrics_dir: Path
    #: The application's own log inside the instance dir (``None`` for the
    #: ``default`` instance, which keeps the CWD-relative historical behavior).
    app_log: Optional[Path]
    lock_file: Path

    @property
    def named(self) -> bool:
        """True for every instance except the legacy ``default`` one."""
        return self.name != DEFAULT_INSTANCE

    def ensure_dir(self) -> None:
        """Create the instance state directory (parents included)."""
        self.dir.mkdir(parents=True, exist_ok=True)


def instance_name_from(args: argparse.Namespace) -> str:
    """Resolve the instance name from ``--instance``, env, or the default."""
    name = getattr(args, "instance", None)
    if not name:
        name = os.environ.get(INSTANCE_ENV_VAR)
    return name or DEFAULT_INSTANCE


def resolve_instance(args: argparse.Namespace) -> InstancePaths:
    """
    Build the :class:`InstancePaths` for *args*.

    ``default`` maps onto the historical ``~/.llm-router`` layout so existing
    PID files, scripts and muscle memory keep working; every other name gets
    its own ``~/.llm-router/instances/<name>`` directory (PID file, run
    record, daemon log, ``config.env``, metrics dir and application log).

    Raises:
        ValueError: if the name is not a filesystem-safe slug.
    """
    name = instance_name_from(args)
    if not _INSTANCE_NAME_RE.match(name) or ".." in name:
        raise ValueError(
            f"invalid instance name {name!r}: use 1-64 characters from "
            "letters, digits, '.', '_' or '-' (starting with a letter or "
            "digit), e.g. 'llm-router server start -i dev'"
        )

    if name == DEFAULT_INSTANCE:
        return InstancePaths(
            name=name,
            dir=_STATE_DIR,
            pid_file=DEFAULT_PID_FILE,
            run_file=run_file_for(DEFAULT_PID_FILE),
            daemon_log=DEFAULT_LOG_FILE,
            config_env=_STATE_DIR / _CONFIG_ENV_FILENAME,
            metrics_dir=_STATE_DIR / "metrics" / "prometheus" / "multiproc",
            app_log=None,
            lock_file=_STATE_DIR / _START_LOCK_SUFFIX,
        )

    inst_dir = instances_dir() / name
    pid_file = inst_dir / "server.pid"
    return InstancePaths(
        name=name,
        dir=inst_dir,
        pid_file=pid_file,
        run_file=run_file_for(pid_file),
        daemon_log=inst_dir / "server.log",
        config_env=inst_dir / _CONFIG_ENV_FILENAME,
        metrics_dir=inst_dir / "metrics" / "prometheus" / "multiproc",
        app_log=inst_dir / DEFAULT_LOG_FILENAME,
        lock_file=inst_dir / _START_LOCK_SUFFIX,
    )


def check_port_free(host: str, port: int) -> Optional[str]:
    """
    Return an error message when *port* cannot be bound, else ``None``.

    Two instances on one host must not share a port; binding probes it once
    before any daemon is spawned, so the second ``start`` fails loudly and
    immediately instead of dying silently in the background.
    """
    # Bandit B104 twice below: the probe binds to all interfaces on
    # purpose (that is how a free port is asked for), and the message
    # text merely echoes the host back.
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        probe.bind((host or "0.0.0.0", int(port)))  # nosec B104 - the probe bind
    except OSError as exc:
        if getattr(exc, "errno", None) == errno.EADDRINUSE:
            return (
                f"port {port} is already in use on {host or '0.0.0.0'}"  # nosec B104
            )
        print(f"Warning: could not verify port availability: {exc}", file=sys.stderr)
        return None
    finally:
        probe.close()
    return None


def _remove_quietly(path: Path) -> None:
    """Delete *path* if present, ignoring every error."""
    try:
        Path(path).unlink()
    except OSError:
        pass


def acquire_start_lock(instance: InstancePaths) -> Optional[Path]:
    """
    Take the per-instance start lock; return its path or ``None`` if busy.

    A lock left behind by a killed ``start`` is broken after
    :data:`_START_LOCK_TIMEOUT_SECONDS` so the instance is not stuck forever.
    """
    instance.ensure_dir()
    lock_file = instance.lock_file
    for attempt in (0, 1):
        try:
            fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            if attempt:
                return None
            try:
                age = time.time() - lock_file.stat().st_mtime
            except OSError:
                continue
            if age <= _START_LOCK_TIMEOUT_SECONDS:
                return None
            _remove_quietly(lock_file)
            continue
        except OSError as exc:
            print(f"Warning: cannot create {lock_file}: {exc}", file=sys.stderr)
            return None
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}\n")
        return lock_file
    return None


def release_start_lock(lock_file: Optional[Path]) -> None:
    """
    Release the start lock, but only while it is still ours.

    The lock carries the PID of the ``start`` that took it. A command that is
    on its way out must not delete a lock that a newer ``start`` created in the
    meantime -- that would hand a third one a free pass to spawn a second
    server for the instance.
    """
    if lock_file is None:
        return
    try:
        owner = Path(lock_file).read_text(encoding="utf-8").strip()
    except OSError:
        return
    if owner != str(os.getpid()):
        return
    _remove_quietly(lock_file)


def discover_instances() -> List[InstancePaths]:
    """
    Return every instance that has state on disk (running or not).

    The legacy ``default`` instance counts as discovered only while its PID or
    run record exists (otherwise it is just the shared state directory, not an
    instance the user created). A named instance also survives on disk with
    only its ``config.env``, so deleting its PID file does not lose it.
    """
    found: List[InstancePaths] = []
    default = resolve_instance(argparse.Namespace())
    if default.pid_file.exists() or default.run_file.exists():
        found.append(default)

    root = instances_dir()
    try:
        children = sorted(path for path in root.iterdir() if path.is_dir())
    except OSError:
        children = []
    for child in children:
        name = child.name
        if not _INSTANCE_NAME_RE.match(name) or ".." in name:
            continue
        instance = resolve_instance(argparse.Namespace(instance=name))
        if (
            instance.pid_file.exists()
            or instance.run_file.exists()
            or instance.config_env.exists()
        ):
            found.append(instance)
    return sorted(found, key=lambda item: item.name)


#: How long to wait for SIGTERM before telling the user to use ``--force``.
