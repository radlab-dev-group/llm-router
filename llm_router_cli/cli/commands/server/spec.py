"""
The command surface of ``ServerCommand``: its name, help strings, subparser
dest and the flag tables every mixin reads through ``cls``.
"""

from __future__ import annotations

import os
import sys
import time

import argparse
from pathlib import Path
from typing import Any, ClassVar, Dict, FrozenSet, List, Optional, Tuple

from llm_router_cli.cli.commands.base import BaseCommand
from llm_router_cli.cli.env_defaults import collect_env

from .instances import instance_name_from
from .runrecord import resolve_app_log_path, resolve_models_config_path


class ServerCommandSpec(BaseCommand):
    """Manage the LLM-Router REST API server (start / stop / reload / status / log)."""

    @classmethod
    def build_env_overrides(cls, args: argparse.Namespace) -> Dict[str, str]:
        """
        Map explicitly-given ``start`` flags onto ``LLM_ROUTER_*`` variables.

        Unspecified flags (``None``) are skipped; given flags override the
        shell environment (CLI flag > shell env > script defaults).
        """
        overrides: Dict[str, str] = {}
        for attr, env_key, convert in cls._ENV_OVERRIDES:
            value = getattr(args, attr, None)
            if value is None:
                continue
            if convert == "bool":
                value = "true" if value else "false"
            elif convert is not None:
                value = str(value)
            overrides[env_key] = value
        return overrides

    @classmethod
    def build_run_record(
        cls,
        pid_file: Path,
        log_file: Path,
        cmd: List[str],
        args: argparse.Namespace,
        env: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Build the JSON record describing how the server was started.

        ``env`` holds *every* ``LLM_ROUTER_*`` variable in effect when the
        server was started (defaults + shell env + CLI overrides), i.e. the
        full configuration it runs with. ``env_overrides`` keeps just the
        CLI-flag-provided subset (see :meth:`build_env_overrides`).

        If *env* is ``None`` a live snapshot is taken via
        :func:`collect_env`; callers may pass an explicit mapping (e.g. tests).
        """
        if env is None:
            env = collect_env()
        return {
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "executable": sys.executable,
            "command": cmd,
            "server": os.environ.get("LLM_ROUTER_SERVER_TYPE", "gunicorn"),
            "instance": instance_name_from(args),
            "log_file": str(log_file),
            "app_log_file": resolve_app_log_path(env),
            "models_config": resolve_models_config_path(env),
            "pid_file": str(pid_file),
            "env": env,
            "env_overrides": cls.build_env_overrides(args),
        }

    NAME: ClassVar[str] = "server"
    HELP: ClassVar[str] = (
        "Manage the LLM-Router REST API server "
        "(start/stop/reload/status/log/list/rm-instance)"
    )
    SUBPARSER_DEST: ClassVar[str] = "server_command"

    START_NAME = "start"
    STOP_NAME = "stop"
    RELOAD_NAME = "reload"
    STATUS_NAME = "status"
    LOG_NAME = "log"
    LIST_NAME = "list"
    RM_INSTANCE_NAME = "rm-instance"
    START_HELP = "Start the REST API server in the background (daemon)"
    STOP_HELP = "Stop the running REST API server"
    RELOAD_HELP = "Restart the server (stop it, then start it again)"
    STATUS_HELP = "Show server status (pid, log, launch parameters)"
    LOG_HELP = "Follow the server log (tail -f style, colorized levels)"
    LIST_HELP = "List all known server instances (running or not)"
    RM_INSTANCE_HELP = "Delete a named instance's state directory"

    #: (namespace attribute, environment variable, value converter) pairs
    #: applied when the corresponding flag is given to ``server start``.
    _ENV_OVERRIDES: ClassVar[List[Tuple[str, str, Optional[str]]]] = [
        ("models_config", "LLM_ROUTER_MODELS_CONFIG", None),
        ("debug", "LLM_ROUTER_IN_DEBUG", "str"),
        ("verbose", "LLM_ROUTER_VERBOSE", "str"),
        ("no_warn_probe_retries", "LLM_ROUTER_NO_WARN_PROBE_RETRIES", "bool"),
        ("lb_strategy", "LLM_ROUTER_BALANCE_STRATEGY", None),
        ("default_lang", "LLM_ROUTER_DEFAULT_EP_LANGUAGE", None),
        ("auth", "LLM_ROUTER_AUTH_ENABLED", "bool"),
        ("redis_host", "LLM_ROUTER_REDIS_HOST", None),
        ("redis_port", "LLM_ROUTER_REDIS_PORT", "str"),
        ("redis_db", "LLM_ROUTER_REDIS_DB", "str"),
        ("redis_password", "LLM_ROUTER_REDIS_PASSWORD", None),
        ("auth_redis_host", "LLM_ROUTER_AUTH_REDIS_HOST", None),
        ("auth_redis_port", "LLM_ROUTER_AUTH_REDIS_PORT", "str"),
        ("auth_redis_db", "LLM_ROUTER_AUTH_REDIS_DB", "str"),
        ("auth_redis_password", "LLM_ROUTER_AUTH_REDIS_PASSWORD", None),
        # Bind target and engine, so ``--save-config`` can also remember where
        # (and how) an instance was last launched.
        ("server", "LLM_ROUTER_SERVER_TYPE", None),
        ("host", "LLM_ROUTER_SERVER_HOST", None),
        ("port", "LLM_ROUTER_SERVER_PORT", "str"),
    ]

    _LB_STRATEGIES = [
        "balanced",
        "weighted",
        "first_available",
        "first_available_optim",
        "first_available_optim_nworkers",
    ]

    #: Engines accepted by ``start --server`` (also validated when ``reload``
    #: replays the flags of a previous launch).
    _SERVER_TYPES: ClassVar[List[str]] = ["gunicorn", "waitress", "flask"]

    #: ``start`` flags whose value argparse parses as an int.
    _NUMERIC_FLAGS: ClassVar[FrozenSet[str]] = frozenset(
        {
            "debug",
            "port",
            "redis_port",
            "redis_db",
            "auth_redis_port",
            "auth_redis_db",
        }
    )

    #: ``start`` flags that are a bare switch: recorded in the environment but
    #: replayed on the command line without a value.
    _VALUELESS_FLAGS: ClassVar[FrozenSet[str]] = frozenset(
        {"verbose", "no_warn_probe_retries"}
    )

    #: ``start`` flags that argparse restricts to ``0``/``1``.
    _BOOL_FLAGS: ClassVar[FrozenSet[str]] = frozenset({"debug", "auth"})

    #: Reverse of :attr:`_ENV_OVERRIDES` used by ``reload`` to rebuild the
    #: ``start`` command line from a run record:
    #: environment variable -> (flag, namespace attribute, converter).
    _RELOAD_FLAGS: ClassVar[Dict[str, Tuple[str, str, Optional[str]]]] = {
        env_key: (f"--{attr.replace('_', '-')}", attr, convert)
        for attr, env_key, convert in _ENV_OVERRIDES
    }
