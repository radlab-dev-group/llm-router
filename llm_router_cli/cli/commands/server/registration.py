"""
The argparse wiring: shared flags and the ``register_children`` subparser
tree of every server subcommand.
"""

from __future__ import annotations

import argparse

from typing import Any

from .instances import (
    DEFAULT_INSTANCE,
    DEFAULT_LOG_FILE,
    DEFAULT_PID_FILE,
    INSTANCE_ENV_VAR,
    instances_dir,
)
from .spec import ServerCommandSpec


class Registration:
    """Wire the ``server`` subparser tree of one command class."""

    def __init__(self, command: type[ServerCommandSpec]) -> None:
        self._command = command

    def _add_pid_file_arg(self, p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--pid-file",
            default=None,
            help=(
                "PID file location (default: the instance's own file, "
                f"{DEFAULT_PID_FILE} for the '{DEFAULT_INSTANCE}' instance)"
            ),
        )

    def _add_instance_arg(self, p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "-i",
            "--instance",
            metavar="NAME",
            default=None,
            help=(
                "Server instance to act on (default: "
                f"'{DEFAULT_INSTANCE}', or ${INSTANCE_ENV_VAR} when set). "
                "Each instance keeps its own state under "
                f"{instances_dir()}/<NAME>"
            ),
        )

    def _add_color_arg(self, p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--color",
            choices=["auto", "always", "never"],
            default="auto",
            help="Colorize output (auto = only on a TTY, default: %(default)s)",
        )

    def register(self, subparsers: "argparse._SubParsersAction[Any]") -> None:
        """Register the server sub-commands (incl. list / rm-instance)."""
        start = subparsers.add_parser(
            self._command.START_NAME, help=self._command.START_HELP
        )
        start.add_argument(
            "--foreground",
            action="store_true",
            help="Run in the foreground instead of daemonizing (for debugging).",
        )
        start.add_argument(
            "--log-file",
            default=None,
            help=(
                "Daemon console log (default: LLM_ROUTER_LOG_FILENAME if set "
                "in the shell, else the instance's daemon log, "
                f"{DEFAULT_LOG_FILE} for the '{DEFAULT_INSTANCE}' instance). "
                "Not written in --foreground mode, where the server logs to "
                "the terminal; the application's own log always lives in the "
                "instance directory"
            ),
        )
        start.add_argument(
            "--server",
            choices=self._command._SERVER_TYPES,
            default=None,
            help="WSGI server engine (default: LLM_ROUTER_SERVER_TYPE or gunicorn)",
        )
        start.add_argument("--host", default=None, help="Interface to bind to")
        start.add_argument("--port", type=int, default=None, help="Port number")
        start.add_argument(
            "--no-port-check",
            action="store_true",
            help="Skip the port-availability check before spawning.",
        )
        start.add_argument(
            "--no-config-check",
            action="store_true",
            help="Skip the models-config file check before spawning.",
        )
        start.add_argument(
            "--no-warn-probe-retries",
            action="store_true",
            default=None,
            help=(
                "Probe health-check and keep-alive targets with a single "
                "connection attempt, so unreachable providers no longer "
                "produce repeated urllib3 'Retrying ... after connection "
                "broken' warnings (LLM_ROUTER_NO_WARN_PROBE_RETRIES). Real "
                "request traffic keeps its connection retry."
            ),
        )
        start.add_argument(
            "--save-config",
            action="store_true",
            help=(
                "Save the flags given on this command line into the "
                "instance's config.env, so a later plain 'start' reuses "
                "them. Values are written verbatim (the file is kept mode "
                "0600); only key names are printed."
            ),
        )
        # Environment overrides (CLI flag > shell env > script defaults)
        start.add_argument(
            "--models-config",
            default=None,
            help="Models config JSON path (LLM_ROUTER_MODELS_CONFIG)",
        )
        start.add_argument(
            "--debug",
            type=int,
            choices=[0, 1],
            default=None,
            help="Enable (1) or disable (0) debug mode (LLM_ROUTER_IN_DEBUG)",
        )
        start.add_argument(
            "--verbose",
            action="store_const",
            const=1,
            default=None,
            help="Log raw, UNMASKED request params (LLM_ROUTER_VERBOSE). "
            "Never use in production: it prints PII to the log and "
            "delays the server startup.",
        )
        start.add_argument(
            "--lb-strategy",
            choices=self._command._LB_STRATEGIES,
            default=None,
            help="Routing/balance strategy (LLM_ROUTER_BALANCE_STRATEGY)",
        )
        start.add_argument(
            "--default-lang",
            default=None,
            help=(
                "Default endpoint language, e.g. 'pl' "
                "(LLM_ROUTER_DEFAULT_EP_LANGUAGE)"
            ),
        )
        start.add_argument(
            "--auth",
            type=int,
            choices=[0, 1],
            default=None,
            help="Enable (1) or disable (0) API-key auth (LLM_ROUTER_AUTH_ENABLED)",
        )
        start.add_argument(
            "--redis-host", default=None, help="Redis host (LLM_ROUTER_REDIS_HOST)"
        )
        start.add_argument(
            "--redis-port",
            type=int,
            default=None,
            help="Redis port (LLM_ROUTER_REDIS_PORT)",
        )
        start.add_argument(
            "--redis-db",
            type=int,
            default=None,
            help="Redis DB index (LLM_ROUTER_REDIS_DB)",
        )
        start.add_argument(
            "--redis-password",
            default=None,
            help="Redis password (LLM_ROUTER_REDIS_PASSWORD)",
        )
        start.add_argument(
            "--auth-redis-host",
            default=None,
            help="Auth key-store Redis host (LLM_ROUTER_AUTH_REDIS_HOST)",
        )
        start.add_argument(
            "--auth-redis-port",
            type=int,
            default=None,
            help="Auth key-store Redis port (LLM_ROUTER_AUTH_REDIS_PORT)",
        )
        start.add_argument(
            "--auth-redis-db",
            type=int,
            default=None,
            help="Auth key-store Redis DB (LLM_ROUTER_AUTH_REDIS_DB)",
        )
        start.add_argument(
            "--auth-redis-password",
            default=None,
            help="Auth key-store Redis password (LLM_ROUTER_AUTH_REDIS_PASSWORD)",
        )
        self._add_pid_file_arg(start)
        self._add_instance_arg(start)

        stop = subparsers.add_parser(
            self._command.STOP_NAME, help=self._command.STOP_HELP
        )
        stop.add_argument(
            "--force",
            action="store_true",
            help="Skip the SIGTERM grace period and send SIGKILL instead.",
        )
        stop.add_argument(
            "--all",
            action="store_true",
            help="Stop every known instance instead of a single one.",
        )
        self._add_pid_file_arg(stop)
        self._add_instance_arg(stop)

        reload = subparsers.add_parser(
            self._command.RELOAD_NAME, help=self._command.RELOAD_HELP
        )
        reload.add_argument(
            "--force",
            action="store_true",
            help="Skip the SIGTERM grace period when stopping (send SIGKILL).",
        )
        reload.add_argument(
            "--graceful",
            action="store_true",
            help=(
                "Only send SIGHUP to the running master, so Gunicorn recycles "
                "its workers without a restart (no stop, no new process)."
            ),
        )
        self._add_pid_file_arg(reload)
        self._add_instance_arg(reload)

        status = subparsers.add_parser(
            self._command.STATUS_NAME, help=self._command.STATUS_HELP
        )
        self._add_pid_file_arg(status)
        self._add_instance_arg(status)
        self._add_color_arg(status)
        status.add_argument(
            "--show-env",
            action="store_true",
            help="Show the environment section (hidden by default).",
        )
        status.add_argument(
            "--all",
            action="store_true",
            help="Report every known instance instead of a single one.",
        )

        log = subparsers.add_parser(
            self._command.LOG_NAME, help=self._command.LOG_HELP
        )
        log.add_argument(
            "--log-file",
            default=None,
            help=(
                "Explicit log file to follow. Default: the application's own "
                "log (LLM_ROUTER_LOG_FILENAME from the run record, or from "
                "the shell anchored to the instance directory for a named "
                f"instance); e.g. pass {DEFAULT_LOG_FILE} to follow the "
                "daemon's console log"
            ),
        )
        log.add_argument(
            "--lines",
            type=int,
            default=20,
            help="Number of initial lines to show, 0 for none (default: %(default)s)",
        )
        log.add_argument(
            "--no-follow",
            action="store_true",
            help="Show the initial tail and exit (no -f style following).",
        )
        self._add_pid_file_arg(log)
        self._add_color_arg(log)
        self._add_instance_arg(log)

        instances = subparsers.add_parser(
            self._command.LIST_NAME, help=self._command.LIST_HELP
        )
        instances.add_argument(
            "--json",
            action="store_true",
            help="Print the instance list as JSON (for scripting).",
        )
        self._add_color_arg(instances)

        rm_instance = subparsers.add_parser(
            self._command.RM_INSTANCE_NAME, help=self._command.RM_INSTANCE_HELP
        )
        rm_instance.add_argument(
            "name",
            help=(
                "Name of the instance to delete (its directory under "
                f"{instances_dir()})"
            ),
        )
