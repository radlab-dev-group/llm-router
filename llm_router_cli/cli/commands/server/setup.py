"""
The instance-setup side of ``server``: resolving the target instance and
PID file, applying the start environment, the pre-flight port/config
checks, ``--save-config`` persistence, ``rm-instance`` -- and the shared
helpers (``env_from_record``, ``hint``, ``scope``) every other action
builds on.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from llm_router_cli.cli.config_env import (
    apply_instance_config,
    format_env_value,
    parse_env_file,
    scaffold_config_env,
    update_config_env,
)
from llm_router_cli.cli.env_defaults import (
    apply_default_env,
    apply_recorded_env,
)

from .instances import (
    DEFAULT_INSTANCE,
    InstancePaths,
    check_port_free,
    discover_instances,
    resolve_instance,
)
from .pidfile import PidFile
from .runrecord import (
    read_run_file,
    resolve_instance_app_log,
    resolve_models_config_path,
)
from .spec import ServerCommandSpec


class Setup:
    """Resolve and prepare everything an action needs before it acts."""

    def __init__(self, command: type[ServerCommandSpec]) -> None:
        self._command = command

    def instance(
        self, args: argparse.Namespace
    ) -> Tuple[Optional[InstancePaths], Optional[str]]:
        """Resolve the target instance, or return the validation error."""
        try:
            return resolve_instance(args), None
        except ValueError as exc:
            return None, str(exc)

    def pid_file_for(
        self, args: argparse.Namespace, instance: InstancePaths
    ) -> Path:
        """Explicit ``--pid-file`` wins, else the instance's own PID file."""
        explicit = getattr(args, "pid_file", None)
        if explicit:
            return Path(explicit).expanduser()
        return instance.pid_file

    def hint(self, verb: str, instance: InstancePaths) -> str:
        """Render a copy-pasteable follow-up command for *instance*."""
        suffix = f" -i {instance.name}" if instance.named else ""
        return f"llm-router server {verb}{suffix}"

    def scope(
        self,
        instance: InstancePaths,
    ) -> str:
        """Suffix naming a non-default instance in error/hint messages."""
        return "" if not instance.named else f" for instance '{instance.name}'"

    def all_conflict(
        self,
        args: argparse.Namespace,
    ) -> Optional[str]:
        """Error text when ``--all`` is combined with a single-target option."""
        if getattr(args, "all", False) and (
            getattr(args, "instance", None) or getattr(args, "pid_file", None)
        ):
            return "--all cannot be combined with --instance or --pid-file"
        return None

    def apply_start_env(
        self, args: argparse.Namespace, instance: InstancePaths
    ) -> Optional[str]:
        """
        Build the environment a server for *instance* starts with.

        Order of application (last wins): built-in defaults, the environment
        a reload is restarting (``args.restart_env``, see :meth:`_restart`),
        the shell environment, the instance ``config.env``, explicit CLI
        flags. Named
        instances additionally get their own application log and Prometheus
        multiproc directory, so concurrent instances cannot corrupt each
        other's metrics or logs. A named instance always gets its application
        log inside its state directory, even when the shell exported a bare
        ``LLM_ROUTER_LOG_FILENAME`` (which the server would otherwise resolve
        against the launch CWD and share with every sibling instance).

        Returns the user's own ``LLM_ROUTER_LOG_FILENAME`` (captured before the
        defaults were applied), which the daemon-log resolution still needs.
        """
        instance.ensure_dir()
        if instance.named:
            scaffold_config_env(instance.config_env, instance.name)
        apply_instance_config(parse_env_file(instance.config_env))

        # Below the shell env and config.env, above the defaults: it only
        # stands in for what nothing else says, so a reload cannot resurrect
        # a setting the user has just changed.
        apply_recorded_env(getattr(args, "restart_env", None) or {})

        user_log = os.environ.get("LLM_ROUTER_LOG_FILENAME")
        apply_default_env()
        # Explicit CLI flags win over both the defaults and the shell env.
        os.environ.update(self._command.build_env_overrides(args))

        if instance.named:
            os.environ["LLM_ROUTER_LOG_FILENAME"] = resolve_instance_app_log(
                instance, user_log
            )
            if not os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
                instance.metrics_dir.mkdir(parents=True, exist_ok=True)
                os.environ["PROMETHEUS_MULTIPROC_DIR"] = str(instance.metrics_dir)
        return user_log

    def warn_verbose_requested(
        self,
        args: argparse.Namespace,
    ) -> None:
        """Warn (stderr, non-fatal) that a start turns verbose mode on.

        ``--verbose`` makes the endpoints log **raw, unmasked** request
        parameters, so the log gets PII. A daemon's own startup warning is
        written by the server into the daemon log and never reaches the
        terminal, so the operator is told here as well. Foreground starts need
        no extra line: the server's WARNING is logged to the same console.
        """
        if not getattr(args, "verbose", None):
            return
        print(
            "Warning: verbose mode is ON - endpoints log raw, UNMASKED "
            "request parameters (PII); never use it in production. The same "
            "warning is in the server log.",
            file=sys.stderr,
        )

    def warn_shared_app_log(self, instance: InstancePaths, log_path: str) -> None:
        """Warn (stderr, non-fatal) when another instance shares *log_path*.

        Only a hint: an explicit absolute ``LLM_ROUTER_LOG_FILENAME`` can
        deliberately point two instances at one file, but the usual cause is
        the two of them inheriting the same name and landing in the same
        directory, where their rotating handlers fight over the file.
        """
        if not instance.named or not log_path:
            return
        try:
            resolved = os.path.realpath(log_path)
            others = discover_instances()
        except OSError:  # pragma: no cover - defensive
            return
        for other in others:
            if other.name == instance.name:
                continue
            if PidFile(other.pid_file).alive_pid() is None:
                continue
            other_log = (read_run_file(other.run_file) or {}).get("app_log_file")
            if not other_log:
                continue
            try:
                same_file = os.path.realpath(str(other_log)) == resolved
            except OSError:  # pragma: no cover - defensive
                same_file = False
            if same_file:
                print(
                    f"Warning: instance '{other.name}' is already logging to "
                    f"{log_path}; the two instances will interleave and rotate "
                    "the same file.",
                    file=sys.stderr,
                )
                return

    def check_start_port(
        self, args: argparse.Namespace, instance: InstancePaths
    ) -> Optional[str]:
        """Pre-flight bind test of the port the server is about to use."""
        port_value = args.port
        if port_value is None:
            port_value = os.environ.get("LLM_ROUTER_SERVER_PORT")
        if port_value is None or str(port_value).strip() == "":
            return None
        try:
            port = int(port_value)
        except (TypeError, ValueError):
            return None
        # The 0.0.0.0 fallback is the point: the server is meant to be
        # reachable; B104 flags the literal, not a bind.
        default_host = "0.0.0.0"  # nosec B104 - by design, see above
        host = args.host or os.environ.get("LLM_ROUTER_SERVER_HOST") or default_host
        error = check_port_free(host, port)
        if error is None:
            return None
        return (
            f"{error} (instance '{instance.name}').\n"
            "Use --port/--host or set LLM_ROUTER_SERVER_PORT in "
            f"{instance.config_env}."
        )

    def models_config_source(
        self,
        args: argparse.Namespace,
        instance: InstancePaths,
        shell_models_config: Optional[str],
    ) -> str:
        """
        Name the layer that picked ``LLM_ROUTER_MODELS_CONFIG``.

        Called on the error path only, so parsing the instance ``config.env``
        (which warns on stderr about malformed lines) never costs a healthy
        start.
        """
        if getattr(args, "models_config", None):
            return "--models-config flag"
        if parse_env_file(instance.config_env).get("LLM_ROUTER_MODELS_CONFIG"):
            return f"config.env {instance.config_env}"
        if shell_models_config:
            return "shell environment"
        return "built-in default"

    def models_config_problem(self, path: str) -> str:
        """
        Explain why the models config at *path* cannot be loaded, or ``""``.

        What is accepted mirrors how
        :meth:`llm_router_api.core.model_config.ModelConfig` reads the file: a
        JSON object whose sections are all empty is fine (that simply means
        "no models"), while one with any model defined must have an
        ``active_models`` section.
        """
        if not path:
            return "is not set"
        candidate = Path(path)
        if not candidate.exists():
            return "was not found"
        if not candidate.is_file():
            return "is not a file"
        try:
            with open(candidate, "rt", encoding="utf-8") as handle:
                data = json.load(handle)
        except OSError as exc:
            return f"cannot be read: {exc}"
        except json.JSONDecodeError as exc:
            return f"is not valid JSON: {exc}"
        if not isinstance(data, dict):
            return "must contain a JSON object"
        if (not data or any(data.values())) and "active_models" not in data:
            return "has no 'active_models' section"
        return ""

    def check_models_config(
        self,
        args: argparse.Namespace,
        instance: InstancePaths,
        shell_models_config: Optional[str],
    ) -> Optional[str]:
        """
        Pre-flight check of the models config the server is about to load.

        A daemon publishes its PID *before* execing the server, so a missing
        or broken models config would otherwise be reported as a successful
        start with the real failure buried in the daemon log (see
        :meth:`models_config_problem` for what counts as loadable).

        Returns the error text, or ``None`` when the server can start.
        """
        path = resolve_models_config_path(os.environ)
        reason = self.models_config_problem(path)
        if not reason:
            return None

        source = self.models_config_source(args, instance, shell_models_config)

        # Remove instance when no config is found
        self.rm_instance(args=args, instance=instance)

        return (
            f"models config {reason}: "
            f"{path or 'LLM_ROUTER_MODELS_CONFIG'} (instance "
            f"'{instance.name}').\n"
            f"Source: {source}.\n"
            "Create the file, pass --models-config PATH, set "
            f"LLM_ROUTER_MODELS_CONFIG in {instance.config_env}, "
            "or use --no-config-check to start anyway."
        )

    def save_config(self, args: argparse.Namespace, instance: InstancePaths) -> None:
        """
        Persist this command line's flags into the instance ``config.env``.

        Only flags actually given here are written (see
        :meth:`build_env_overrides`), so a later plain ``start -i NAME``
        relaunches the instance with the same settings. Values are stored
        verbatim — a Redis password included, which is why the file is kept
        mode 0600 — while only the *names* of the keys are echoed.

        Everything is best-effort: a state directory that cannot be written
        produces a warning, never a failed start.
        """
        overrides = self._command.build_env_overrides(args)
        values: Dict[str, str] = {}
        for key, value in overrides.items():
            if format_env_value(value) is None:
                print(
                    f"Warning: not saving {key}: the value cannot be written "
                    f"to {instance.config_env}",
                    file=sys.stderr,
                )
                continue
            values[key] = value
        if not values:
            if not overrides:
                print(
                    "--save-config: nothing to save; only flags given on "
                    "this command line are persisted."
                )
            return
        try:
            scaffold_config_env(instance.config_env, instance.name)
            changed, unchanged = update_config_env(instance.config_env, values)
        except OSError as exc:
            print(
                f"Warning: cannot update {instance.config_env}: {exc}",
                file=sys.stderr,
            )
            return
        if changed:
            print(f"Saved {len(changed)} setting(s) to {instance.config_env}:")
            for key in changed:
                print(f"  {key}")
            if unchanged:
                print(f"  ({len(unchanged)} already up to date)")
        else:
            print(
                f"{instance.config_env} already up to date "
                f"({len(unchanged)} setting(s))"
            )

    def env_from_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Best-effort env mapping from *record* (``env`` else ``env_overrides``)."""
        env = record.get("env")
        if env is None:
            env = record.get("env_overrides")
        return dict(env) if isinstance(env, dict) else {}

    def rm_instance(
        self, args: argparse.Namespace, instance: Optional[InstancePaths] = None
    ) -> int:
        """Delete a named instance's state directory (must not be running)."""
        try:
            instance = instance or resolve_instance(
                argparse.Namespace(instance=args.name)
            )
        except ValueError as exc:
            return self._command.fail(str(exc))

        if instance.name == DEFAULT_INSTANCE:
            return self._command.fail(
                f"{DEFAULT_INSTANCE} is the built-in instance and cannot "
                "be removed"
            )

        pid = PidFile(instance.pid_file).alive_pid()
        if pid is not None:
            return self._command.fail(
                f"instance '{instance.name}' is running (pid={pid}). "
                f"Stop it first: {self.hint('stop', instance)}"
            )
        if not instance.dir.is_dir():
            return self._command.fail(f"no such instance: {instance.name}")

        shutil.rmtree(instance.dir)
        print(f"Removed instance '{instance.name}' ({instance.dir})")
        return 0
