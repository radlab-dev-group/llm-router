"""
The start/stop/reload actions: daemonization, the graceful stop with its
worker walk, and the reload that replays a previous launch.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess  # nosec B404 - a server launcher shells out by trade
import sys

from pathlib import Path
from typing import Any, Dict, List, Optional

from .instances import (
    InstancePaths,
    acquire_start_lock,
    discover_instances,
    release_start_lock,
)
from .logtail import tail_lines
from .pidfile import PidFile
from .proctree import ProcessTree, TrackedPid, _has_exited
from .runrecord import RunRecord, log_file_for
from .setup import Setup
from .spec import ServerCommandSpec
from .status import _FALSE_TOKENS, _TRUE_TOKENS, StatusView

#: Grace windows for the stop/reload walks (seconds).
_STOP_GRACE_SECONDS = 15

#: Grace for a worker that ignored the master's SIGTERM.
_WORKER_GRACE_SECONDS = 5

#: Poll interval when a SIGKILL must land.
_KILL_POLL_SECONDS = 5

#: Time a freshly forked daemon gets to write its PID file before it is
#: considered dead.
_DAEMON_START_GRACE = 1.5


def _redirect_stdio(log_file: Path) -> None:
    """Point stdin at /dev/null and stdout/stderr at *log_file* (append)."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()

    log_fd = os.open(str(log_file), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    devnull_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull_fd, sys.stdin.fileno())
    os.dup2(log_fd, sys.stdout.fileno())
    os.dup2(log_fd, sys.stderr.fileno())
    os.close(devnull_fd)
    if log_fd > 2:
        os.close(log_fd)


class Lifecycle:
    """Start, stop and reload one instance's server."""

    def __init__(self, command: type[ServerCommandSpec]) -> None:
        self._command = command
        self._setup = Setup(command)
        self._view = StatusView(command)

    def start(self, args: argparse.Namespace) -> int:
        """Start the API server (daemonized by default)."""
        instance, error = self._setup.instance(args)
        if error:
            return self._command.fail(error)
        assert instance is not None
        pid_file = self._setup.pid_file_for(args, instance)

        alive = PidFile(pid_file).alive_pid()
        if alive is not None:
            return self._command.fail(
                f"a server is already running{self._setup.scope(instance)} "
                f"(pid={alive}, "
                f"pid file: {pid_file}).\n"
                f"Use '{self._setup.hint('reload', instance)}' or "
                f"'{self._setup.hint('stop', instance)}'."
            )

        # The lock closes the race between "is it alive?" and "write the PID":
        # two concurrent ``start`` calls for one instance must not both spawn.
        lock = acquire_start_lock(instance)
        if lock is None:
            return self._command.fail(
                f"a start is already in progress for instance "
                f"'{instance.name}'; retry in a moment"
            )
        try:
            # Captured before the defaults land in os.environ, so the error
            # message can still name the layer the value really came from.
            shell_models_config = os.environ.get("LLM_ROUTER_MODELS_CONFIG")
            shell_log_filename = self._setup.apply_start_env(args, instance)
            self._setup.warn_shared_app_log(
                instance, os.environ.get("LLM_ROUTER_LOG_FILENAME", "")
            )
            if not args.foreground:
                self._setup.warn_verbose_requested(args)

            if not args.no_config_check:
                config_error = self._setup.check_models_config(
                    args, instance, shell_models_config
                )
                if config_error is not None:
                    return self._command.fail(config_error)

            cmd = [sys.executable, "-m", "llm_router_api.rest_api"]
            if args.host is not None:
                cmd += ["--host", args.host]
            if args.port is not None:
                cmd += ["--port", str(args.port)]

            if not args.no_port_check:
                port_error = self._setup.check_start_port(args, instance)
                if port_error is not None:
                    return self._command.fail(port_error)

            if args.save_config:
                self._setup.save_config(args, instance)

            if args.foreground:
                return self.run_foreground(
                    args,
                    instance,
                    pid_file,
                    cmd,
                    log_file_for(args, instance, shell_log_filename),
                    lock=lock,
                )

            return self.run_daemon(
                args,
                instance,
                pid_file,
                cmd,
                log_file_for(args, instance, shell_log_filename),
            )
        finally:
            release_start_lock(lock)

    def run_foreground(
        self,
        args: argparse.Namespace,
        instance: InstancePaths,
        pid_file: Path,
        cmd: List[str],
        log_file: Path,
        *,
        lock: Optional[Path] = None,
    ) -> int:
        """Run the server as a child of the CLI until it exits."""
        # Keep the PID file and run record in sync in foreground mode too,
        # so ``server status`` / ``server stop`` work exactly like for a
        # daemonized server.
        RunRecord.for_pid_file(pid_file).write(
            self._command.build_run_record(pid_file, log_file, cmd, args)
        )
        # Long-lived foreground process: its lifetime is owned by the
        # surrounding try/finally (PID + run-record cleanup), so a context
        # manager (which would wait) is wrong here.
        # pylint: disable-next=consider-using-with
        proc = subprocess.Popen(
            cmd
        )  # nosec B603 - our own argv, not untrusted input
        PidFile(pid_file).write(proc.pid)
        # The lock exists to close the gap between "is it alive?" and "write
        # the PID"; now that the PID is out, holding it would keep the instance
        # locked for the whole life of a foreground server and make a later
        # ``reload`` (which starts as soon as this one is stopped) read its own
        # instance as "a start is already in progress".
        release_start_lock(lock)
        print(
            f"Running in foreground (pid={proc.pid}).\n"
            f"  stop: {self._setup.hint('stop', instance)}  (or Ctrl-C)",
            flush=True,
        )
        try:
            return proc.wait()
        finally:
            # A reload that already started the next server owns the files by
            # now; only the process that wrote them may take them away.
            if PidFile(pid_file).read() == proc.pid:
                PidFile(pid_file).remove()
                RunRecord.for_pid_file(pid_file).remove()

    def log_tail(self, log_file: Path, n: int = 15) -> str:
        """
        Return the last *n* lines of *log_file*, indented for a CLI error.

        A daemon that dies during import leaves its traceback only in the
        daemon log, which nobody looks at from a shell. Echoing the tail turns
        "started successfully" into an actionable message. A missing or
        unreadable log is not worth a second error, so it yields an empty
        string and the caller keeps its own message.
        """
        try:
            with open(log_file, "rt", encoding="utf-8", errors="replace") as fh:
                lines = tail_lines(fh, n)
        except OSError:
            return ""
        if not lines:
            return ""
        formatted = []
        for line in lines:
            if not line.endswith("\n"):
                line += "\n"
            formatted.append(f"  {line}")
        return "\n  last log lines:\n" + "".join(formatted)

    def run_daemon(
        self,
        args: argparse.Namespace,
        instance: InstancePaths,
        pid_file: Path,
        cmd: List[str],
        log_file: Path,
    ) -> int:
        """
        Spawn the classic double-fork daemon and report its PID.

        The start lock stays with the caller: it is released by the ``finally``
        of :meth:`start`, once the daemon has published its PID here.
        """
        log_file.parent.mkdir(parents=True, exist_ok=True)

        # Record the launch parameters next to the PID file so
        # ``server status`` can show them later.
        RunRecord.for_pid_file(pid_file).write(
            self._command.build_run_record(pid_file, log_file, cmd, args)
        )

        # Daemon mode: classic double-fork. The parent (CLI) waits for the
        # daemon to publish its PID and reports it; the daemon then execs
        # the server, so the PID file keeps pointing at the Gunicorn master.
        if os.fork() > 0:
            # The lock is kept until the daemon has published its PID, so a
            # concurrent ``start`` can neither pass the "is it alive?" check
            # here nor find the instance free while the daemon is still booting.
            pid = PidFile(pid_file).wait_for()
            if pid is None:
                return self._command.fail(
                    f"the daemon did not start. Check the log file: "
                    f"{log_file}{self.log_tail(log_file)}"
                )
            if PidFile(pid_file).wait_gone(pid, _DAEMON_START_GRACE):
                PidFile(pid_file).remove()
                RunRecord.for_pid_file(pid_file).remove()
                return self._command.fail(
                    f"the server exited immediately after starting "
                    f"(pid={pid}).\n  log: {log_file}{self.log_tail(log_file)}"
                )
            print(
                f"Server started (pid={pid}).\n"
                f"  log:    {log_file}\n"
                f"  pid:    {pid_file}\n"
                f"  stop:   {self._setup.hint('stop', instance)}\n"
                f"  reload: {self._setup.hint('reload', instance)}"
            )
            return 0

        # Child: the start lock belongs to the CLI process, and neither this
        # fork nor the daemon it spawns can take it away -- the lock records
        # the PID of whoever acquired it, and that is not a descendant.
        os.setsid()
        if os.fork() > 0:
            os._exit(0)

        # Grandchild: the new daemon process.
        _redirect_stdio(log_file)
        PidFile(pid_file).write(os.getpid())
        os.execvpe(
            sys.executable, cmd, os.environ
        )  # nosec B606 - re-exec our own argv
        return 127  # pragma: no cover - execvpe never returns

    def _survivor_message(self, pid: int, survivors: List[TrackedPid]) -> None:
        """Report processes that outlived the server and may still hold a port."""
        pids = ", ".join(str(item.pid) for item in survivors)
        print(
            f"Server (pid={pid}) left process(es) {pids} alive; the port may "
            "still be in use.",
            file=sys.stderr,
        )

    def stop_instance(self, pid_file: Path, force: bool) -> int:
        """
        Stop the single server recorded in *pid_file*, forks included.

        Waiting for the master process alone is not enough: its workers inherit
        the listening socket, so a fork that outlives it keeps the port bound
        and the next ``start`` (``reload``) fails on ``EADDRINUSE``. Success
        here means the whole process tree is gone, and the state files are
        removed only once that is true.
        """
        pid = PidFile(pid_file).alive_pid()
        if pid is None:
            print(
                f"No running server found (pid file: {pid_file}).",
                file=sys.stderr,
            )
            return 1

        # The tree is only findable through its parent while the master lives,
        # so it has to be sampled before the first signal.
        tree = ProcessTree.capture(pid)

        if force:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            tree.signal(signal.SIGKILL)
            # ``start_ticks`` is left out for the master: the PID alone is what
            # the PID file ever claimed, so that is what gets waited for.
            tracked = [TrackedPid(pid, None), *tree.children]
            if not ProcessTree.wait_gone(tracked, _KILL_POLL_SECONDS):
                self._survivor_message(
                    pid, [item for item in tracked if item.still_same()]
                )
                return 1
        else:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            tree.signal(signal.SIGTERM)
            tree.wait_master_gone(pid, _STOP_GRACE_SECONDS)
            if not _has_exited(pid):
                print(
                    f"Server (pid={pid}) did not exit within "
                    f"{_STOP_GRACE_SECONDS}s; retry with --force to SIGKILL.",
                    file=sys.stderr,
                )
                return 1
            survivors = tree.stop_orphaned_workers(
                _WORKER_GRACE_SECONDS, _KILL_POLL_SECONDS
            )
            if survivors:
                self._survivor_message(pid, survivors)
                return 1

        PidFile(pid_file).remove()
        RunRecord.for_pid_file(pid_file).remove()
        print(f"Server stopped (pid={pid}).")
        return 0

    def stop_all(self, args: argparse.Namespace) -> int:
        """Stop every discovered instance (one that has state on disk)."""
        instances = discover_instances()
        if not instances:
            print("No running server found (no instances).", file=sys.stderr)
            return 1

        code = 0
        for instance in reversed(instances):
            pid = PidFile(instance.pid_file).alive_pid()
            if pid is None:
                print(f"not running: {instance.name}")
                continue
            print(f"stopping {instance.name} (pid={pid}) ...", flush=True)
            if self.stop_instance(instance.pid_file, args.force) != 0:
                print(f"  failed: {instance.name}", file=sys.stderr)
                code = 1
        return code

    def stop(self, args: argparse.Namespace) -> int:
        """Stop one instance, or every known one with ``--all``."""
        conflict = self._setup.all_conflict(args)
        if conflict:
            return self._command.fail(conflict)
        if getattr(args, "all", False):
            return self.stop_all(args)

        instance, error = self._setup.instance(args)
        if error:
            return self._command.fail(error)
        assert instance is not None
        return self.stop_instance(
            self._setup.pid_file_for(args, instance), args.force
        )

    def restart_tokens(self, record: Dict[str, Any]) -> List[str]:
        """
        Rebuild the ``start`` flags of a previous launch from its run record.

        Only the flags the original command line carried (``env_overrides``)
        are replayed: ``start`` applies the built-in defaults, the shell
        environment and the instance ``config.env`` again on its own, so an
        edit made to ``config.env`` still takes effect on a reload.
        ``--models-config`` comes from the record's absolute path, which keeps
        pointing at the file the running server actually loaded even when the
        reload is issued from a different directory.
        """
        overrides = record.get("env_overrides")
        if not isinstance(overrides, dict):
            overrides = {}

        tokens: List[str] = []
        for env_key, value in overrides.items():
            entry = self._command._RELOAD_FLAGS.get(str(env_key))
            if entry is None or env_key == "LLM_ROUTER_MODELS_CONFIG":
                continue
            flag, attr, convert = entry
            token = self.flag_token(attr, convert, value)
            if token is None:
                continue
            tokens.append(flag)
            if token:
                tokens.append(token)

        models_config = record.get("models_config") or overrides.get(
            "LLM_ROUTER_MODELS_CONFIG"
        )
        if models_config:
            tokens += ["--models-config", str(models_config)]
        return tokens

    def flag_token(
        self, attr: str, convert: Optional[str], value: Any
    ) -> Optional[str]:
        """
        Render a recorded environment *value* as the token of its ``start`` flag.

        ``None`` drops the flag, ``""`` stands for a valueless one
        (``--verbose``). Every value is checked against what the flag itself
        accepts, so a stale or hand-edited run record degrades into "flag
        omitted" instead of an argparse error after the server is already down.
        """
        text = str(value).strip()
        lowered = text.lower()
        if attr in self._command._VALUELESS_FLAGS:
            return "" if lowered in _TRUE_TOKENS else None
        if attr == "server":
            return text if text in self._command._SERVER_TYPES else None
        if attr == "lb_strategy":
            return text if text in self._command._LB_STRATEGIES else None
        if convert == "bool":
            if lowered in _TRUE_TOKENS:
                return "1"
            return "0" if lowered in _FALSE_TOKENS else None
        if not text:
            return None
        if attr in self._command._NUMERIC_FLAGS and not text.isdigit():
            return None
        if attr in self._command._BOOL_FLAGS and text not in ("0", "1"):
            return None
        return text

    def restart_argv(
        self,
        instance: InstancePaths,
        pid_file: Path,
        record: Dict[str, Any],
    ) -> List[str]:
        """Build the complete ``server start`` command line that restarts *record*."""
        argv = [self._command.START_NAME, *self.restart_tokens(record)]
        if instance.named:
            # Without the name the restart resolves ``default``: another
            # config.env, another PID file, another log and metrics tree --
            # a second, wrongly configured server next to this instance.
            argv += ["--instance", instance.name]
        if pid_file != instance.pid_file:
            # The instance was addressed through an explicit --pid-file, which
            # the restart has to honor or it would start a second server.
            argv += ["--pid-file", str(pid_file)]
        if record.get("log_file"):
            argv += ["--log-file", str(record["log_file"])]
        return argv

    def restart(
        self,
        instance: InstancePaths,
        pid_file: Path,
        record: Dict[str, Any],
    ) -> int:
        """
        Start the server again with the settings *record* was launched with.

        The namespace comes from the real ``start`` parser, so a restart can
        never drift from what ``server start`` itself accepts.
        """
        argv = self.restart_argv(instance, pid_file, record)
        try:
            start_args = self._command.build_parser().parse_args(argv)
        except SystemExit:  # pragma: no cover - defensive, tokens are validated
            return self._command.fail(
                "reload could not rebuild the start command from "
                f"{RunRecord.for_pid_file(pid_file).path}; start the server "
                f"yourself:\n  llm-router {' '.join(argv)}"
            )
        # Flags replay only what was typed as a flag. A launch that configured
        # itself through LLM_ROUTER_* variables (the run scripts do exactly
        # that) leaves no flag behind, so the recorded environment goes along
        # as the fallback layer of ``apply_start_env``.
        start_args.restart_env = self._setup.env_from_record(record)
        code = self.start(start_args)
        if code != 0:
            print(
                f"Reload incomplete: {instance.name} is stopped. Fix the "
                f"problem and start it again: {self._setup.hint('start', instance)}",
                file=sys.stderr,
            )
        return code

    def reload_graceful(self, pid: int) -> int:
        """Send SIGHUP to the running master (Gunicorn recycles its workers)."""
        try:
            os.kill(pid, signal.SIGHUP)
        except ProcessLookupError:
            return self._command.fail(
                f"the server (pid={pid}) exited before the signal"
            )
        print(
            f"Graceful reload requested: SIGHUP sent to pid={pid}; "
            "Gunicorn is recycling workers."
        )
        return 0

    def reload(self, args: argparse.Namespace) -> int:
        """
        Reload the server: stop the running one, then start it again.

        A restart is the only reload that picks up what Gunicorn cannot:
        another models config, another port or engine, or code changes. The
        flags of the previous launch are replayed from the run record, so the
        server comes back the way it went down. ``--force`` skips the SIGTERM
        grace period, ``--graceful`` keeps the old SIGHUP-only behavior.

        The stop waits for the master *and* its worker forks, because a worker
        outlives the master only while it still holds the inherited listening
        socket -- starting on top of it would fail on ``EADDRINUSE``.
        """
        instance, error = self._setup.instance(args)
        if error:
            return self._command.fail(error)
        assert instance is not None
        pid_file = self._setup.pid_file_for(args, instance)
        pid = PidFile(pid_file).alive_pid()
        if pid is None:
            print(
                f"No running server found (pid file: {pid_file}).\n"
                f"Start one: {self._setup.hint('start', instance)}",
                file=sys.stderr,
            )
            return 1

        if getattr(args, "graceful", False):
            return self.reload_graceful(pid)

        # The run record goes away with the PID file, so the launch settings
        # have to be read while the server is still up.
        record = RunRecord.for_pid_file(pid_file).read()

        # Restarting with a models config that cannot be loaded would take a
        # working instance down for nothing (and a failed start removes a named
        # instance's state directory), so check the recorded path first.
        recorded_config = str(record.get("models_config") or "")
        if recorded_config:
            problem = self._setup.models_config_problem(recorded_config)
            if problem:
                return self._command.fail(
                    f"reload aborted: the models config {problem}: "
                    f"{recorded_config}{self._setup.scope(instance)}. The "
                    "server is left running — fix the configuration and "
                    "reload again."
                )

        print(f"Reloading: stopping the server (pid={pid}) ...", flush=True)
        if self.stop_instance(pid_file, bool(getattr(args, "force", False))) != 0:
            return self._command.fail(
                "reload aborted: the server could not be fully stopped"
                f"{self._setup.scope(instance)}, and a leftover worker may still "
                f"hold its port. Stop it with "
                f"'{self._setup.hint('stop', instance)} --force', then start it "
                f"with '{self._setup.hint('start', instance)}'"
            )

        print(
            f"Reloading: starting the server again{self._setup.scope(instance)} ...",
            flush=True,
        )
        return self.restart(instance, pid_file, record)
