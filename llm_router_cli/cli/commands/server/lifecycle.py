"""
The start/stop/reload actions: daemonization, the graceful stop with its
worker walk, and the reload that replays a previous launch.
"""

from __future__ import annotations

import os
import argparse
import signal
import subprocess  # nosec B404 - a server launcher shells out by trade
import sys
import time

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .instances import (
    InstancePaths,
    acquire_start_lock,
    discover_instances,
    release_start_lock,
)
from .logtail import tail_lines
from .pidfile import (
    _STOP_POLL_INTERVAL,
    _wait_for_pid,
    _wait_gone,
    get_alive_pid,
    read_pid_file,
    remove_pid_file,
    write_pid_file,
)
from .proctree import (
    TrackedPid,
    _has_exited,
    _signal_tracked,
    _wait_tracked_gone,
    process_tree,
)
from .runrecord import (
    _redirect_stdio,
    log_file_for,
    read_run_file,
    run_file_for,
    write_run_file,
)
from .status import _FALSE_TOKENS, _TRUE_TOKENS, _paint, _resolve_color
from .listing import ListingMixin

#: Grace windows for the stop/reload walks (seconds).
_STOP_GRACE_SECONDS = 15

#: Grace for a worker that ignored the master's SIGTERM.
_WORKER_GRACE_SECONDS = 5

#: Poll interval when a SIGKILL must land.
_KILL_POLL_SECONDS = 5

#: Time a freshly forked daemon gets to write its PID file before it is
#: considered dead.
_DAEMON_START_GRACE = 1.5


class LifecycleMixin(ListingMixin):

    @classmethod
    def _start(cls, args: argparse.Namespace) -> int:
        """Start the API server (daemonized by default)."""
        instance, error = cls._instance(args)
        if error:
            return cls.fail(error)
        assert instance is not None
        pid_file = cls._pid_file_for(args, instance)

        alive = get_alive_pid(pid_file)
        if alive is not None:
            return cls.fail(
                f"a server is already running{cls._scope(instance)} "
                f"(pid={alive}, "
                f"pid file: {pid_file}).\n"
                f"Use '{cls._hint('reload', instance)}' or "
                f"'{cls._hint('stop', instance)}'."
            )

        # The lock closes the race between "is it alive?" and "write the PID":
        # two concurrent ``start`` calls for one instance must not both spawn.
        lock = acquire_start_lock(instance)
        if lock is None:
            return cls.fail(
                f"a start is already in progress for instance "
                f"'{instance.name}'; retry in a moment"
            )
        try:
            # Captured before the defaults land in os.environ, so the error
            # message can still name the layer the value really came from.
            shell_models_config = os.environ.get("LLM_ROUTER_MODELS_CONFIG")
            shell_log_filename = cls._apply_start_env(args, instance)
            cls._warn_shared_app_log(
                instance, os.environ.get("LLM_ROUTER_LOG_FILENAME", "")
            )
            if not args.foreground:
                cls._warn_verbose_requested(args)

            if not args.no_config_check:
                config_error = cls._check_models_config(
                    args, instance, shell_models_config
                )
                if config_error is not None:
                    return cls.fail(config_error)

            cmd = [sys.executable, "-m", "llm_router_api.rest_api"]
            if args.host is not None:
                cmd += ["--host", args.host]
            if args.port is not None:
                cmd += ["--port", str(args.port)]

            if not args.no_port_check:
                port_error = cls._check_start_port(args, instance)
                if port_error is not None:
                    return cls.fail(port_error)

            if args.save_config:
                cls._save_config(args, instance)

            if args.foreground:
                return cls._run_foreground(
                    args,
                    instance,
                    pid_file,
                    cmd,
                    log_file_for(args, instance, shell_log_filename),
                    lock=lock,
                )

            return cls._run_daemon(
                args,
                instance,
                pid_file,
                cmd,
                log_file_for(args, instance, shell_log_filename),
            )
        finally:
            release_start_lock(lock)

    @classmethod
    def _run_foreground(
        cls,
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
        write_run_file(
            run_file_for(pid_file),
            cls.build_run_record(pid_file, log_file, cmd, args),
        )
        # Long-lived foreground process: its lifetime is owned by the
        # surrounding try/finally (PID + run-record cleanup), so a context
        # manager (which would wait) is wrong here.
        # pylint: disable-next=consider-using-with
        proc = subprocess.Popen(
            cmd
        )  # nosec B603 - our own argv, not untrusted input
        write_pid_file(pid_file, proc.pid)
        # The lock exists to close the gap between "is it alive?" and "write
        # the PID"; now that the PID is out, holding it would keep the instance
        # locked for the whole life of a foreground server and make a later
        # ``reload`` (which starts as soon as this one is stopped) read its own
        # instance as "a start is already in progress".
        release_start_lock(lock)
        print(
            f"Running in foreground (pid={proc.pid}).\n"
            f"  stop: {cls._hint('stop', instance)}  (or Ctrl-C)",
            flush=True,
        )
        try:
            return proc.wait()
        finally:
            # A reload that already started the next server owns the files by
            # now; only the process that wrote them may take them away.
            if read_pid_file(pid_file) == proc.pid:
                remove_pid_file(pid_file)
                try:
                    run_file_for(pid_file).unlink()
                except OSError:
                    pass

    @classmethod
    def _log_tail(cls, log_file: Path, n: int = 15) -> str:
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

    @classmethod
    def _run_daemon(
        cls,
        args: argparse.Namespace,
        instance: InstancePaths,
        pid_file: Path,
        cmd: List[str],
        log_file: Path,
    ) -> int:
        """
        Spawn the classic double-fork daemon and report its PID.

        The start lock stays with the caller: it is released by the ``finally``
        of :meth:`_start`, once the daemon has published its PID here.
        """
        log_file.parent.mkdir(parents=True, exist_ok=True)

        # Record the launch parameters next to the PID file so
        # ``server status`` can show them later.
        write_run_file(
            run_file_for(pid_file),
            cls.build_run_record(pid_file, log_file, cmd, args),
        )

        # Daemon mode: classic double-fork. The parent (CLI) waits for the
        # daemon to publish its PID and reports it; the daemon then execs
        # the server, so the PID file keeps pointing at the Gunicorn master.
        if os.fork() > 0:
            # The lock is kept until the daemon has published its PID, so a
            # concurrent ``start`` can neither pass the "is it alive?" check
            # here nor find the instance free while the daemon is still booting.
            pid = _wait_for_pid(pid_file)
            if pid is None:
                return cls.fail(
                    f"the daemon did not start. Check the log file: "
                    f"{log_file}{cls._log_tail(log_file)}"
                )
            if _wait_gone(pid, _DAEMON_START_GRACE):
                remove_pid_file(pid_file)
                try:
                    run_file_for(pid_file).unlink()
                except OSError:
                    pass
                return cls.fail(
                    f"the server exited immediately after starting "
                    f"(pid={pid}).\n  log: {log_file}{cls._log_tail(log_file)}"
                )
            print(
                f"Server started (pid={pid}).\n"
                f"  log:    {log_file}\n"
                f"  pid:    {pid_file}\n"
                f"  stop:   {cls._hint('stop', instance)}\n"
                f"  reload: {cls._hint('reload', instance)}"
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
        write_pid_file(pid_file, os.getpid())
        os.execvpe(
            sys.executable, cmd, os.environ
        )  # nosec B606 - re-exec our own argv
        return 127  # pragma: no cover - execvpe never returns

    @staticmethod
    def _survivor_message(pid: int, survivors: List[TrackedPid]) -> None:
        """Report processes that outlived the server and may still hold a port."""
        pids = ", ".join(str(item.pid) for item in survivors)
        print(
            f"Server (pid={pid}) left process(es) {pids} alive; the port may "
            "still be in use.",
            file=sys.stderr,
        )

    @staticmethod
    def _wait_master_gone(pid: int, timeout: float) -> Dict[int, TrackedPid]:
        """
        Wait up to *timeout* for the master *pid* to exit, collecting children.

        The child set is refreshed on every tick, because a worker the master
        restarts during its shutdown would otherwise be missed by a snapshot
        taken before the signal went out.
        """
        children: Dict[int, TrackedPid] = {}
        deadline = time.monotonic() + timeout
        while True:
            for entry in process_tree(pid):
                children.setdefault(entry.pid, entry)
            if _has_exited(pid) or time.monotonic() >= deadline:
                return children
            time.sleep(_STOP_POLL_INTERVAL)

    @classmethod
    def _stop_orphaned_workers(
        cls, children: Dict[int, TrackedPid]
    ) -> List[TrackedPid]:
        """
        Make the master's workers follow it down; return the unkilleable ones.

        Every fork is signalled directly rather than trusted to receive what
        the master forwards, because a master that exits immediately never
        passes the signal on. One that then ignores it is force-killed after
        :data:`_WORKER_GRACE_SECONDS`, exactly as the Gunicorn master itself
        does once its ``graceful_timeout`` runs out: a surviving fork would
        keep the inherited listening socket -- and with it the port -- bound
        against the next ``start``.
        """
        stragglers = [item for item in children.values() if item.still_same()]
        if not stragglers or _wait_tracked_gone(stragglers, _WORKER_GRACE_SECONDS):
            return []
        stragglers = [item for item in stragglers if item.still_same()]
        for child in stragglers:
            print(
                f"Worker (pid={child.pid}) outlived the master; sending SIGKILL.",
                file=sys.stderr,
            )
            _signal_tracked(child, signal.SIGKILL)
        _wait_tracked_gone(stragglers, _KILL_POLL_SECONDS)
        return [item for item in stragglers if item.still_same()]

    @classmethod
    def _stop_instance(cls, pid_file: Path, force: bool) -> int:
        """
        Stop the single server recorded in *pid_file*, forks included.

        Waiting for the master process alone is not enough: its workers inherit
        the listening socket, so a fork that outlives it keeps the port bound
        and the next ``start`` (``reload``) fails on ``EADDRINUSE``. Success
        here means the whole process tree is gone, and the state files are
        removed only once that is true.
        """
        pid = get_alive_pid(pid_file)
        if pid is None:
            print(
                f"No running server found (pid file: {pid_file}).",
                file=sys.stderr,
            )
            return 1

        # The tree is only findable through its parent while the master lives,
        # so it has to be sampled before the first signal.
        children: Dict[int, TrackedPid] = {
            entry.pid: entry for entry in process_tree(pid)
        }

        if force:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            for child in children.values():
                _signal_tracked(child, signal.SIGKILL)
            # ``start_ticks`` is left out for the master: the PID alone is what
            # the PID file ever claimed, so that is what gets waited for.
            tracked = [TrackedPid(pid, None), *children.values()]
            if not _wait_tracked_gone(tracked, _KILL_POLL_SECONDS):
                cls._survivor_message(
                    pid, [item for item in tracked if item.still_same()]
                )
                return 1
        else:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            for child in children.values():
                _signal_tracked(child, signal.SIGTERM)
            children.update(cls._wait_master_gone(pid, _STOP_GRACE_SECONDS))
            if not _has_exited(pid):
                print(
                    f"Server (pid={pid}) did not exit within "
                    f"{_STOP_GRACE_SECONDS}s; retry with --force to SIGKILL.",
                    file=sys.stderr,
                )
                return 1
            survivors = cls._stop_orphaned_workers(children)
            if survivors:
                cls._survivor_message(pid, survivors)
                return 1

        remove_pid_file(pid_file)
        try:
            run_file_for(pid_file).unlink()
        except OSError:
            pass
        print(f"Server stopped (pid={pid}).")
        return 0

    @classmethod
    def _stop_all(cls, args: argparse.Namespace) -> int:
        """Stop every discovered instance (one that has state on disk)."""
        instances = discover_instances()
        if not instances:
            print("No running server found (no instances).", file=sys.stderr)
            return 1

        code = 0
        for instance in reversed(instances):
            pid = get_alive_pid(instance.pid_file)
            if pid is None:
                print(f"not running: {instance.name}")
                continue
            print(f"stopping {instance.name} (pid={pid}) ...", flush=True)
            if cls._stop_instance(instance.pid_file, args.force) != 0:
                print(f"  failed: {instance.name}", file=sys.stderr)
                code = 1
        return code

    @classmethod
    def _stop(cls, args: argparse.Namespace) -> int:
        """Stop one instance, or every known one with ``--all``."""
        conflict = cls._all_conflict(args)
        if conflict:
            return cls.fail(conflict)
        if getattr(args, "all", False):
            return cls._stop_all(args)

        instance, error = cls._instance(args)
        if error:
            return cls.fail(error)
        assert instance is not None
        return cls._stop_instance(cls._pid_file_for(args, instance), args.force)

    @classmethod
    def _restart_tokens(cls, record: Dict[str, Any]) -> List[str]:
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
            entry = cls._RELOAD_FLAGS.get(str(env_key))
            if entry is None or env_key == "LLM_ROUTER_MODELS_CONFIG":
                continue
            flag, attr, convert = entry
            token = cls._flag_token(attr, convert, value)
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

    @classmethod
    def _flag_token(
        cls, attr: str, convert: Optional[str], value: Any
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
        if attr in cls._VALUELESS_FLAGS:
            return "" if lowered in _TRUE_TOKENS else None
        if attr == "server":
            return text if text in cls._SERVER_TYPES else None
        if attr == "lb_strategy":
            return text if text in cls._LB_STRATEGIES else None
        if convert == "bool":
            if lowered in _TRUE_TOKENS:
                return "1"
            return "0" if lowered in _FALSE_TOKENS else None
        if not text:
            return None
        if attr in cls._NUMERIC_FLAGS and not text.isdigit():
            return None
        if attr in cls._BOOL_FLAGS and text not in ("0", "1"):
            return None
        return text

    @classmethod
    def _restart_argv(
        cls,
        instance: InstancePaths,
        pid_file: Path,
        record: Dict[str, Any],
    ) -> List[str]:
        """Build the complete ``server start`` command line that restarts *record*."""
        argv = [cls.START_NAME, *cls._restart_tokens(record)]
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

    @classmethod
    def _restart(
        cls,
        instance: InstancePaths,
        pid_file: Path,
        record: Dict[str, Any],
    ) -> int:
        """
        Start the server again with the settings *record* was launched with.

        The namespace comes from the real ``start`` parser, so a restart can
        never drift from what ``server start`` itself accepts.
        """
        argv = cls._restart_argv(instance, pid_file, record)
        try:
            start_args = cls.build_parser().parse_args(argv)
        except SystemExit:  # pragma: no cover - defensive, tokens are validated
            return cls.fail(
                "reload could not rebuild the start command from "
                f"{run_file_for(pid_file)}; start the server yourself:\n"
                f"  llm-router {' '.join(argv)}"
            )
        # Flags replay only what was typed as a flag. A launch that configured
        # itself through LLM_ROUTER_* variables (the run scripts do exactly
        # that) leaves no flag behind, so the recorded environment goes along
        # as the fallback layer of ``_apply_start_env``.
        start_args.restart_env = cls._env_from_record(record)
        code = cls._start(start_args)
        if code != 0:
            print(
                f"Reload incomplete: {instance.name} is stopped. Fix the "
                f"problem and start it again: {cls._hint('start', instance)}",
                file=sys.stderr,
            )
        return code

    @classmethod
    def _reload_graceful(cls, pid: int) -> int:
        """Send SIGHUP to the running master (Gunicorn recycles its workers)."""
        try:
            os.kill(pid, signal.SIGHUP)
        except ProcessLookupError:
            return cls.fail(f"the server (pid={pid}) exited before the signal")
        print(
            f"Graceful reload requested: SIGHUP sent to pid={pid}; "
            "Gunicorn is recycling workers."
        )
        return 0

    @classmethod
    def _reload(cls, args: argparse.Namespace) -> int:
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
        instance, error = cls._instance(args)
        if error:
            return cls.fail(error)
        assert instance is not None
        pid_file = cls._pid_file_for(args, instance)
        pid = get_alive_pid(pid_file)
        if pid is None:
            print(
                f"No running server found (pid file: {pid_file}).\n"
                f"Start one: {cls._hint('start', instance)}",
                file=sys.stderr,
            )
            return 1

        if getattr(args, "graceful", False):
            return cls._reload_graceful(pid)

        # The run record goes away with the PID file, so the launch settings
        # have to be read while the server is still up.
        record = read_run_file(run_file_for(pid_file)) or {}

        # Restarting with a models config that cannot be loaded would take a
        # working instance down for nothing (and a failed start removes a named
        # instance's state directory), so check the recorded path first.
        recorded_config = str(record.get("models_config") or "")
        if recorded_config:
            problem = cls._models_config_problem(recorded_config)
            if problem:
                return cls.fail(
                    f"reload aborted: the models config {problem}: "
                    f"{recorded_config}{cls._scope(instance)}. The server is "
                    "left running — fix the configuration and reload again."
                )

        print(f"Reloading: stopping the server (pid={pid}) ...", flush=True)
        if cls._stop_instance(pid_file, bool(getattr(args, "force", False))) != 0:
            return cls.fail(
                "reload aborted: the server could not be fully stopped"
                f"{cls._scope(instance)}, and a leftover worker may still hold "
                f"its port. Stop it with "
                f"'{cls._hint('stop', instance)} --force', then start it "
                f"with '{cls._hint('start', instance)}'"
            )

        print(
            f"Reloading: starting the server again{cls._scope(instance)} ...",
            flush=True,
        )
        return cls._restart(instance, pid_file, record)

    @classmethod
    def _status_all(cls, color: bool) -> int:
        """Print a compact one-line-per-instance summary."""
        instances = discover_instances()
        if not instances:
            print("No instances found.")
            return 1

        rows: List[Tuple[str, str, str]] = []
        running = 0
        for instance in instances:
            pid = get_alive_pid(instance.pid_file)
            if pid is None:
                status = _paint(color, "31", "● stopped")
                detail = str(instance.pid_file)
            else:
                running += 1
                status = _paint(color, "32", "● running")
                detail = cls._running_line(
                    pid, read_run_file(instance.run_file) or {}
                )
            rows.append((instance.name, status, detail))

        width = max(len(name) for name, _, _ in rows)
        lines = [
            "  " + _paint(color, "1;90", f"Instances ({len(instances)})"),
            "",
        ]
        lines += [
            f"  {name:<{width}}  {status}  {detail}" for name, status, detail in rows
        ]
        print("\n".join(lines))
        return 0 if running == len(instances) else 1

    @classmethod
    def _status(cls, args: argparse.Namespace) -> int:
        """Report whether the server is running, with its launch parameters."""
        conflict = cls._all_conflict(args)
        if conflict:
            return cls.fail(conflict)
        color = _resolve_color(getattr(args, "color", "auto"))
        if getattr(args, "all", False):
            return cls._status_all(color)

        instance, error = cls._instance(args)
        if error:
            return cls.fail(error)
        assert instance is not None
        show_env = bool(getattr(args, "show_env", False))
        pid_file = cls._pid_file_for(args, instance)
        pid = get_alive_pid(pid_file)
        if pid is None:
            print(cls._render_status_down(color, pid_file))
            return 1

        record = read_run_file(run_file_for(pid_file)) or {}
        print(cls._render_status_up(color, pid, pid_file, record, show_env))
        return 0
