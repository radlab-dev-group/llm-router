"""
The daemon-control edges of ``llm-router server`` that the lifecycle suite
does not walk: the start-lock dance, the ``/proc`` readers with their
unreadable fallbacks, the double-fork arms (faked, so no process escapes the
test), the stdio redirection, the stop/reload/status paths under fake signals
and the ``server log`` tail/follow loop.
"""

from __future__ import annotations

import argparse
import errno
import io
import json
import os
import subprocess
import sys
import time

from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_router_cli.cli.commands import server as server_module
from llm_router_cli.cli.commands.server import runrecord as runrecord_mod
from llm_router_cli.cli.commands.server import pidfile as pidfile_mod
from llm_router_cli.cli.commands.server import instances as instances_mod
from llm_router_cli.cli.commands.server import lifecycle as lifecycle_mod
from llm_router_cli.cli.commands.server import logtail as logtail_mod
from llm_router_cli.cli.commands.server import proctree as proctree_mod
from llm_router_cli.cli.commands.server import setup as setup_mod
from llm_router_cli.cli.commands.server import (
    InstanceListing,
    InstancePaths,
    Lifecycle,
    LogAction,
    ProcessTree,
    RotatingLogFollower,
    ServerCommand,
    Setup,
    StatusView,
    TrackedPid,
    anchor_log_name,
    run_file_for,
    write_run_file,
)

_DEAD_PID = 999_999_99  # above any pid_max on Linux


# ---- fixtures / helpers ----------------------------------------------------


@pytest.fixture(autouse=True)
def _restore_env():
    """Never leak ``os.environ`` changes into the rest of the suite."""
    original = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(original)


@pytest.fixture
def state_home(tmp_path, monkeypatch):
    """Keep every instance's state inside *tmp_path* (same as the CLI tests)."""
    monkeypatch.setattr(instances_mod, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(instances_mod, "DEFAULT_PID_FILE", tmp_path / "server.pid")
    monkeypatch.setattr(instances_mod, "DEFAULT_LOG_FILE", tmp_path / "server.log")
    monkeypatch.delenv(server_module.INSTANCE_ENV_VAR, raising=False)
    return tmp_path


def _instance_paths(base: Path, name: str = "default") -> InstancePaths:
    inst_dir = base if name == "default" else base / "instances" / name
    pid_file = inst_dir / "server.pid"
    return InstancePaths(
        name=name,
        dir=inst_dir,
        pid_file=pid_file,
        run_file=run_file_for(pid_file),
        daemon_log=inst_dir / "server.log",
        config_env=inst_dir / "config.env",
        metrics_dir=inst_dir / "metrics" / "prometheus" / "multiproc",
        app_log=None if name == "default" else inst_dir / "app.log",
        lock_file=inst_dir / "server.start.lock",
    )


def _spawn_dead_pid() -> int:
    """Fork a child that exits immediately; return its (now dead) PID."""
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child exits right away
        os._exit(0)
    os.waitpid(pid, 0)
    return pid


def _patch_build_record(monkeypatch) -> None:
    monkeypatch.setattr(
        ServerCommand,
        "build_run_record",
        classmethod(lambda cls, *args, **kwargs: {"fake": "record"}),
    )


def _kill_fake(probe_ok: bool = True, signal_raises=ProcessLookupError):
    """``os.kill`` stand-in: signal-0 probes answer, real signals *signal_raises*."""

    def fake_kill(pid, sig):
        if sig == 0:
            if not probe_ok:
                raise ProcessLookupError
            return
        raise signal_raises

    return fake_kill


class _RealStreams:
    """Real file objects standing in for pytest's capture objects.

    ``_redirect_stdio`` dups onto ``sys.stdin.fileno()`` & co, and under
    pytest those are fileno-less pseudofiles.
    """

    def __init__(self, tmp_path):
        self._saved = (sys.stdin, sys.stdout, sys.stderr)
        self.files = [
            open(os.devnull, "r"),
            open(tmp_path / "cap-out.txt", "w"),
            open(tmp_path / "cap-err.txt", "w"),
        ]

    def __enter__(self):
        sys.stdin, sys.stdout, sys.stderr = self.files
        return self.files

    def __exit__(self, *exc):
        for stream in self.files:
            try:
                stream.close()
            except OSError:
                pass
        sys.stdin, sys.stdout, sys.stderr = self._saved
        return False


class TestPortProbe:
    def test_in_use_port_reports_the_host(self):
        import socket

        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        try:
            port = probe.getsockname()[1]
            message = server_module.check_port_free("127.0.0.1", port)
            assert message is not None
            assert "already in use" in message
        finally:
            probe.close()

    def test_free_port_is_silent(self):
        import socket

        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        assert server_module.check_port_free("127.0.0.1", port) is None

    def test_other_oserror_is_a_warning_not_a_verdict(self, monkeypatch):
        class _Busy:
            def setsockopt(self, *args):
                pass

            def bind(self, addr):
                raise OSError(errno.ENXIO, "nope")

            def close(self):
                pass

        fake = SimpleNamespace(
            AF_INET=2,
            SOCK_STREAM=1,
            SOL_SOCKET=1,
            SO_REUSEADDR=2,
            socket=lambda *args: _Busy(),
        )
        monkeypatch.setattr(instances_mod, "socket", fake)
        assert server_module.check_port_free("127.0.0.1", 8000) is None


class TestStartLock:
    def test_acquire_then_release_the_whole_dance(self, tmp_path):
        inst = _instance_paths(tmp_path)
        lock = server_module.acquire_start_lock(inst)
        assert lock == inst.lock_file
        assert lock.read_text(encoding="utf-8").strip() == str(os.getpid())

        # fresh lock held by someone else: busy
        lock.write_text("1\n", encoding="utf-8")
        assert server_module.acquire_start_lock(inst) is None

        # a lock left by a killed start is broken after the timeout
        os.utime(lock, (0, 0))
        assert server_module.acquire_start_lock(inst) == inst.lock_file
        server_module.release_start_lock(inst.lock_file)
        assert not inst.lock_file.exists()

    def test_release_guards(self, tmp_path):
        server_module.release_start_lock(None)
        missing = tmp_path / "nope.lock"
        server_module.release_start_lock(missing)  # unreadable: silent
        foreign = tmp_path / "foreign.lock"
        foreign.write_text("123\n", encoding="utf-8")
        server_module.release_start_lock(foreign)  # not ours: stays
        assert foreign.exists()
        mine = tmp_path / "mine.lock"
        mine.write_text(f"{os.getpid()}\n", encoding="utf-8")
        server_module.release_start_lock(mine)
        assert not mine.exists()

    def test_dangling_lock_symlink_cannot_be_statd(self, tmp_path):
        inst = _instance_paths(tmp_path)
        inst_dir = tmp_path
        inst_dir.mkdir(parents=True, exist_ok=True)
        os.symlink(str(tmp_path / "ghost"), str(inst.lock_file))
        # stat() of a dangling symlink fails; the retry hits EEXIST -> busy
        assert server_module.acquire_start_lock(inst) is None

    def test_unwritable_lock_directory_warns(self, tmp_path):
        inst = _instance_paths(tmp_path)
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory\n", encoding="utf-8")
        object.__setattr__(inst, "lock_file", blocker / "server.start.lock")
        assert server_module.acquire_start_lock(inst) is None

    def test_remove_quietly_ignores_everything(self, tmp_path):
        server_module._remove_quietly(tmp_path / "missing")
        victim = tmp_path / "victim"
        victim.write_text("x\n", encoding="utf-8")
        server_module._remove_quietly(victim)
        assert not victim.exists()


class TestProcReaders:
    def test_own_process_reads_real_values(self):
        me = os.getpid()
        assert server_module.pid_alive(me) is True
        assert server_module._proc_ppid(me) is not None
        assert server_module._proc_start_ticks(me) is not None
        assert server_module._has_exited(me) is False
        # the exact set of children is environment-dependent (other tests
        # may have left children behind); what matters is that both the
        # task/children source and the /proc scan answer without raising
        assert isinstance(server_module._direct_children(me), list)
        assert isinstance(server_module._children_by_ppid(me), list)

    def test_dead_pid_falls_through(self):
        dead = _spawn_dead_pid()
        assert server_module.pid_alive(dead) is False
        assert server_module._has_exited(dead) is True
        assert server_module._proc_stat_tail(dead) is None

    def test_unreadable_stat_never_raises(self, monkeypatch):
        class _OSErrorPath:
            def __init__(self, raw):
                pass

            def read_text(self, encoding=None, errors=None):
                raise OSError("gone")

        monkeypatch.setattr(proctree_mod, "Path", _OSErrorPath)
        assert server_module._proc_stat_tail(1) is None
        assert server_module._proc_ppid(1) is None
        assert server_module._proc_start_ticks(1) is None

    def test_stat_without_a_command_name_is_dropped(self, monkeypatch):
        class _NoParenPath:
            def __init__(self, raw):
                pass

            def read_text(self, encoding=None, errors=None):
                return "4242 no closing paren here\n"

        monkeypatch.setattr(proctree_mod, "Path", _NoParenPath)
        assert server_module._proc_stat_tail(4242) is None
        assert server_module._proc_state(4242) is None

    def test_ppid_and_start_ticks_parse_or_bail(self, monkeypatch):
        full = "4242 (srv) " + " ".join(["S", "4242", "g"] + ["0"] * 16 + ["777"])
        for stat_text, ppid, ticks in (
            (full, 4242, 777),
            ("4242 (srv) S", None, None),  # too short
            (
                "4242 (srv) " + " ".join(["S", "abc"] + ["0"] * 17 + ["777"]),
                None,
                777,
            ),
            (
                "4242 (srv) " + " ".join(["S", "4242"] + ["0"] * 17 + ["abc"]),
                4242,
                None,
            ),
        ):

            class _TextPath:
                def __init__(self, raw):
                    pass

                def read_text(self, encoding=None, errors=None):
                    return stat_text

            monkeypatch.setattr(proctree_mod, "Path", _TextPath)
            assert server_module._proc_ppid(1) == ppid
            assert server_module._proc_start_ticks(1) == ticks

    def test_children_scan_survives_a_closed_proc(self, monkeypatch):
        def boom(path):
            raise OSError("no /proc")

        monkeypatch.setattr(os, "listdir", boom)
        assert server_module._children_by_ppid(1) == []
        assert server_module._direct_children(1) == []

    def test_process_tree_collects_descendants(self, monkeypatch):
        monkeypatch.setattr(
            proctree_mod,
            "_direct_children",
            lambda pid: [7777, 7777] if pid == os.getpid() else [],
        )
        tree = server_module.process_tree(os.getpid())
        assert [item.pid for item in tree] == [7777]

    def test_signal_tracked_checks_identity_first(self, monkeypatch):
        sent = []

        def fake_kill(pid, sig):
            if sig != 0:
                sent.append((pid, sig))

        monkeypatch.setattr(os, "kill", fake_kill)
        server_module._signal_tracked(TrackedPid(os.getpid(), None), 9)
        assert sent == [(os.getpid(), 9)]
        # a captured pid that already left: never signalled
        server_module._signal_tracked(TrackedPid(_DEAD_PID, None), 9)
        assert sent == [(os.getpid(), 9)]

    def test_children_scan_appends_when_a_parent_matches(self, monkeypatch):
        monkeypatch.setattr(os, "listdir", lambda path: ["1", "7777", "not-a-pid"])
        monkeypatch.setattr(
            proctree_mod, "_proc_ppid", lambda pid: 1 if pid == 7777 else None
        )
        assert server_module._children_by_ppid(1) == [7777]

    def test_direct_children_reads_the_task_source(self, monkeypatch):
        monkeypatch.setattr(os, "listdir", lambda path: ["1234"])

        class _ChildrenPath:
            def __init__(self, raw):
                pass

            def read_text(self, encoding=None):
                return "5555 6666 not-a-pid\n"

        monkeypatch.setattr(proctree_mod, "Path", _ChildrenPath)
        assert server_module._direct_children(4242) == [5555, 6666]

    def test_direct_children_falls_back_when_the_source_is_unreadable(
        self, monkeypatch
    ):
        monkeypatch.setattr(os, "listdir", lambda path: ["1234"])

        class _ClosedPath:
            def __init__(self, raw):
                pass

            def read_text(self, encoding=None, errors=None):
                raise OSError("unreadable")

        monkeypatch.setattr(proctree_mod, "Path", _ClosedPath)
        assert server_module._direct_children(4242) == []

    def test_teardown_probes_settle_on_gone(self, monkeypatch):
        monkeypatch.setattr(time, "sleep", lambda seconds: None)
        monkeypatch.setattr(proctree_mod, "_proc_state", lambda pid: None)
        # three unreadable probes in a row: counted as gone
        assert server_module._has_exited(4242) is True

    def test_foreign_owned_pid_counts_as_alive(self, monkeypatch):
        def boom(pid, sig):
            raise PermissionError

        monkeypatch.setattr(os, "kill", boom)
        assert server_module.pid_alive(4242) is True

    def test_wait_for_pid_gives_up_on_a_missing_file(self, tmp_path):
        assert (
            server_module._wait_for_pid(tmp_path / "ghost.pid", timeout=0.25) is None
        )


class TestRedirectStdio:
    def test_fds_point_at_the_log(self, tmp_path):
        log_file = tmp_path / "state" / "daemon.log"
        with _RealStreams(tmp_path) as (_sin, out, _err):
            saved = [os.dup(fd) for fd in (0, 1, 2)]
            try:
                server_module._redirect_stdio(log_file)
                os.write(out.fileno(), b"into the log\n")
                os.fsync(out.fileno())
                assert "into the log" in log_file.read_text(encoding="utf-8")
            finally:
                for target, fd in zip((0, 1, 2), saved):
                    os.dup2(fd, target)
                    os.close(fd)


class TestLogTailHelper:
    def test_missing_log_is_not_worth_a_second_error(self, tmp_path):
        assert Lifecycle(ServerCommand).log_tail(tmp_path / "nope.log") == ""

    def test_empty_log_stays_empty(self, tmp_path):
        empty = tmp_path / "empty.log"
        empty.write_text("", encoding="utf-8")
        assert Lifecycle(ServerCommand).log_tail(empty) == ""

    def test_lines_come_back_indented(self, tmp_path):
        log = tmp_path / "traceback.log"
        log.write_text("Traceback:\n  boom", encoding="utf-8")
        out = Lifecycle(ServerCommand).log_tail(log, n=2)
        assert "last log lines:" in out
        assert "  boom" in out


class TestRotatingFollowerEdges:
    def test_unfingerprintable_handle_starts_at_zero(self, tmp_path):
        log = tmp_path / "app.log"
        log.write_text("one\n", encoding="utf-8")
        follower = RotatingLogFollower(log, io.StringIO())
        assert follower._size_seen == 0
        # a fileno-less handle cannot be compared, so the by-name reopen
        # simply happens and the file is re-read from the beginning
        assert follower.read_lines() == ["one\n"]

    def test_rotated_away_without_replacement_keeps_waiting(self, tmp_path):
        log = tmp_path / "app.log"
        log.write_text("one\n", encoding="utf-8")
        fh = open(log, "r", encoding="utf-8")
        follower = RotatingLogFollower(log, fh)
        assert follower.read_lines() == ["one\n"]
        log.rename(tmp_path / "app.log.1")
        assert follower.read_lines() == []  # stat fails: wait for the new file

    def test_directory_in_place_of_a_file_cannot_be_reopened(self, tmp_path):
        follower = RotatingLogFollower(tmp_path, io.StringIO())
        assert follower.read_lines() == []  # open(dir) is an OSError

    def test_colorize_without_a_color_table(self, monkeypatch):
        monkeypatch.setattr(logtail_mod, "_ANSI_COLORS", {})
        assert server_module.colorize_line("2026 INFO hello", "always") == (
            "2026 INFO hello"
        )


class TestDaemonForks:
    def test_grandchild_redirects_then_execs(self, tmp_path, monkeypatch):
        inst = _instance_paths(tmp_path)
        _patch_build_record(monkeypatch)
        forks = iter([0, 1])
        exits = []
        monkeypatch.setattr(os, "_exit", lambda code: exits.append(code))
        monkeypatch.setattr(os, "fork", lambda: next(forks))
        monkeypatch.setattr(os, "setsid", lambda: None)
        monkeypatch.setattr(os, "execvpe", lambda *args: None)
        with _RealStreams(tmp_path):
            saved = [os.dup(fd) for fd in (0, 1, 2)]
            try:
                code = Lifecycle(ServerCommand).run_daemon(
                    argparse.Namespace(),
                    inst,
                    inst.pid_file,
                    ["srv"],
                    inst.daemon_log,
                )
                assert code == 127
                assert exits == [0]
                assert inst.pid_file.read_text(encoding="utf-8").strip() == str(
                    os.getpid()
                )
            finally:
                for target, fd in zip((0, 1, 2), saved):
                    os.dup2(fd, target)
                    os.close(fd)

    def test_parent_reports_the_published_pid(self, tmp_path, monkeypatch):
        inst = _instance_paths(tmp_path)
        _patch_build_record(monkeypatch)
        monkeypatch.setattr(os, "fork", lambda: 1)
        inst.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        code = Lifecycle(ServerCommand).run_daemon(
            argparse.Namespace(), inst, inst.pid_file, ["srv"], inst.daemon_log
        )
        assert code == 0

    def test_daemon_that_died_immediately_is_reported(self, tmp_path, monkeypatch):
        inst = _instance_paths(tmp_path)
        _patch_build_record(monkeypatch)
        dead = _spawn_dead_pid()
        monkeypatch.setattr(os, "fork", lambda: 1)
        monkeypatch.setattr(
            pidfile_mod, "_wait_for_pid", lambda path, timeout=5.0: dead
        )
        monkeypatch.setattr(pidfile_mod, "_wait_gone", lambda pid, timeout: True)
        # the run record's directory is gone by cleanup time: the unlink
        # fails and the failure is swallowed
        calls = {"n": 0}

        def flaky_run_file(pid_file):
            calls["n"] += 1
            if calls["n"] == 1:
                return run_file_for(pid_file)
            return tmp_path / "gone" / "r.json"

        monkeypatch.setattr(runrecord_mod, "run_file_for", flaky_run_file)
        code = Lifecycle(ServerCommand).run_daemon(
            argparse.Namespace(), inst, inst.pid_file, ["srv"], inst.daemon_log
        )
        assert code == 1
        assert not inst.pid_file.exists()

    def test_daemon_without_a_pid_file_fails_with_the_tail(
        self, tmp_path, monkeypatch
    ):
        inst = _instance_paths(tmp_path)
        _patch_build_record(monkeypatch)
        inst.daemon_log.write_text("boom at import\n", encoding="utf-8")
        monkeypatch.setattr(os, "fork", lambda: 1)
        monkeypatch.setattr(
            pidfile_mod, "_wait_for_pid", lambda path, timeout=5.0: None
        )
        code = Lifecycle(ServerCommand).run_daemon(
            argparse.Namespace(), inst, inst.pid_file, ["srv"], inst.daemon_log
        )
        assert code == 1

    def test_foreground_run_syncs_and_cleans_up(self, tmp_path, monkeypatch):
        inst = _instance_paths(tmp_path)
        _patch_build_record(monkeypatch)

        class _FakeProc:
            pid = 4242

            def wait(self):
                return 3

        monkeypatch.setattr(subprocess, "Popen", lambda cmd: _FakeProc())
        # the run record is written next to the PID file, but by cleanup
        # time the record path points into a vanished directory: the unlink
        # fails and the failure is swallowed
        calls = {"n": 0}

        def flaky_run_file(pid_file):
            calls["n"] += 1
            if calls["n"] == 1:
                return run_file_for(pid_file)
            return tmp_path / "gone" / "r.json"

        monkeypatch.setattr(runrecord_mod, "run_file_for", flaky_run_file)
        code = Lifecycle(ServerCommand).run_foreground(
            argparse.Namespace(), inst, inst.pid_file, ["srv"], inst.daemon_log
        )
        assert code == 3
        assert not inst.pid_file.exists()


class TestStopPaths:
    def test_missing_pid_file_is_reported(self, tmp_path):
        assert (
            Lifecycle(ServerCommand).stop_instance(tmp_path / "nope.pid", force=True)
            == 1
        )
        assert (
            Lifecycle(ServerCommand).stop_instance(
                tmp_path / "nope.pid", force=False
            )
            == 1
        )

    def test_forced_kill_race_still_stops(self, tmp_path, monkeypatch):
        inst = _instance_paths(tmp_path)
        inst.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        monkeypatch.setattr(os, "kill", _kill_fake())
        monkeypatch.setattr(
            proctree_mod, "_wait_tracked_gone", lambda procs, timeout: True
        )
        assert Lifecycle(ServerCommand).stop_instance(inst.pid_file, force=True) == 0
        assert not inst.pid_file.exists()

    def test_forced_survivors_are_named(self, tmp_path, monkeypatch):
        inst = _instance_paths(tmp_path)
        inst.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        monkeypatch.setattr(os, "kill", _kill_fake())
        monkeypatch.setattr(
            proctree_mod, "_wait_tracked_gone", lambda procs, timeout: False
        )
        assert Lifecycle(ServerCommand).stop_instance(inst.pid_file, force=True) == 1

    def test_term_race_falls_through_to_success(self, tmp_path, monkeypatch):
        inst = _instance_paths(tmp_path)
        inst.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        monkeypatch.setattr(os, "kill", _kill_fake())
        monkeypatch.setattr(
            ProcessTree,
            "wait_master_gone",
            classmethod(lambda cls, pid, timeout: {}),
        )
        # The master-exit check is resolved in both modules now: lifecycle
        # calls it directly, and proctree's TrackedPid.still_same() calls its
        # own copy for every captured child.
        monkeypatch.setattr(lifecycle_mod, "_has_exited", lambda pid: True)
        monkeypatch.setattr(proctree_mod, "_has_exited", lambda pid: True)
        assert (
            Lifecycle(ServerCommand).stop_instance(inst.pid_file, force=False) == 0
        )

    def test_stop_all_names_the_stoppers_and_the_failures(
        self, tmp_path, monkeypatch
    ):
        inst = _instance_paths(tmp_path)
        inst.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        monkeypatch.setattr(lifecycle_mod, "discover_instances", lambda: [inst])
        monkeypatch.setattr(
            Lifecycle, "stop_instance", lambda self, pid_file, force: 1
        )
        assert (
            Lifecycle(ServerCommand).stop_all(argparse.Namespace(force=False)) == 1
        )

    def test_stop_all_without_instances(self, tmp_path, monkeypatch):
        monkeypatch.setattr(lifecycle_mod, "discover_instances", lambda: [])
        assert (
            Lifecycle(ServerCommand).stop_all(argparse.Namespace(force=False)) == 1
        )

    def test_stop_with_all_forwards(self, state_home, monkeypatch):
        monkeypatch.setattr(lifecycle_mod, "discover_instances", lambda: [])
        args = argparse.Namespace(
            all=True, instance=None, pid_file=None, force=False
        )
        assert Lifecycle(ServerCommand).stop(args) == 1

    def test_stop_rejects_a_bad_instance_name(self, state_home):
        args = argparse.Namespace(all=False, instance="bad name!!", pid_file=None)
        assert Lifecycle(ServerCommand).stop(args) == 1


class TestStartPreflight:
    def test_check_start_port_skips_absent_and_bogus_ports(self, monkeypatch):
        monkeypatch.delenv("LLM_ROUTER_SERVER_PORT", raising=False)
        monkeypatch.delenv("LLM_ROUTER_SERVER_HOST", raising=False)
        no_port = argparse.Namespace(port=None, host=None)
        assert Setup(ServerCommand).check_start_port(no_port, None) is None
        blank = argparse.Namespace(port="  ", host=None)
        assert Setup(ServerCommand).check_start_port(blank, None) is None
        bogus = argparse.Namespace(port="abc", host=None)
        assert Setup(ServerCommand).check_start_port(bogus, None) is None

    def test_models_config_problem_explains_every_rejection(self, tmp_path):
        assert Setup(ServerCommand).models_config_problem("") == "is not set"
        assert (
            Setup(ServerCommand).models_config_problem(str(tmp_path / "nope.json"))
            == "was not found"
        )
        assert (
            Setup(ServerCommand).models_config_problem(str(tmp_path))
            == "is not a file"
        )
        cfg = tmp_path / "models.json"
        cfg.write_text(json.dumps({"models": {"m1": {}}}), encoding="utf-8")
        assert (
            Setup(ServerCommand).models_config_problem(str(cfg))
            == "has no 'active_models' section"
        )
        cfg.write_text(json.dumps({"active_models": {}}), encoding="utf-8")
        assert Setup(ServerCommand).models_config_problem(str(cfg)) == ""
        unreadable = tmp_path / "unreadable.json"
        unreadable.write_text("{}", encoding="utf-8")
        unreadable.chmod(0o000)
        try:
            assert (
                Setup(ServerCommand)
                .models_config_problem(str(unreadable))
                .startswith("cannot be read")
            )
        finally:
            unreadable.chmod(0o644)

    def test_verbose_warning_only_when_verbose(self):
        Setup(ServerCommand).warn_verbose_requested(argparse.Namespace(verbose=True))
        Setup(ServerCommand).warn_verbose_requested(
            argparse.Namespace(verbose=False)
        )

    def test_shared_app_log_warns_the_sibling(self, tmp_path, monkeypatch):
        shared = tmp_path / "shared.log"
        shared.write_text("", encoding="utf-8")
        mine = _instance_paths(tmp_path, name="team-a")
        other = _instance_paths(tmp_path, name="team-b")
        other.pid_file.parent.mkdir(parents=True, exist_ok=True)
        other.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        write_run_file(other.run_file, {"app_log_file": str(shared)})
        monkeypatch.setattr(setup_mod, "discover_instances", lambda: [other])
        Setup(ServerCommand).warn_shared_app_log(mine, str(shared))
        # a sibling without a run record is simply skipped
        lonely = _instance_paths(tmp_path, name="team-c")
        lonely.pid_file.parent.mkdir(parents=True, exist_ok=True)
        lonely.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        monkeypatch.setattr(setup_mod, "discover_instances", lambda: [lonely])
        Setup(ServerCommand).warn_shared_app_log(mine, str(shared))

    def test_save_config_skips_unsavable_and_survives_failures(
        self, tmp_path, monkeypatch
    ):
        inst = _instance_paths(tmp_path)
        # nothing given on the command line: nothing to save
        monkeypatch.setattr(
            ServerCommand,
            "build_env_overrides",
            classmethod(lambda cls, args: {}),
        )
        Setup(ServerCommand).save_config(argparse.Namespace(), inst)
        # one value cannot be written: skipped with a warning, the rest lands
        monkeypatch.setattr(
            ServerCommand,
            "build_env_overrides",
            classmethod(
                lambda cls, args: {
                    "LLM_ROUTER_SERVER_PORT": "8000",
                    "LLM_ROUTER_LOG_LEVEL": "DEBUG",
                }
            ),
        )
        monkeypatch.setattr(
            setup_mod,
            "format_env_value",
            lambda value: None if value == "DEBUG" else value,
        )
        Setup(ServerCommand).save_config(argparse.Namespace(), inst)
        assert "LLM_ROUTER_SERVER_PORT" in inst.config_env.read_text(
            encoding="utf-8"
        )

        # a setting that is already stored counts as unchanged while the
        # new one lands: both halves of the report print
        monkeypatch.setattr(setup_mod, "format_env_value", lambda value: value)
        Setup(ServerCommand).save_config(argparse.Namespace(), inst)

        # the write itself fails: a warning, never a failed start
        def boom(path, values):
            raise OSError("disk full")

        monkeypatch.setattr(setup_mod, "update_config_env", boom)
        Setup(ServerCommand).save_config(argparse.Namespace(), inst)


class TestStartDispatch:
    def test_start_dispatches_to_the_daemon(self, state_home, tmp_path, monkeypatch):
        pid_file = tmp_path / "custom.pid"
        seen = {}

        def fake_daemon(cls, args, instance, daemon_pid_file, cmd, log_file):
            seen["cmd"] = cmd
            seen["log_file"] = log_file
            return 0

        monkeypatch.setattr(Lifecycle, "run_daemon", classmethod(fake_daemon))
        assert ServerCommand.run(["start", "--pid-file", str(pid_file)]) == 0
        assert seen


class TestReloadAndStatus:
    def test_graceful_sighup_paths(self, monkeypatch):
        sent = []
        monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append(sig))
        assert Lifecycle(ServerCommand).reload_graceful(4242) == 0
        assert sent == [server_module.signal.SIGHUP]
        monkeypatch.setattr(os, "kill", _kill_fake(signal_raises=ProcessLookupError))
        assert Lifecycle(ServerCommand).reload_graceful(4242) == 1

    def test_graceful_reload_of_a_running_server(self, state_home, monkeypatch):
        pid_file = state_home / "server.pid"
        pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
        monkeypatch.setattr(os, "kill", lambda pid, sig: None)
        args = argparse.Namespace(instance=None, pid_file=None, graceful=True)
        assert Lifecycle(ServerCommand).reload(args) == 0

    def test_status_and_reload_and_log_reject_a_bad_instance_name(self, state_home):
        args = argparse.Namespace(instance="bad name!!", pid_file=None)
        assert StatusView(ServerCommand).show(args) == 1
        assert Lifecycle(ServerCommand).reload(args) == 1
        assert LogAction(ServerCommand).follow(args) == 1


class TestStatusRendering:
    def test_running_line_reports_the_port(self):
        line = StatusView(ServerCommand).running_line(
            4242, {"env": {"LLM_ROUTER_SERVER_PORT": "8000"}}
        )
        assert "port 8000" in line
        assert "pid 4242" in line

    def test_running_line_reports_an_external_host(self):
        line = StatusView(ServerCommand).running_line(
            4242,
            {
                "env": {
                    "LLM_ROUTER_SERVER_HOST": "0.0.0.5",
                    "LLM_ROUTER_SERVER_PORT": "8000",
                }
            },
        )
        assert "host 0.0.0.5:8000" in line

    def test_flag_token_of_an_empty_value(self):
        assert Lifecycle(ServerCommand).flag_token("port", None, "") is None

    def test_detail_rows_include_a_named_instance(self):
        rows = StatusView(ServerCommand).detail_rows(
            4242, Path("/tmp/x.pid"), {"instance": "team-a"}
        )
        assert ("Instance", "team-a") in rows

    def test_kv_block_without_rows(self):
        assert StatusView(ServerCommand).kv_block(False, "Details", []) == [
            "  Details"
        ]

    def test_status_up_without_a_recorded_environment(self):
        out = StatusView(ServerCommand).render_status_up(
            False, 4242, Path("/tmp/x.pid"), {}, show_env=True
        )
        assert "Environment (none recorded)" in out


class TestServerLogCommand:
    def test_resolve_log_file_falls_back_to_the_default_name(self, state_home):
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.delenv("LLM_ROUTER_LOG_FILENAME", raising=False)
        try:
            args = argparse.Namespace(instance=None, pid_file=None, log_file=None)
            inst = server_module.resolve_instance(args)
            resolved = LogAction(ServerCommand).resolve_log_file(args, inst)
            assert resolved == Path(
                anchor_log_name(server_module.DEFAULT_LOG_FILENAME)
            )
        finally:
            monkeypatch.undo()

    def test_missing_log_points_at_start(self, state_home, tmp_path):
        args = argparse.Namespace(
            instance=None,
            pid_file=None,
            log_file=str(tmp_path / "nope.log"),
            lines=10,
            no_follow=True,
            color="never",
        )
        assert LogAction(ServerCommand).follow(args) == 1

    def test_tail_and_follow_until_interrupted(self, state_home, tmp_path):
        log = tmp_path / "server.log"
        log.write_text("one\n", encoding="utf-8")
        args = argparse.Namespace(
            instance=None,
            pid_file=None,
            log_file=str(log),
            lines=1,
            no_follow=False,
            color="never",
        )

        polls = {"n": 0}

        def fake_sleep(seconds):
            polls["n"] += 1
            if polls["n"] == 1:
                with open(log, "a", encoding="utf-8") as handle:
                    handle.write("two\n")
            else:
                raise KeyboardInterrupt

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(time, "sleep", fake_sleep)
        try:
            assert LogAction(ServerCommand).follow(args) == 0
        finally:
            monkeypatch.undo()
