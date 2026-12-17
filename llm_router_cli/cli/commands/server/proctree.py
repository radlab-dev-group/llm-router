"""
Process-tree helpers over ``/proc``: state, parentage, start time and the
tracked walk a stop/reload uses to signal every worker before the master.
"""

from __future__ import annotations

import os
import signal
import sys
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .pidfile import _STOP_POLL_INTERVAL, pid_alive

_STATE_FIELD = 0  # status field 3
_PPID_FIELD = 1  # status field 4
_START_TIME_FIELD = 19  # status field 22, clock ticks since boot

#: Guard for the ``/proc`` walk, so a malformed tree cannot spin forever.
_PROCESS_TREE_MAX_DEPTH = 10


def _proc_stat_tail(pid: int) -> Optional[List[str]]:
    """
    Return the fields of ``/proc/<pid>/stat`` that follow the command name.

    The command name is parenthesized and may itself contain spaces and
    parentheses, so the fixed fields are only addressable after the **last**
    ``)`` of the line.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return None
    end = stat.rfind(")")
    if end < 0:
        return None
    fields = stat[end + 1 :].split()
    return fields or None


def _proc_state(pid: int) -> Optional[str]:
    """One-letter process state of *pid*, or ``None`` when it cannot be read."""
    fields = _proc_stat_tail(pid)
    return fields[_STATE_FIELD] if fields else None


#: How often :func:`_has_exited` re-reads a status that cannot be parsed.
_EXIT_PROBES = 3

#: ``/proc`` states in which a task holds nothing any more: ``Z`` is a zombie
#: whose parent has not reaped it yet, ``X`` the instant the kernel tears the
#: task down. Both have released their file descriptors already.
_EXITED_STATES = frozenset({"Z", "X"})


def _has_exited(pid: int) -> bool:
    """
    True once *pid* released everything it held, zombie included.

    A process whose parent has not reaped it yet still answers ``kill(pid,
    0)``, but its address space and file descriptors -- the inherited
    listening socket among them -- are already gone. Counting that zombie as
    running would make the stop wait for a reap that is not its business, and
    a parent that never calls ``wait()`` would hang it until the timeout.

    While a task is being torn down its ``/proc`` entry is dismantled piece by
    piece: the status can be gone, come back empty with the command name
    already stripped, or report ``X`` for the moment the kernel is still
    deleting the task. Re-reading settles whether that is teardown or a process
    that is merely hard to read, and only a state outside
    :data:`_EXITED_STATES` keeps the caller waiting. A verdict that is wrong
    the friendly way costs one port pre-flight check in ``start``; the other
    way costs a full stop timeout.
    """
    for attempt in range(_EXIT_PROBES):
        if not pid_alive(pid):
            return True
        state = _proc_state(pid)
        if state is not None:
            return state in _EXITED_STATES
        if attempt + 1 < _EXIT_PROBES:
            time.sleep(_STOP_POLL_INTERVAL)
    return True


def _proc_ppid(pid: int) -> Optional[int]:
    """Parent PID of *pid*, or ``None`` when it cannot be read."""
    fields = _proc_stat_tail(pid)
    if not fields or len(fields) <= _PPID_FIELD:
        return None
    try:
        return int(fields[_PPID_FIELD])
    except ValueError:
        return None


def _proc_start_ticks(pid: int) -> Optional[int]:
    """
    Start time of *pid* in clock ticks since boot, or ``None``.

    A PID on its own is not safe to signal later: the kernel hands the numbers
    out again. The start time pins an entry to the process it was captured
    for, so a signal can never land on an unrelated process that merely
    inherited the number.
    """
    fields = _proc_stat_tail(pid)
    if not fields or len(fields) <= _START_TIME_FIELD:
        return None
    try:
        return int(fields[_START_TIME_FIELD])
    except ValueError:
        return None


def _children_by_ppid(parent: int) -> List[int]:
    """Scan ``/proc`` for processes whose recorded parent is *parent*."""
    children: List[int] = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return children
    for entry in entries:
        if not entry.isdigit():
            continue
        candidate = int(entry)
        if candidate != parent and _proc_ppid(candidate) == parent:
            children.append(candidate)
    return children


def _direct_children(pid: int) -> List[int]:
    """
    Return the direct children of *pid*, read from ``/proc``.

    ``task/*/children`` is the cheap and authoritative source; kernels built
    without it (or a thread we may not read) fall back to scanning every
    process' parent. An unreadable ``/proc`` yields an empty list, which makes
    the caller behave exactly like before the tree was tracked.
    """
    children: List[int] = []
    try:
        threads = os.listdir(f"/proc/{pid}/task")
    except OSError:
        threads = []
    readable = False
    for thread in threads:
        try:
            listed = Path(f"/proc/{pid}/task/{thread}/children").read_text(
                encoding="utf-8"
            )
        except OSError:
            continue
        readable = True
        children.extend(int(token) for token in listed.split() if token.isdigit())
    return children if readable else _children_by_ppid(pid)


@dataclass(frozen=True)
class TrackedPid:
    """
    A process captured while it was still reachable, with its start time.

    Children of a dying master are reparented to init, so after the master is
    gone their parent no longer leads back to the server and they can only be
    found through a set taken earlier. Keeping the start time next to the PID
    keeps that set safe to signal.
    """

    pid: int
    start_ticks: Optional[int]

    @classmethod
    def capture(cls, pid: int) -> "TrackedPid":
        """Remember *pid* together with the start time it has right now."""
        return cls(pid, _proc_start_ticks(pid))

    def still_same(self) -> bool:
        """True while the PID still stands for the process that was captured."""
        if _has_exited(self.pid):
            return False
        if self.start_ticks is None:
            return True
        return _proc_start_ticks(self.pid) == self.start_ticks


def process_tree(pid: int) -> List[TrackedPid]:
    """
    Return every descendant of *pid*, nearest generation first.

    Must be called while the master still lives: once it exits, its workers
    belong to init and nothing links them to the server any more.
    """
    found: Dict[int, TrackedPid] = {}
    frontier = [pid]
    for _ in range(_PROCESS_TREE_MAX_DEPTH):
        next_frontier: List[int] = []
        for parent in frontier:
            for child in _direct_children(parent):
                if child in found or child == pid:
                    continue
                found[child] = TrackedPid.capture(child)
                next_frontier.append(child)
        if not next_frontier:
            break
        frontier = next_frontier
    return list(found.values())


def _signal_tracked(process: TrackedPid, sig: int) -> None:
    """Signal *process*, but only while its PID still belongs to it."""
    if not process.still_same():
        return
    try:
        os.kill(process.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _wait_tracked_gone(processes: List[TrackedPid], timeout: float) -> bool:
    """Wait up to *timeout* seconds for every entry to die; True if all gone."""
    remaining = [item for item in processes if item.still_same()]
    deadline = time.monotonic() + timeout
    while remaining and time.monotonic() < deadline:
        time.sleep(_STOP_POLL_INTERVAL)
        remaining = [item for item in remaining if item.still_same()]
    return not remaining


class ProcessTree:
    """
    Every descendant of a master process, captured once and safe to signal.

    Children of a dying master are reparented to init, so once it exits,
    nothing links the workers back to it -- the tree has to be captured
    while the master still lives and acted on through the set held here.
    """

    def __init__(self, children: List[TrackedPid]) -> None:
        self._children: Dict[int, TrackedPid] = {
            child.pid: child for child in children
        }

    @classmethod
    def capture(cls, master_pid: int) -> "ProcessTree":
        """Capture the tree rooted below *master_pid* (it must still live)."""
        return cls(process_tree(master_pid))

    @property
    def children(self) -> List[TrackedPid]:
        """The captured descendants, in capture order."""
        return list(self._children.values())

    def alive_children(self) -> List[TrackedPid]:
        """The captured descendants whose PIDs still stand for them."""
        return [child for child in self._children.values() if child.still_same()]

    def signal(self, sig: int) -> None:
        """Send *sig* to every captured child, identity-checked first."""
        for child in self._children.values():
            _signal_tracked(child, sig)

    def wait_master_gone(self, master_pid: int, timeout: float) -> "ProcessTree":
        """
        Poll until *master_pid* exits, absorbing children found on the way.

        The child set is refreshed on every tick, because a worker the master
        restarts during its shutdown would otherwise be missed by a snapshot
        taken before the signal went out.
        """
        deadline = time.monotonic() + timeout
        while True:
            for entry in process_tree(master_pid):
                self._children.setdefault(entry.pid, entry)
            if _has_exited(master_pid) or time.monotonic() >= deadline:
                return self
            time.sleep(_STOP_POLL_INTERVAL)

    def stop_orphaned_workers(
        self, worker_grace: float, kill_grace: float
    ) -> List[TrackedPid]:
        """
        Make the master's workers follow it down; return the unkilleable ones.

        Every fork is signalled directly rather than trusted to receive what
        the master forwards, because a master that exits immediately never
        passes the signal on. One that then ignores it is force-killed after
        *worker_grace*, exactly as the Gunicorn master itself does once its
        ``graceful_timeout`` runs out: a surviving fork would keep the
        inherited listening socket -- and with it the port -- bound against
        the next ``start``.
        """
        stragglers = self.alive_children()
        if not stragglers or _wait_tracked_gone(stragglers, worker_grace):
            return []
        stragglers = [item for item in stragglers if item.still_same()]
        for child in stragglers:
            print(
                f"Worker (pid={child.pid}) outlived the master; sending SIGKILL.",
                file=sys.stderr,
            )
            _signal_tracked(child, signal.SIGKILL)
        _wait_tracked_gone(stragglers, kill_grace)
        return [item for item in stragglers if item.still_same()]

    @staticmethod
    def wait_gone(processes: List[TrackedPid], timeout: float) -> bool:
        """Wait up to *timeout* seconds for every tracked process to die."""
        return _wait_tracked_gone(processes, timeout)
