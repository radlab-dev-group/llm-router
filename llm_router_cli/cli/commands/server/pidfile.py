"""
The PID file of a server instance.

The module-level helpers are the primitives (read/write/remove and the
liveness probes around them); :class:`PidFile` is the object every action
uses, one instance per PID file path.
"""

from __future__ import annotations

import os
import time

from pathlib import Path
from typing import Optional

#: Poll interval while waiting on a pid to disappear.
_STOP_POLL_INTERVAL = 0.2


def pid_alive(pid: int) -> bool:
    """True if a process with *pid* exists and is owned by us/someone."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_pid_file(path: Path) -> Optional[int]:
    """Return the PID stored in *path*, or ``None`` if missing/corrupt."""
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def write_pid_file(path: Path, pid: int) -> None:
    """Write *pid* to *path*, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{pid}\n", encoding="utf-8")


def remove_pid_file(path: Path) -> None:
    """Remove *path* if it exists (missing files are not an error)."""
    try:
        Path(path).unlink()
    except OSError:
        pass


def get_alive_pid(path: Path) -> Optional[int]:
    """
    Return the live PID from *path*; clean up and return ``None`` otherwise.

    A stale PID file (dead process) is removed so the next ``start`` succeeds.
    """
    pid = read_pid_file(path)
    if pid is None or pid <= 0:
        remove_pid_file(path)
        return None
    if not pid_alive(pid):
        remove_pid_file(path)
        return None
    return pid


def _wait_for_pid(path: Path, timeout: float = 5.0) -> Optional[int]:
    """Wait up to *timeout* seconds for a live PID to appear in *path*."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pid = read_pid_file(path)
        if pid is not None and pid_alive(pid):
            return pid
        time.sleep(0.1)
    return None


def _wait_gone(pid: int, timeout: float) -> bool:
    """Wait up to *timeout* seconds for *pid* to disappear; True if gone."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(_STOP_POLL_INTERVAL)
    return not pid_alive(pid)


class PidFile:
    """
    The PID file of one running (or once-running) server instance.

    A domain object over the module primitives: actions hold one *PidFile*
    and never touch the raw path again.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def read(self) -> Optional[int]:
        """The PID stored in the file, or ``None`` if missing/corrupt."""
        return read_pid_file(self.path)

    def write(self, pid: int) -> None:
        """Write *pid*, creating parent directories as needed."""
        write_pid_file(self.path, pid)

    def remove(self) -> None:
        """Remove the file (a missing file is not an error)."""
        remove_pid_file(self.path)

    def alive_pid(self) -> Optional[int]:
        """The live PID from the file; a stale file is removed."""
        return get_alive_pid(self.path)

    def wait_for(self, timeout: float = 5.0) -> Optional[int]:
        """Wait up to *timeout* seconds for a live PID to appear."""
        return _wait_for_pid(self.path, timeout)

    def wait_gone(self, pid: int, timeout: float) -> bool:
        """Wait up to *timeout* seconds for *pid* to disappear."""
        return _wait_gone(pid, timeout)
