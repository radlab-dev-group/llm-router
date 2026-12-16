"""
PID-file helpers: read, write, remove and the liveness probes around them.
"""

from __future__ import annotations

import os
import time

from pathlib import Path
from typing import Optional

#: Poll interval while waiting on a pid to disappear.
_STOP_POLL_INTERVAL = 0.2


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


def pid_alive(pid: int) -> bool:
    """True if a process with *pid* exists and is owned by us/someone."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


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
