"""
Log tailing and colorization: the ANSI level palette, the line filter and
the rotating follower behind ``server log``.
"""

from __future__ import annotations

import os
import re
import sys

from collections import deque
from pathlib import Path
from typing import IO, List

_LOG_LEVEL_RE = re.compile(
    r"\b(TRACE|DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL|FATAL)\b"
)

_ANSI_COLORS = {
    "TRACE": "\033[35m",
    "DEBUG": "\033[36m",
    "INFO": "\033[32m",
    "WARNING": "\033[33m",
    "WARN": "\033[33m",
    "ERROR": "\033[31m",
    "CRITICAL": "\033[1;31m",
    "FATAL": "\033[1;31m",
}
_ANSI_RESET = "\033[0m"


def colorize_line(line: str, color: str) -> str:
    """
    Wrap *line* in the ANSI color of its log level, if it has one.

    ``color`` is ``"always"`` or ``"never"``; lines without a recognizable
    level token are returned unchanged.
    """
    if color == "never":
        return line
    match = _LOG_LEVEL_RE.search(line)
    if not match:
        return line
    code = _ANSI_COLORS.get(match.group(1))
    if code is None:
        return line
    return f"{code}{line}{_ANSI_RESET}"


def tail_lines(fh: IO[str], n: int) -> List[str]:
    """Return the last *n* lines of *fh*, leaving *fh* at the end.

    The handle is consumed to EOF (nothing is rewound), which is exactly
    the position the follow loop needs to start from.
    """
    if n <= 0:
        for _ in fh:
            pass
        return []
    return list(deque(fh, maxlen=n))


class RotatingLogFollower:
    """Follow a log file that may be rotated or truncated (like ``tail -F``).

    ``RotatingFileHandler`` rolls the file over by *renaming* it
    (``llm-router.log`` -> ``llm-router.log.1``) and then creating a fresh
    file at the same name. A handle opened before the rollover keeps reading
    the renamed inode, which never grows again, so a plain ``open()`` +
    ``readline()`` loop freezes the moment the server rotates. This watcher
    compares the open descriptor with the path on disk: when the name points
    at a different inode (rotation) or the file shrank below what we already
    read (in-place truncate) it drains the stale descriptor and reopens by
    name, so the follow never stalls.
    """

    def __init__(self, path: Path, fh: IO[str]) -> None:
        self._path = path
        self._fh = fh
        self._pending = ""
        try:
            self._size_seen = os.fstat(fh.fileno()).st_size
        except (OSError, ValueError):
            self._size_seen = 0

    def read_lines(self) -> List[str]:
        """Return every complete line that became available since the last call."""
        lines: List[str] = []
        while True:
            chunk = self._fh.readline()
            if chunk:
                self._pending += chunk
                if not self._pending.endswith("\n"):
                    break  # writer mid-record; wait for the rest
                lines.append(self._pending)
                self._pending = ""
                continue
            if not self._reopen_if_replaced():
                break
            if self._pending:
                # The file we drained ends mid-line and will never grow
                # again; emit what we have rather than dropping it.
                lines.append(self._pending)
                self._pending = ""
        return lines

    def _reopen_if_replaced(self) -> bool:
        """Reopen the file by name if it was rotated or truncated.

        Returns True when the handle changed, so the caller can keep reading
        immediately; False when there is genuinely nothing new to do.
        """
        try:
            on_disk = os.stat(self._path)
        except OSError:
            # Rotated away and the replacement not created yet: keep the
            # stale handle open and retry on the next poll.
            return False
        try:
            current = os.fstat(self._fh.fileno())
        except (OSError, ValueError):
            current = None
        if current is not None and (current.st_dev, current.st_ino) == (
            on_disk.st_dev,
            on_disk.st_ino,
        ):
            if on_disk.st_size >= self._size_seen:
                self._size_seen = on_disk.st_size
                return False
            # Same inode but smaller than where we stood: truncated in place.
        try:
            # The replacement stays open until the next rotation, so a
            # ``with`` block would close it the moment it is handed over.
            replacement = open(  # pylint: disable=consider-using-with
                self._path, "r", encoding="utf-8", errors="replace"
            )
        except OSError:
            return False
        self._fh.close()
        self._fh = replacement
        # We are at the end of the file we now hold, so this is the size a
        # future shrink is measured against.
        self._size_seen = on_disk.st_size
        print(
            f"[llm-router] log file was rotated or truncated; following {self._path}",
            file=sys.stderr,
        )
        return True
