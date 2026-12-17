"""
The ``server log`` action: resolve which log to follow and follow it.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from pathlib import Path

from llm_router_cli.cli.env_defaults import DEFAULT_LOG_FILENAME

from .instances import InstancePaths
from .logtail import RotatingLogFollower, colorize_line, tail_lines
from .runrecord import (
    RunRecord,
    anchor_log_name,
    resolve_instance_app_log,
)
from .setup import Setup
from .spec import ServerCommandSpec

#: Poll interval while following a log file for new lines.
_LOG_FOLLOW_POLL_SECONDS = 0.5


class LogAction:
    """Tail (and by default follow) the server log with colored levels."""

    def __init__(self, command: type[ServerCommandSpec]) -> None:
        self._command = command
        self._setup = Setup(command)

    def resolve_log_file(
        self, args: argparse.Namespace, instance: InstancePaths
    ) -> Path:
        """Resolve the log file for ``server log``.

        Explicit ``--log-file`` wins. Otherwise the application's own log:
        ``app_log_file`` from the run record (written at start, even in
        ``--foreground`` mode), else the shell's ``LLM_ROUTER_LOG_FILENAME``
        (anchored to the instance directory for a named instance, to the CWD
        for the legacy ``default`` one), else the instance's own log file.
        """
        if args.log_file:
            return Path(args.log_file).expanduser()
        pid_file = self._setup.pid_file_for(args, instance)
        record = RunRecord.for_pid_file(pid_file).read()
        app_log = record.get("app_log_file")
        if app_log:
            return Path(app_log).expanduser()
        name = os.environ.get("LLM_ROUTER_LOG_FILENAME")
        if instance.named and instance.app_log is not None:
            return Path(resolve_instance_app_log(instance, name, create=False))
        if name:
            return Path(anchor_log_name(name))
        return Path(anchor_log_name(DEFAULT_LOG_FILENAME))

    def follow(self, args: argparse.Namespace) -> int:
        """Tail (and by default follow) the server log with colored levels."""
        instance, error = self._setup.instance(args)
        if error:
            return self._command.fail(error)
        assert instance is not None
        log_file = self.resolve_log_file(args, instance)
        if not log_file.exists():
            print(
                f"Log file not found: {log_file}\n"
                f"Start the server first: {self._setup.hint('start', instance)}\n"
                "To follow the daemon's console log explicitly:\n"
                f"  llm-router server log --log-file {instance.daemon_log}",
                file=sys.stderr,
            )
            return 1

        color = args.color
        if color == "auto":
            color = "always" if sys.stdout.isatty() else "never"

        with open(log_file, "r", encoding="utf-8", errors="replace") as fh:
            for line in tail_lines(fh, args.lines):
                print(colorize_line(line.rstrip("\n"), color))

            if args.no_follow:
                return 0

            follower = RotatingLogFollower(log_file, fh)
            try:
                while True:
                    lines = follower.read_lines()
                    if lines:
                        for line in lines:
                            print(
                                colorize_line(line.rstrip("\n"), color), flush=True
                            )
                    else:
                        time.sleep(_LOG_FOLLOW_POLL_SECONDS)
            except KeyboardInterrupt:
                return 0
