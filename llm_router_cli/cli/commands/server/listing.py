"""
The ``server list`` action: one row per known instance, rendered as a
table or as JSON for scripts.
"""

from __future__ import annotations

import argparse
import json

from typing import Any, Dict

from .instances import InstancePaths, discover_instances
from .pidfile import PidFile
from .runrecord import RunRecord
from .setup import Setup
from .spec import ServerCommandSpec
from .status import _paint, _resolve_color


class InstanceListing:
    """Report every instance that has state on disk (running or not)."""

    def __init__(self, command: type[ServerCommandSpec]) -> None:
        self._setup = Setup(command)

    def list_entry(self, instance: InstancePaths) -> Dict[str, Any]:
        """Collect the ``list`` row of *instance* (run record + live PID)."""
        pid = PidFile(instance.pid_file).alive_pid()
        record = RunRecord(instance.run_file).read()
        env = self._setup.env_from_record(record)
        return {
            "name": instance.name,
            "status": "running" if pid is not None else "stopped",
            "pid": pid,
            "port": env.get("LLM_ROUTER_SERVER_PORT"),
            "server": record.get("server") or env.get("LLM_ROUTER_SERVER_TYPE"),
            "started_at": record.get("started_at"),
            "pid_file": str(instance.pid_file),
            "log_file": record.get("log_file") or str(instance.daemon_log),
            "app_log_file": record.get("app_log_file")
            or (str(instance.app_log) if instance.named else ""),
            "models_config": record.get("models_config")
            or env.get("LLM_ROUTER_MODELS_CONFIG"),
        }

    def show(self, args: argparse.Namespace) -> int:
        """Print every known instance (``--json`` for scripting)."""
        entries = [self.list_entry(item) for item in discover_instances()]
        if getattr(args, "json", False):
            print(json.dumps(entries, indent=2))
            return 0

        if not entries:
            print("no instances found")
            return 0

        color = _resolve_color(getattr(args, "color", "auto"))
        headers = ("NAME", "STATUS", "PID", "PORT", "SERVER", "STARTED", "LOG")
        rows = [
            [
                entry["name"],
                f"● {entry['status']}",
                "-" if entry["pid"] is None else str(entry["pid"]),
                "-" if entry["port"] is None else str(entry["port"]),
                entry["server"] or "-",
                entry["started_at"] or "-",
                entry["app_log_file"] or entry["log_file"] or "-",
            ]
            for entry in entries
        ]
        widths = [
            max([len(header)] + [len(row[column]) for row in rows])
            for column, header in enumerate(headers)
        ]
        lines = [
            _paint(
                color,
                "1;90",
                "  ".join(
                    header.ljust(widths[column])
                    for column, header in enumerate(headers)
                ).rstrip(),
            )
        ]
        for row in rows:
            cells = []
            for column, cell in enumerate(row):
                if column == len(row) - 1:
                    cells.append(cell)
                    continue
                padded = cell.ljust(widths[column])
                if column == 1:
                    padded = _paint(
                        color,
                        "32" if cell.endswith("running") else "31",
                        padded.rstrip(),
                    )
                cells.append(padded)
            lines.append("  ".join(cells).rstrip())
        print("\n".join(lines))
        return 0
