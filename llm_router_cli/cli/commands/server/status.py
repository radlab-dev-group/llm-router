"""
The status/reporting side: the ANSI helpers, the detail rows, the up/down
status cards, the ``status`` action (one instance or ``--all``) and the
one-line-per-instance summary.
"""

from __future__ import annotations

import argparse
import re
import sys

from pathlib import Path
from typing import Any, Dict, List, Tuple

from llm_router_cli.cli.env_defaults import DEFAULT_LOG_FILENAME

from .instances import DEFAULT_INSTANCE, discover_instances
from .logtail import _ANSI_RESET
from .pidfile import PidFile
from .runrecord import RunRecord
from .setup import Setup
from .spec import ServerCommandSpec


def _resolve_color(mode: str) -> bool:
    """Decide whether to emit ANSI colors for a ``--color`` *mode* value.

    ``auto`` (default) colors only when stdout is a TTY, so piped output stays
    clean; ``always``/``never`` force the choice.
    """
    if mode == "always":
        return True
    if mode == "never":
        return False
    return sys.stdout.isatty()


def _paint(enabled: bool, code: str, text: str) -> str:
    """Wrap *text* in an ANSI *code* when *enabled* is true, else return as-is."""
    if not enabled:
        return text
    return f"\033[{code}m{text}{_ANSI_RESET}"


#: Env variable names whose *values* must never be echoed verbatim.
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(password|passwd|secret|token|credential|api[_-]?key)"
)


def _is_sensitive(key: str) -> bool:
    """True if *key* names a credential whose value should be masked."""
    return bool(_SENSITIVE_KEY_RE.search(key))


#: Placeholder printed in place of a masked secret value.
_MASKED = "****"

#: Spellings of a recorded boolean value that mean "on" / "off" when a run
#: record is turned back into ``start`` flags by ``reload``.
_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})
_FALSE_TOKENS = frozenset({"0", "false", "no", "off"})


class StatusView:
    """Render the running/stopped status cards and report every instance."""

    def __init__(self, command: type[ServerCommandSpec]) -> None:
        self._command = command
        self._setup = Setup(command)

    def running_line(self, pid: int, record: Dict[str, Any]) -> str:
        """Build the one-line "Server is running (...)" summary."""
        pieces = [f"pid {pid}"]
        server = record.get("server")
        if server:
            pieces.append(str(server))
        env = self._setup.env_from_record(record)
        host = env.get("LLM_ROUTER_SERVER_HOST")
        port = env.get("LLM_ROUTER_SERVER_PORT")
        if host and host not in (
            "0.0.0.0",
            "127.0.0.1",
        ):  # nosec B104 - string compare, not a bind
            pieces.append(f"host {host}" + (f":{port}" if port else ""))
        elif port:
            pieces.append(f"port {port}")
        return "Server is running (" + ", ".join(pieces) + ")"

    def detail_rows(
        self, pid: int, pid_file: Path, record: Dict[str, Any]
    ) -> List[Tuple[str, str]]:
        """Key/value rows for the Details section (in display order)."""
        env = self._setup.env_from_record(record)
        rows: List[Tuple[str, str]] = [
            ("PID", str(pid)),
        ]
        instance_name = record.get("instance")
        if instance_name not in (None, DEFAULT_INSTANCE):
            rows.append(("Instance", str(instance_name)))
        rows.append(
            (
                "Log",
                str(
                    record.get("app_log_file")
                    or env.get("LLM_ROUTER_LOG_FILENAME")
                    or DEFAULT_LOG_FILENAME
                ),
            )
        )
        rows.append(("PID file", str(pid_file)))
        if record.get("started_at"):
            rows.append(("Started", str(record["started_at"])))
        if record.get("server"):
            rows.append(("Server", str(record["server"])))
        if env.get("LLM_ROUTER_SERVER_HOST"):
            rows.append(("Host", str(env["LLM_ROUTER_SERVER_HOST"])))
        if env.get("LLM_ROUTER_SERVER_PORT"):
            rows.append(("Port", str(env["LLM_ROUTER_SERVER_PORT"])))
        if record.get("models_config") or env.get("LLM_ROUTER_MODELS_CONFIG"):
            rows.append(
                (
                    "Models config",
                    str(
                        record.get("models_config")
                        or env.get("LLM_ROUTER_MODELS_CONFIG")
                    ),
                )
            )
        if record.get("command"):
            rows.append(
                ("Command", " ".join(str(part) for part in record["command"]))
            )
        return rows

    def kv_block(
        self,
        color: bool,
        title: str,
        rows: List[Tuple[str, str]],
    ) -> List[str]:
        """Render a two-column *rows* block (label padded to the widest key)."""
        lines = ["  " + _paint(color, "1;90", title)]
        if not rows:
            return lines
        width = max(len(key) for key, _ in rows)
        for key, value in rows:
            lines.append(
                "    " + _paint(color, "90", f"{key:<{width}}") + "  " + value
            )
        return lines

    def render_status_up(
        self,
        color: bool,
        pid: int,
        pid_file: Path,
        record: Dict[str, Any],
        show_env: bool,
    ) -> str:
        """Render the "running" card."""
        lines = [
            "  " + _paint(color, "1;32", "✓ All good"),
            "  " + _paint(color, "32", "●") + "  " + self.running_line(pid, record),
            "",
        ]
        lines.extend(
            self.kv_block(color, "Details", self.detail_rows(pid, pid_file, record))
        )

        if show_env:
            env = self._setup.env_from_record(record)
            if env:
                env_rows = [
                    (key, _MASKED if _is_sensitive(key) else str(env[key]))
                    for key in sorted(env)
                ]
                lines.append("")
                lines.extend(
                    self.kv_block(color, f"Environment ({len(env_rows)})", env_rows)
                )
            else:
                lines.append("")
                lines.append(
                    "  " + _paint(color, "90", "Environment (none recorded)")
                )
        return "\n".join(lines)

    def render_status_down(self, color: bool, pid_file: Path) -> str:
        """Render the "not running" card."""
        lines = [
            "  " + _paint(color, "1;31", "✗ Not running"),
            "  "
            + _paint(color, "31", "●")
            + "  Server is not running (no live process for this PID file).",
            "",
        ]
        lines.extend(self.kv_block(color, "Details", [("PID file", str(pid_file))]))
        return "\n".join(lines)

    def status_all(self, color: bool) -> int:
        """Print a compact one-line-per-instance summary."""
        instances = discover_instances()
        if not instances:
            print("No instances found.")
            return 1

        rows: List[Tuple[str, str, str]] = []
        running = 0
        for instance in instances:
            pid = PidFile(instance.pid_file).alive_pid()
            if pid is None:
                status = _paint(color, "31", "● stopped")
                detail = str(instance.pid_file)
            else:
                running += 1
                status = _paint(color, "32", "● running")
                detail = self.running_line(pid, RunRecord(instance.run_file).read())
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

    def show(self, args: argparse.Namespace) -> int:
        """Report whether the server is running, with its launch parameters."""
        conflict = self._setup.all_conflict(args)
        if conflict:
            return self._command.fail(conflict)
        color = _resolve_color(getattr(args, "color", "auto"))
        if getattr(args, "all", False):
            return self.status_all(color)

        instance, error = self._setup.instance(args)
        if error:
            return self._command.fail(error)
        assert instance is not None
        show_env = bool(getattr(args, "show_env", False))
        pid_file = self._setup.pid_file_for(args, instance)
        pid = PidFile(pid_file).alive_pid()
        if pid is None:
            print(self.render_status_down(color, pid_file))
            return 1

        record = RunRecord.for_pid_file(pid_file).read()
        print(self.render_status_up(color, pid, pid_file, record, show_env))
        return 0
