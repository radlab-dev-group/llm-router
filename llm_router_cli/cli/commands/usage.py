"""
``llm-router usage`` — token usage and cost, read straight from Redis.

    llm-router usage show                      # this month, every key
    llm-router usage show --key-id key-abc     # one key
    llm-router usage show --period 2026-11     # a month that already closed
    llm-router usage show --all --json         # machine‑readable

The ledger is the same one the router writes to (``llm-router:usage:*``), so
the numbers match ``/api/usage`` and the ``budget_monthly_tokens`` gate.  It is
read **directly from Redis** rather than through the running server: a usage
report is exactly what you reach for when the server is the thing that is down,
and no API key is needed to read your own counters.

Connection settings come from the same ``LLM_ROUTER_AUTH_REDIS_*`` variables the
router uses (overridable per flag), because the ledger shares that Redis.
Without a Redis the command says so instead of printing zeros — the in‑memory
ledger of a running server is not visible from here.
"""

from __future__ import annotations

import argparse
import json
import os

from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence

from llm_router_cli.cli.commands.base import BaseCommand


class UsageCommand(BaseCommand):
    """Top‑level ``usage`` command: per‑key token and cost accounting."""

    NAME: ClassVar[str] = "usage"
    HELP: ClassVar[str] = "Token usage and cost per key (reads the ledger in Redis)"
    SUBPARSER_DEST: ClassVar[str] = "usage_command"

    #: Environment prefix of the Redis the ledger lives in.
    REDIS_ENV_PREFIX: ClassVar[str] = "LLM_ROUTER_AUTH_REDIS_"

    # ------------------------------------------------------------------ #
    # Output helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _render_table(
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        *,
        aligns: Optional[Sequence[str]] = None,
        gap: str = "  ",
    ) -> str:
        """Render *headers* and *rows* as an aligned plain‑text table."""
        n_cols = len(headers)
        aligns = tuple(aligns or ("l" * n_cols))

        def width(col: int) -> int:
            return max(
                [len(str(headers[col]))] + [len(str(row[col])) for row in rows]
                or [len(str(headers[col]))]
            )

        def format_row(cells: Sequence[str]) -> str:
            parts = []
            for i, cell in enumerate(cells):
                text = str(cell)
                parts.append(
                    f"{text:>{width(i)}}"
                    if aligns[i] == "r"
                    else f"{text:<{width(i)}}"
                )
            return gap.join(parts)

        separator = gap.join("-" * width(i) for i in range(n_cols))
        lines = [format_row(headers), separator, *(format_row(r) for r in rows)]
        return "\n".join(lines)

    @staticmethod
    def _human_int(value: Any) -> str:
        """Return *value* with thousands separators."""
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return str(value)

    @staticmethod
    def _money(value: Any) -> str:
        """Return *value* as USD with cents."""
        try:
            return f"${float(value):,.4f}"
        except (TypeError, ValueError):
            return str(value)

    # ------------------------------------------------------------------ #
    # Argument helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _cli_or_env(args: Any, attr: str, env_name: str, default: Any = None) -> Any:
        """Resolve a value from *args*, then the environment, then *default*."""
        value = getattr(args, attr, None)
        if value is not None:
            return value
        env_value = os.environ.get(env_name)
        return default if env_value is None else env_value

    @classmethod
    def _add_redis_args(cls, p: argparse.ArgumentParser) -> None:
        """Add the ``--redis-*`` flags shared by every leaf sub‑command."""
        prefix = cls.REDIS_ENV_PREFIX
        p.add_argument(
            "--redis-host",
            default=None,
            help=f"Redis host of the usage ledger " f"(default: env {prefix}HOST)",
        )
        p.add_argument(
            "--redis-port",
            type=int,
            default=None,
            help=f"Redis port (default: env {prefix}PORT or 6379)",
        )
        p.add_argument(
            "--redis-db",
            type=int,
            default=None,
            help=f"Redis database (default: env {prefix}DB or 0)",
        )
        p.add_argument(
            "--redis-password",
            default=None,
            help=f"Redis password (default: env {prefix}PASSWORD)",
        )
        p.add_argument(
            "--redis-protocol",
            type=int,
            default=None,
            help=f"RESP protocol (default: env {prefix}PROTOCOL or 3)",
        )

    @classmethod
    def _register_show(cls, subparsers: "argparse._SubParsersAction[Any]") -> None:
        """Declare the ``show`` leaf sub‑command."""
        show = subparsers.add_parser(
            "show", help="Show token usage and cost for one period"
        )
        show.add_argument(
            "--key-id",
            default=None,
            help="Report a single key (default: every recorded key)",
        )
        show.add_argument(
            "--period",
            default=None,
            help="Month to report as YYYY-MM (default: the current month, UTC)",
        )
        show.add_argument(
            "--by-model",
            action="store_true",
            help="Also list the per-model roll-up rows",
        )
        show.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            help="Print the report as JSON instead of a table",
        )
        cls._add_redis_args(show)
        cls.add_verbose(show)

    # ------------------------------------------------------------------ #
    # Registration / dispatch
    # ------------------------------------------------------------------ #
    @classmethod
    def register_children(
        cls, subparsers: "argparse._SubParsersAction[Any]"
    ) -> None:
        """Declare the leaf sub‑commands of ``usage``."""
        cls._register_show(subparsers)

    @classmethod
    def dispatch(cls, args: argparse.Namespace) -> int:
        """Route on the parsed namespace (no re‑parsing of ``argv``)."""
        action = getattr(args, cls.SUBPARSER_DEST, None)
        handlers: Dict[str, Callable[[argparse.Namespace], int]] = {
            "show": cls._do_show,
        }
        handler = handlers.get(action) if isinstance(action, str) else None
        if handler is None:
            return cls.show_help(0)
        cls.apply_verbose(args)
        return handler(args)

    # ------------------------------------------------------------------ #
    # Implementation
    # ------------------------------------------------------------------ #
    @classmethod
    def _redis_kwargs(cls, args: argparse.Namespace) -> Dict[str, Any]:
        """Build the Redis connection kwargs from flags and environment."""
        prefix = cls.REDIS_ENV_PREFIX

        def _int(attr: str, suffix: str, default: int) -> int:
            return int(cls._cli_or_env(args, attr, prefix + suffix, default))

        return {
            "host": cls._cli_or_env(args, "redis_host", prefix + "HOST", ""),
            "port": _int("redis_port", "PORT", 6379),
            "db": _int("redis_db", "DB", 0),
            "password": cls._cli_or_env(args, "redis_password", prefix + "PASSWORD"),
            "protocol": _int("redis_protocol", "PROTOCOL", 3),
        }

    @classmethod
    def _make_ledger(cls, args: argparse.Namespace) -> Any:
        """
        Build a ledger bound to the Redis named by the flags/environment.

        Raises
        ------
        ValueError
            When no Redis host is configured — the in‑memory ledger of a
            running server is not reachable from the CLI.
        """
        from llm_router_api.core.usage import TokenUsageLedger

        kwargs = cls._redis_kwargs(args)
        if not kwargs["host"]:
            raise ValueError(
                "No Redis host for the usage ledger. Pass --redis-host or set "
                f"{cls.REDIS_ENV_PREFIX}HOST (the ledger lives in the auth Redis)."
            )

        import redis

        client = redis.Redis(
            host=kwargs["host"],
            port=kwargs["port"],
            db=kwargs["db"],
            password=kwargs["password"] or None,
            protocol=kwargs["protocol"],
            socket_connect_timeout=2,
            socket_timeout=3,
        )
        return TokenUsageLedger(redis_client=client)

    @classmethod
    def _do_show(cls, args: argparse.Namespace) -> int:
        """Print the usage report of one key (or of every key)."""
        key_id = getattr(args, "key_id", None)
        period = getattr(args, "period", None)

        try:
            ledger = cls._make_ledger(args)
            snapshot = ledger.snapshot(
                key_id=key_id, period=period, with_models=bool(args.by_model)
            )
        except ValueError as exc:
            return cls.fail(str(exc))
        except Exception as exc:  # connection refused, auth, bad RESP, …
            return cls.fail(f"Cannot read the usage ledger: {exc}")

        if args.as_json:
            print(json.dumps(snapshot, indent=2, ensure_ascii=False))
            return 0

        print(
            f"Period: {snapshot.get('period')}   Backend: {snapshot.get('backend')}"
        )
        if key_id:
            print(f"Key:    {key_id}")

        rows: List[List[str]] = [
            ["requests", cls._human_int(snapshot.get("requests"))],
            ["input tokens", cls._human_int(snapshot.get("input_tokens"))],
            ["output tokens", cls._human_int(snapshot.get("output_tokens"))],
            ["total tokens", cls._human_int(snapshot.get("total_tokens"))],
            ["cost", cls._money(snapshot.get("cost_usd"))],
        ]
        print(cls._render_table(["METRIC", "VALUE"], rows, aligns=("l", "r")))

        by_model = snapshot.get("by_model") or []
        if by_model:
            print()
            print("Per model:")
            model_rows = [
                [
                    row.get("model", "?"),
                    cls._human_int(row.get("requests")),
                    cls._human_int(row.get("total_tokens")),
                    cls._money(row.get("cost_usd")),
                ]
                for row in by_model
            ]
            print(
                cls._render_table(
                    ["model", "requests", "tokens", "cost"],
                    model_rows,
                    aligns=("l", "r", "r", "r"),
                )
            )
        elif not args.by_model and snapshot.get("backend") != "memory":
            print()
            print("Hint: --by-model adds the per-model roll-up.")
        return 0
