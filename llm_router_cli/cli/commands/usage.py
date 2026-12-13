"""
``llm-router usage`` — token usage and cost, read straight from Redis.

    llm-router usage show                      # this month, every key
    llm-router usage show --key-id key-abc     # one key
    llm-router usage show --period 2026-11     # a month that already closed
    llm-router usage show --by-model --json    # machine‑readable
    llm-router usage show --url localhost:8080 # through a running server

The ledger is the same one the router writes to (``llm-router:usage:*``), so
the numbers match ``GET /api/usage`` and the ``budget_monthly_tokens`` gate.
It is read **directly from Redis** rather than through the running server: a
usage report is exactly what you reach for when the server is the thing that is
down, and no API key is needed to read your own counters.

Connection settings come from the same ``LLM_ROUTER_AUTH_REDIS_*`` variables the
router uses (overridable per flag), because the ledger shares that Redis.  A
Redis that is not configured, or that does not answer, is a failure and not a
report of zeros — a ledger nobody could read is not an empty ledger.

``--url`` is the other way in: ``GET /api/usage`` of a running server, which is
the **only** view of a router that keeps its ledger in the memory of its
workers.  A worker's counters are not a file and no Redis holds a copy, so when
the deployment runs without one, that endpoint is the report.
"""

from __future__ import annotations

import argparse
import json
import os

from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence, Tuple

from llm_router_cli.cli.commands.base import BaseCommand

#: Seconds to wait for ``GET /api/usage``.  Generous — the server answers from
#: memory — and finite, so a server that is up but wedged still fails.
SERVER_TIMEOUT_SECONDS = 10

#: Said under a report that came back from the memory backend over Redis: the
#: Redis was reachable enough to be named, the counters were not there, and the
#: place they *are* depends on whether the router runs with one.
_MEMORY_NOTE = (
    "Note: memory backend — no counter was read from Redis. A router that runs "
    "without one keeps its ledger in the memory of its workers, and a worker's "
    "ledger is not a file anyone can read from here: those numbers are behind "
    "GET /api/usage, or `usage show --url http://host:port`."
)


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
        show.add_argument(
            "--url",
            default=None,
            help="Read the report through a running server (GET /api/usage) "
            "instead of Redis — the only view of a router whose ledger lives "
            "in the memory of its workers",
        )
        show.add_argument(
            "--api-key",
            default=None,
            help="Bearer token sent to --url (only needed once auth is on)",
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
        cls._require_a_readable_ledger(client, kwargs)
        return TokenUsageLedger(redis_client=client)

    @staticmethod
    def _require_a_readable_ledger(client: Any, kwargs: Dict[str, Any]) -> None:
        """
        Fail when the ledger's Redis does not answer.

        A ledger that cannot be read degrades into the memory of the process
        running the command, which is empty — and a table of zeros built from
        an unreadable ledger is indistinguishable from a month with no traffic
        at all.  The ping is what tells the two apart, and it is asked before
        a single counter is read so the report cannot be built from a Redis
        nobody reached.
        """
        try:
            client.ping()
        except Exception as exc:  # refused, auth, bad RESP, DNS, timeout
            raise ValueError(
                f"Cannot read the usage ledger at {kwargs['host']}:"
                f"{kwargs['port']}/{kwargs['db']}: {exc}"
            ) from exc

    @classmethod
    def _snapshot(cls, args: argparse.Namespace) -> Tuple[Dict[str, Any], bool]:
        """
        Read one period's report and say where it came from.

        Returns
        -------
        Tuple[Dict[str, Any], bool]
            The report, and whether it was read through a server rather than
            out of Redis.

        Raises
        ------
        ValueError
            When neither the Redis nor the server could be read.
        """
        if getattr(args, "url", None):
            return cls._fetch_via_server(args), True
        return (
            cls._make_ledger(args).snapshot(
                key_id=getattr(args, "key_id", None),
                period=getattr(args, "period", None),
                with_models=bool(args.by_model),
            ),
            False,
        )

    @classmethod
    def _fetch_via_server(cls, args: argparse.Namespace) -> Dict[str, Any]:
        """
        Read the report through a running server's usage endpoint.

        This is the other way into the same numbers: the ledger of a router
        that runs without a Redis lives in the memory of its workers, and the
        endpoint is the only place that memory can be read from.

        Raises
        ------
        ValueError
            When the server does not answer, answers with a status, or answers
            with something that is not a report.
        """
        import requests

        from llm_router_api.base.constants import DEFAULT_API_PREFIX

        url = str(args.url).rstrip("/")
        if not url.startswith(("http://", "https://")):
            url = f"http://{url}"
        endpoint = f"{str(DEFAULT_API_PREFIX).rstrip('/')}/usage"

        params: Dict[str, Any] = {"by_model": "true" if args.by_model else "false"}
        if getattr(args, "key_id", None):
            params["key_id"] = args.key_id
        if getattr(args, "period", None):
            params["period"] = args.period

        headers: Dict[str, str] = {}
        if getattr(args, "api_key", None):
            headers["Authorization"] = f"Bearer {args.api_key}"

        try:
            response = requests.get(
                f"{url}{endpoint}",
                params=params,
                headers=headers,
                timeout=SERVER_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # refused, DNS, timeout, TLS
            raise ValueError(
                f"Cannot read the usage ledger at {url}{endpoint}: {exc}"
            ) from exc
        if response.status_code != 200:
            raise ValueError(
                f"{url}{endpoint} answered HTTP {response.status_code}"
                f"{cls._error_detail(response)}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise ValueError(f"{url}{endpoint} did not answer with JSON") from exc
        body = payload.get("body") if isinstance(payload, dict) else None
        if not isinstance(body, dict):
            raise ValueError(f"{url}{endpoint} answered without a report")
        return body

    @staticmethod
    def _error_detail(response: Any) -> str:
        """
        Return the server's own words about a failure, when they are words.

        A Flask error page is HTML, and 160 characters of it say nothing that
        ``HTTP 404`` did not already say.
        """
        text = (getattr(response, "text", "") or "").strip()
        return f": {text[:160]}" if text and not text.startswith("<") else ""

    @classmethod
    def _print_budget(cls, snapshot: Dict[str, Any]) -> None:
        """
        Print the calling key's budget block, when the server sent one.

        Only ``GET /api/usage`` carries it — the limit lives in the key's
        policy, which the auth middleware stashed on the request, while the
        ledger in Redis knows nothing about policies.
        """
        budget = snapshot.get("budget")
        if not isinstance(budget, dict) or not budget:
            return
        rows: List[List[str]] = []
        if budget.get("monthly_tokens") is not None:
            rows.append(
                [
                    "tokens",
                    cls._human_int(budget.get("used")),
                    cls._human_int(budget.get("monthly_tokens")),
                    cls._human_int(budget.get("remaining")),
                ]
            )
        if budget.get("monthly_cost_usd") is not None:
            rows.append(
                [
                    "cost",
                    cls._money(budget.get("cost_used")),
                    cls._money(budget.get("monthly_cost_usd")),
                    cls._money(budget.get("cost_remaining")),
                ]
            )
        if not rows:
            return
        print()
        print("Budget of this key:")
        print(
            cls._render_table(
                ["", "used", "limit", "remaining"],
                rows,
                aligns=("l", "r", "r", "r"),
            )
        )

    @classmethod
    def _do_show(cls, args: argparse.Namespace) -> int:
        """Print the usage report of one key (or of every key)."""
        key_id = getattr(args, "key_id", None)

        try:
            snapshot, via_server = cls._snapshot(args)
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

        if snapshot.get("backend") == "memory" and not via_server:
            print()
            print(_MEMORY_NOTE)

        cls._print_budget(snapshot)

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
