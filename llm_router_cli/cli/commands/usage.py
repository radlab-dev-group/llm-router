"""
``llm-router usage`` — token usage and cost, read straight from Redis.

    llm-router usage show                      # this month, every key
    llm-router usage show --key-id key-abc     # one key
    llm-router usage show --by-key             # every key, per‑model rows
    llm-router usage show --by-provider        # every model, per provider
    llm-router usage show --period 2026-11     # a month that already closed
    llm-router usage show --by-model --json    # machine‑readable
    llm-router usage show --url localhost:8080 # through a running server
    llm-router usage clear                     # delete this month's buckets
    llm-router usage clear --all-periods -y    # delete every month, no prompt
    llm-router usage clear --url localhost:8080 # through a running server

``--by-provider`` splits every model's row across the providers that served
it — the ids of the model config — and the provider rows sit under the
model's row and add up to it.

Every table carries a ``cached tokens`` column beside the input tokens: the
part of the prompt the provider served from its prefix cache.  It is a
subset of the input, not an addition to it — the total stays input + output
— and a month recorded before the field existed simply shows zeros there.
The ``cached cost`` column is the money half of the same split: what those
cached tokens cost on their own, at the ``cache`` price — a subset of the
input cost, the same way the count is a subset of the input tokens.

A vertical rule fences the per‑model and per‑key tables into their column
groups — the request count, the token counts, the costs per direction,
the total — so a wide table reads as its groups instead of one long row
of numbers.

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

``clear`` is the destructive half: it deletes the ledger buckets of one period
(or of every period) — the key buckets, the model roll‑ups, the per‑(key,
model) breakdown and the reservation buckets — and asks for a confirmation
unless ``--yes`` is given.  Prometheus counters are monotonic and are not
reset: what a clear rewinds is the ledger, the budget gate and ``/api/usage``.
It runs against Redis by default and against ``DELETE /api/usage`` with
``--url`` — the same two ways in as ``show``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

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
        separators: Optional[Sequence[int]] = None,
    ) -> str:
        """
        Render *headers* and *rows* as an aligned plain‑text table.

        *separators* names the columns after which a vertical rule is drawn,
        grouping them into blocks: the rule runs down every row — the header,
        the dash line and the data rows alike — so a wide table reads as its
        groups instead of one long row of numbers.
        """
        n_cols = len(headers)
        aligns = tuple(aligns or ("l" * n_cols))
        rules = set(separators or ())
        is_rule: List[bool] = []
        col_aligns: List[str] = []
        for i in range(n_cols):
            is_rule.append(False)
            col_aligns.append(aligns[i])
            if i in rules:
                is_rule.append(True)
                col_aligns.append("l")

        def expand(cells: Sequence[Any]) -> List[str]:
            out: List[str] = []
            for i, cell in enumerate(cells):
                out.append(str(cell))
                if i in rules:
                    out.append("|")
            return out

        header = expand(headers)
        body = [expand(row) for row in rows]

        def width(col: int) -> int:
            return max(
                [len(header[col])] + [len(row[col]) for row in body]
                or [len(header[col])]
            )

        def format_row(cells: Sequence[str]) -> str:
            parts = []
            for i, cell in enumerate(cells):
                text = str(cell)
                parts.append(
                    f"{text:>{width(i)}}"
                    if col_aligns[i] == "r"
                    else f"{text:<{width(i)}}"
                )
            return gap.join(parts)

        separator = gap.join(
            "|" if is_rule[i] else "-" * width(i) for i in range(len(header))
        )
        lines = [format_row(header), separator, *(format_row(r) for r in body)]
        return "\n".join(lines)

    @classmethod
    def _model_cells(cls, row: Dict[str, Any]) -> List[str]:
        """Return one usage row's cells: requests, the token split, the costs."""
        return [
            cls._human_int(row.get("requests")),
            cls._human_int(row.get("input_tokens")),
            cls._human_int(row.get("cached_tokens") or 0),
            cls._human_int(row.get("output_tokens")),
            cls._human_int(row.get("total_tokens")),
            cls._money(row.get("input_cost_usd")),
            cls._money(row.get("cached_cost_usd") or 0),
            cls._money(row.get("output_cost_usd")),
            cls._money(row.get("cost_usd")),
        ]

    @classmethod
    def _model_table(cls, rows: Sequence[Dict[str, Any]]) -> str:
        """
        Render per‑model rows with the columns the summary table has.

        A row that carries ``by_provider`` is followed by the rows of its
        providers — the provider's id in the model's column, indented — so
        the model's totals sit above the providers they split across.  The
        provider rows carry the same cells, which is what makes the split
        checkable: they add up to the model's row.

        A vertical rule fences the columns into their groups: the model's
        name, the request count, the token counts, the costs per direction,
        the total.
        """
        table: List[List[str]] = []
        for row in rows:
            table.append([row.get("model", "?"), *cls._model_cells(row)])
            for provider in row.get("by_provider") or []:
                table.append(
                    [
                        f"  {provider.get('provider_id') or '?'}",
                        *cls._model_cells(provider),
                    ]
                )
        return cls._render_table(
            [
                "model",
                "requests",
                "input tokens",
                "cached tokens",
                "output tokens",
                "total tokens",
                "input cost",
                "cached cost",
                "output cost",
                "cost",
            ],
            table,
            aligns=("l", "r", "r", "r", "r", "r", "r", "r", "r", "r"),
            separators=(0, 1, 5, 8, 9),
        )

    @staticmethod
    def _human_int(value: Any) -> str:
        """Return *value* with thousands separators."""
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return str(value)

    @staticmethod
    def _indent(table: str, prefix: str = "  ") -> str:
        """Return *table* with every line prefixed, for nested blocks."""
        return "\n".join(prefix + line for line in table.splitlines())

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
            "--by-key",
            action="store_true",
            help="Break the report down per key — every key with its own "
            "per-model rows",
        )
        show.add_argument(
            "--by-provider",
            action="store_true",
            help="Break every model row down by the providers that served it",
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

    @classmethod
    def _register_clear(cls, subparsers: "argparse._SubParsersAction[Any]") -> None:
        """Declare the ``clear`` leaf sub‑command."""
        clear = subparsers.add_parser(
            "clear",
            help="Delete the usage ledger buckets (tokens, cost, holds)",
        )
        clear.add_argument(
            "--period",
            default=None,
            help="Month to clear as YYYY-MM (default: the current month, UTC)",
        )
        clear.add_argument(
            "--all-periods",
            action="store_true",
            help="Clear every recorded month, not only one",
        )
        clear.add_argument(
            "-y",
            "--yes",
            action="store_true",
            help="Skip the confirmation prompt",
        )
        clear.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            help="Print the summary as JSON instead of a table",
        )
        clear.add_argument(
            "--url",
            default=None,
            help="Clear through a running server (DELETE /api/usage) instead "
            "of Redis — the only way into a ledger that lives in the memory "
            "of the workers",
        )
        clear.add_argument(
            "--api-key",
            default=None,
            help="Bearer token sent to --url (only needed once auth is on)",
        )
        cls._add_redis_args(clear)
        cls.add_verbose(clear)

    # ------------------------------------------------------------------ #
    # Registration / dispatch
    # ------------------------------------------------------------------ #
    @classmethod
    def register_children(
        cls, subparsers: "argparse._SubParsersAction[Any]"
    ) -> None:
        """Declare the leaf sub‑commands of ``usage``."""
        cls._register_show(subparsers)
        cls._register_clear(subparsers)

    @classmethod
    def dispatch(cls, args: argparse.Namespace) -> int:
        """Route on the parsed namespace (no re‑parsing of ``argv``)."""
        action = getattr(args, cls.SUBPARSER_DEST, None)
        handlers: Dict[str, Callable[[argparse.Namespace], int]] = {
            "show": cls._do_show,
            "clear": cls._do_clear,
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
    def _snapshot(
        cls, args: argparse.Namespace
    ) -> Tuple[Dict[str, Any], bool, Optional[Any]]:
        """
        Read one period's report and say where it came from.

        Returns
        -------
        Tuple[Dict[str, Any], bool, Optional[Any]]
            The report, and whether it was read through a server rather than
            out of Redis — plus the ledger itself when it came from Redis, so
            a second read (``--by-key``) reuses the connection instead of
            building another one.

        Raises
        ------
        ValueError
            When neither the Redis nor the server could be read.
        """
        if getattr(args, "url", None):
            return cls._fetch_via_server(args), True, None
        ledger = cls._make_ledger(args)
        by_provider = bool(getattr(args, "by_provider", False))
        return (
            ledger.snapshot(
                key_id=getattr(args, "key_id", None),
                period=getattr(args, "period", None),
                with_models=bool(args.by_model) or by_provider,
                with_providers=by_provider,
            ),
            False,
            ledger,
        )

    @staticmethod
    def _server_target(args: argparse.Namespace) -> Tuple[str, str]:
        """Return the normalized ``(base_url, endpoint_path)`` of ``--url``."""
        from llm_router_api.base.constants import DEFAULT_API_PREFIX

        url = str(args.url).rstrip("/")
        if not url.startswith(("http://", "https://")):
            url = f"http://{url}"
        endpoint = f"{str(DEFAULT_API_PREFIX).rstrip('/')}/usage"
        return url, endpoint

    @staticmethod
    def _server_headers(args: argparse.Namespace) -> Dict[str, str]:
        """Return the bearer header of ``--api-key``, when one was given."""
        headers: Dict[str, str] = {}
        if getattr(args, "api_key", None):
            headers["Authorization"] = f"Bearer {args.api_key}"
        return headers

    @classmethod
    def _server_body(cls, response: Any, url: str, endpoint: str) -> Dict[str, Any]:
        """
        Return the ``body`` of a server's response envelope.

        Raises
        ------
        ValueError
            When the response is a status, an HTML page, or not an envelope
            with a report inside.
        """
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

        url, endpoint = cls._server_target(args)

        by_provider = bool(getattr(args, "by_provider", False))
        params: Dict[str, Any] = {
            "by_model": "true" if args.by_model or by_provider else "false"
        }
        if getattr(args, "by_key", False):
            params["by_key"] = "true"
        if by_provider:
            params["by_provider"] = "true"
        if getattr(args, "key_id", None):
            params["key_id"] = args.key_id
        if getattr(args, "period", None):
            params["period"] = args.period

        try:
            response = requests.get(
                f"{url}{endpoint}",
                params=params,
                headers=cls._server_headers(args),
                timeout=SERVER_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # refused, DNS, timeout, TLS
            raise ValueError(
                f"Cannot read the usage ledger at {url}{endpoint}: {exc}"
            ) from exc
        return cls._server_body(response, url, endpoint)

    @classmethod
    def _clear_via_server(
        cls,
        args: argparse.Namespace,
        period: Optional[str],
        all_periods: bool,
    ) -> Dict[str, Any]:
        """
        Clear the ledger through a running server (``DELETE /api/usage``).

        The memory‑ledger sibling of ``--url`` on ``show``: a worker's ledger
        is not a file anyone can reach from here, and the server's own
        ``DELETE`` is the only door into it.

        Raises
        ------
        ValueError
            When the server does not answer, answers with a status, or answers
            with something that is not a summary.
        """
        import requests

        url, endpoint = cls._server_target(args)

        params: Dict[str, Any] = {}
        if period:
            params["period"] = period
        if all_periods:
            params["all_periods"] = "true"

        try:
            response = requests.delete(
                f"{url}{endpoint}",
                params=params,
                headers=cls._server_headers(args),
                timeout=SERVER_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # refused, DNS, timeout, TLS
            raise ValueError(
                f"Cannot clear the usage ledger at {url}{endpoint}: {exc}"
            ) from exc
        return cls._server_body(response, url, endpoint)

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
        """Print the usage report of one key, of every key, or per key."""
        key_id = getattr(args, "key_id", None)
        by_key = bool(getattr(args, "by_key", False))

        try:
            snapshot, via_server, ledger = cls._snapshot(args)
        except ValueError as exc:
            return cls.fail(str(exc))
        except Exception as exc:  # connection refused, auth, bad RESP, …
            return cls.fail(f"Cannot read the usage ledger: {exc}")

        keys_rows: Optional[List[Dict[str, Any]]] = None
        if by_key:
            if via_server:
                # The server already answered the per‑key question.
                keys_rows = snapshot.get("keys") or []
            elif ledger is not None:
                keys_rows = (
                    ledger.keys_snapshot(
                        period=getattr(args, "period", None), key_id=key_id
                    ).get("keys")
                    or []
                )

        if args.as_json:
            payload = snapshot
            if by_key and not via_server and keys_rows is not None:
                payload = dict(snapshot)
                payload["keys"] = keys_rows
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0

        print(
            f"Period: {snapshot.get('period')}   Backend: {snapshot.get('backend')}"
        )
        if key_id:
            print(f"Key:    {key_id}")

        rows: List[List[str]] = [
            ["requests", cls._human_int(snapshot.get("requests"))],
            ["input tokens", cls._human_int(snapshot.get("input_tokens"))],
            ["cached tokens", cls._human_int(snapshot.get("cached_tokens") or 0)],
            ["output tokens", cls._human_int(snapshot.get("output_tokens"))],
            ["total tokens", cls._human_int(snapshot.get("total_tokens"))],
            ["input cost", cls._money(snapshot.get("input_cost_usd"))],
            ["cached cost", cls._money(snapshot.get("cached_cost_usd") or 0)],
            ["output cost", cls._money(snapshot.get("output_cost_usd"))],
            ["cost", cls._money(snapshot.get("cost_usd"))],
        ]
        print(cls._render_table(["METRIC", "VALUE"], rows, aligns=("l", "r")))

        if snapshot.get("backend") == "memory" and not via_server:
            print()
            print(_MEMORY_NOTE)

        cls._print_budget(snapshot)

        if by_key:
            cls._print_keys(keys_rows or [])

        by_model = snapshot.get("by_model") or []
        if by_model:
            print()
            print("Per model:")
            print(cls._model_table(by_model))
        elif not args.by_model and snapshot.get("backend") != "memory":
            print()
            print("Hint: --by-model adds the per-model roll-up.")
        return 0

    @classmethod
    def _print_keys(cls, rows: Sequence[Dict[str, Any]]) -> None:
        """
        Print one block per key: its totals, then its per‑model rows.

        The fleet‑wide ``--by-model`` roll‑up answers "what did this model
        cost everyone"; this answers the other half — "what did *this* key
        spend, and on what" — which only the per‑(key, model) buckets know.
        A key recorded before the breakdown existed simply shows its totals.

        The totals table is fenced into its groups the same way — the
        request count, the token counts, the costs per direction, the total
        — without the name column.
        """
        print()
        print(f"Keys: {len(rows)}")
        for row in rows:
            print()
            print(row.get("key_id") or "?")
            print(
                cls._indent(
                    cls._render_table(
                        [
                            "requests",
                            "input tokens",
                            "cached tokens",
                            "output tokens",
                            "total tokens",
                            "input cost",
                            "cached cost",
                            "output cost",
                            "cost",
                        ],
                        [
                            [
                                cls._human_int(row.get("requests")),
                                cls._human_int(row.get("input_tokens")),
                                cls._human_int(row.get("cached_tokens") or 0),
                                cls._human_int(row.get("output_tokens")),
                                cls._human_int(row.get("total_tokens")),
                                cls._money(row.get("input_cost_usd")),
                                cls._money(row.get("cached_cost_usd") or 0),
                                cls._money(row.get("output_cost_usd")),
                                cls._money(row.get("cost_usd")),
                            ]
                        ],
                        aligns=("r",) * 9,
                        separators=(0, 4, 7, 8),
                    )
                )
            )
            by_model = row.get("by_model") or []
            if by_model:
                print()
                print("  Per model:")
                print(cls._indent(cls._model_table(by_model)))

    # ------------------------------------------------------------------ #
    # clear
    # ------------------------------------------------------------------ #
    @classmethod
    def _do_clear(cls, args: argparse.Namespace) -> int:
        """Delete the usage ledger buckets and report what went."""
        period = getattr(args, "period", None)
        all_periods = bool(getattr(args, "all_periods", False))
        if period and all_periods:
            return cls.fail("--period and --all-periods are mutually exclusive.")

        from llm_router_api.core.usage import current_period

        scope = (
            "every recorded period"
            if all_periods
            else f"period {period or current_period()}"
        )

        if not getattr(args, "yes", False):
            if not sys.stdin.isatty():
                return cls.fail(
                    "usage clear deletes the ledger — re-run with --yes to "
                    "skip the confirmation (stdin is not a terminal)."
                )
            answer = input(
                f"Clear the usage ledger ({scope})? Type 'yes' to confirm: "
            )
            if answer.strip().lower() not in ("y", "yes"):
                print("Aborted — nothing was deleted.")
                return 0

        try:
            if getattr(args, "url", None):
                summary = cls._clear_via_server(
                    args, period=period, all_periods=all_periods
                )
            else:
                summary = cls._make_ledger(args).clear(
                    period=period, all_periods=all_periods
                )
        except ValueError as exc:
            return cls.fail(str(exc))
        except Exception as exc:  # connection refused, auth, bad RESP, …
            return cls.fail(f"Cannot clear the usage ledger: {exc}")

        if args.as_json:
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        cls._print_clear_summary(summary)
        return 0

    @classmethod
    def _print_clear_summary(cls, summary: Dict[str, Any]) -> None:
        """Print what ``clear`` deleted, counted by bucket kind."""
        scope = (
            "every period"
            if summary.get("all_periods")
            else f"period {summary.get('period')}"
        )
        print(
            f"Cleared the usage ledger — {scope}, "
            f"backend {summary.get('backend')}:"
        )
        if not summary.get("buckets"):
            print("  nothing to clear — the ledger was already empty.")
            return
        rows = [
            ["key buckets", cls._human_int(summary.get("keys"))],
            ["model roll-ups", cls._human_int(summary.get("models"))],
            ["per-key model buckets", cls._human_int(summary.get("key_models"))],
            ["provider roll-ups", cls._human_int(summary.get("providers"))],
            ["reservation buckets", cls._human_int(summary.get("reservations"))],
            ["tokens freed", cls._human_int(summary.get("tokens"))],
            ["holds released", cls._human_int(summary.get("reserved_tokens"))],
            ["cost freed", cls._money(summary.get("cost_usd"))],
        ]
        print(cls._render_table(["", "VALUE"], rows, aligns=("l", "r")))
        print()
        print(
            "Note: Prometheus counters (llm_router_tokens_total) are monotonic "
            "and keep accumulating — a clear resets the ledger, the budget "
            "gate and GET /api/usage, not the metrics feed."
        )
