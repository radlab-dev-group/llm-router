"""
llm_router_api.endpoints.builtin.builtin_usage
==============================================

Built‑in endpoint that reports **token usage and cost**.  It exposes a single
endpoint class, :class:`Usage`, which implements a ``GET`` request returning
what the calling key has consumed in a month, and — for operators — what every
key (or one named key) consumed.

The numbers come from the ledger in :mod:`llm_router_api.core.usage`, so they
are the same ones ``budget_monthly_tokens`` is enforced against.  Prometheus
still owns the aggregates (``llm_router_tokens_total`` /
``llm_router_cost_usd_total``); this endpoint owns the per‑key view, which a
metric label would not survive.

The module carries a second class, :class:`UsageClear` — a ``DELETE`` on the
same route, registered beside the ``GET`` — which deletes the ledger buckets
of one period (or of every period).  It is the server‑side half of
``llm-router usage clear`` and the only way to clear a router whose ledger
lives in the memory of its workers, where no Redis can be reached from outside.
"""

from typing import Any, Dict, List, Optional

from rdl_ml_utils.handlers.prompt_handler import PromptHandler

from llm_router_api.core.decorators import EP
from llm_router_api.core.model_handler import ModelHandler
from llm_router_api.base.constants import REST_API_LOG_LEVEL
from llm_router_api.endpoints.endpoint_i import EndpointWithHttpRequestI


class Usage(EndpointWithHttpRequestI):
    """
    Token usage and cost of one key (or of every key).

    Registered at ``/api/usage`` — ``dont_add_api_prefix`` is ``False``, so
    ``LLM_ROUTER_EP_PREFIX`` (``/api`` by default) is prepended.
    Auth: **not public by default** — like ``/api/ping`` and ``/api/version``,
    the bare ``/usage`` is not in ``LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS``, so a key
    with the ``builtin`` permission is required once
    ``LLM_ROUTER_AUTH_ENABLED`` is on.

    Query parameters (all optional):

    ``key_id``
        Report another key.  Without it the calling key is reported, which is
        the only view a client needs.  There is no role system, so a key that
        may reach ``/api/usage`` may also read another key's totals — restrict
        the endpoint in the policy if that matters in your deployment.
    ``period``
        ``YYYY-MM`` of the month to report; the current month by default.
    ``by_model``
        ``false`` / ``0`` to skip the per‑model roll‑up rows.
    ``by_key``
        ``true`` / ``1`` to add a ``keys`` array: every key with its totals
        and its own per‑model breakdown rows (``usage show --by-key``).  Opt‑in
        because the breakdown is a second scan of the ledger, and the common
        view is the caller's own report.
    ``by_provider``
        ``true`` / ``1`` to attach the per‑provider rows to every ``by_model``
        row: what each of the model's providers served, under the ids the
        model config names them by (``usage show --by-provider``).  Opt‑in for
        the same reason as ``by_key``.

    Attributes:
        REQUIRED_ARGS (list): Empty list – no required arguments.
        OPTIONAL_ARGS (list): ``key_id``, ``period``, ``by_model``, ``by_key``,
        ``by_provider``.
        SYSTEM_PROMPT_NAME (dict): Not set - as None
    """

    EP_DONT_NEED_GUARDRAIL_AND_MASKING = True

    REQUIRED_ARGS: List[str] = []
    OPTIONAL_ARGS = ["key_id", "period", "by_model", "by_key", "by_provider"]
    #: This endpoint answers from the ledger; it has no prompt of its own.
    SYSTEM_PROMPT_NAME: Any = None

    #: Fields of the ledger response that are summed, not copied.
    _SUMMARY_FIELDS = (
        "requests",
        "input_tokens",
        "cached_tokens",
        "output_tokens",
        "total_tokens",
        "input_cost_usd",
        "cached_cost_usd",
        "output_cost_usd",
        "cost_usd",
    )

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        model_handler: Optional[ModelHandler] = None,
        prompt_handler: Optional[PromptHandler] = None,
        ep_name: str = "usage",
        dont_add_api_prefix: bool = False,
    ):
        """
        Initialize the ``Usage`` endpoint.

        Parameters
        ----------
        logger_file_name : Optional[str]
            Name of the log file; if omitted a default logger configuration is used.
        logger_level : Optional[str]
            Logging level; defaults to :data:`REST_API_LOG_LEVEL`.
        model_handler : Optional[ModelHandler]
            Model handler instance (unused by this endpoint).
        prompt_handler : Optional[PromptHandler]
            Prompt handler instance (unused by this endpoint).
        ep_name : str
            Endpoint name used for routing; defaults to ``"usage"``.
        dont_add_api_prefix : bool
            When ``True`` the global API prefix is not added to the route.
        """
        super().__init__(
            method="GET",
            ep_name=ep_name,
            logger_file_name=logger_file_name,
            logger_level=logger_level,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=dont_add_api_prefix,
            api_types=["builtin"],
        )

    @EP.response_time
    def prepare_payload(
        self, params: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Build the usage report.

        Parameters
        ----------
        params : Optional[Dict[str, Any]]
            Query parameters of the request (``key_id``, ``period``,
            ``by_model``, ``by_key``, ``by_provider``); all optional.

        Returns
        -------
        Dict
            ``{"status": True, "body": {...}}`` with the totals, the cost, the
            budget of the calling key (when its policy declares one) and the
            per‑model roll‑up — plus, when ``by_key`` is on, the per‑key
            breakdown in ``body["keys"]``, and when ``by_provider`` is on, the
            providers' rows under every ``by_model`` row.
        """
        from flask import g, has_request_context

        from llm_router_api.core.usage import current_key_id, get_usage_ledger

        params = params or {}
        self.direct_return = True

        caller_key_id = current_key_id()
        requested = str(params.get("key_id") or "").strip()
        key_id = requested or (
            None if caller_key_id == "anonymous" else caller_key_id
        )

        ledger = get_usage_ledger()
        with_models = str(params.get("by_model", "true")).strip().lower() not in (
            "false",
            "0",
            "no",
        )
        by_key = str(params.get("by_key", "false")).strip().lower() in (
            "true",
            "1",
            "yes",
            "t",
        )
        by_provider = str(params.get("by_provider", "false")).strip().lower() in (
            "true",
            "1",
            "yes",
            "t",
        )
        period = str(params.get("period") or "").strip() or None
        snapshot = ledger.snapshot(
            key_id=key_id,
            period=period,
            with_models=with_models,
            with_providers=by_provider,
        )

        body: Dict[str, Any] = {
            field: snapshot.get(field) for field in self._SUMMARY_FIELDS
        }
        body.update(
            {
                "period": snapshot.get("period"),
                "key_id": requested or key_id or "*",
                "backend": snapshot.get("backend"),
                "currency": "USD",
            }
        )
        if with_models:
            body["by_model"] = snapshot.get("by_model") or []

        if by_key:
            body["keys"] = (
                ledger.keys_snapshot(key_id=requested or None, period=period).get(
                    "keys"
                )
                or []
            )

        budget = self._budget_block(g, has_request_context, caller_key_id, requested)
        if budget:
            body["budget"] = budget

        return self.return_response_ok(body)

    @staticmethod
    def _budget_block(
        g: Any,
        has_request_context: Any,
        caller_key_id: str,
        requested: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Return the budget block of the *calling* key, when it has one.

        The limit is stashed on ``g`` by the auth middleware, which is the only
        place that knows the key's policy without a round trip to the key store.

        Parameters
        ----------
        g : Any
            Flask's request‑scoped ``g``.
        has_request_context : Any
            :func:`flask.has_request_context`, injected to keep the import local.
        caller_key_id : str
            Key that authenticated the request.
        requested : str
            The ``key_id`` query parameter, when given.

        Returns
        -------
        Optional[Dict[str, Any]]
            ``{"monthly_tokens", "used", "remaining", "exceeded"}`` and, when
            the policy declares a cost budget as well, the same four under
            ``monthly_cost_usd`` / ``cost_used`` / ``cost_remaining`` /
            ``cost_exceeded``.  ``None`` when the key has no budget at all.
        """
        if not has_request_context():
            return None
        total = getattr(g, "api_key_budget", None)
        cost_total = getattr(g, "api_key_budget_cost_usd", None)
        if not total and cost_total is None:
            return None
        # Another key's report would show the *caller's* limit next to someone
        # else's usage — only the caller's own view may carry a budget.
        if requested and requested != caller_key_id:
            return None

        block: Dict[str, Any] = {}
        if total:
            used = int(getattr(g, "api_key_tokens_used", 0) or 0)
            block.update(
                {
                    "monthly_tokens": int(total),
                    "used": used,
                    "remaining": max(0, int(total) - used),
                    "exceeded": used >= int(total),
                }
            )
        if cost_total is not None:
            cost_used = float(getattr(g, "api_key_cost_used", 0.0) or 0.0)
            block.update(
                {
                    "monthly_cost_usd": float(cost_total),
                    "cost_used": round(cost_used, 6),
                    "cost_remaining": round(
                        max(0.0, float(cost_total) - cost_used), 6
                    ),
                    "cost_exceeded": cost_used >= float(cost_total),
                }
            )
        return block


class UsageClear(EndpointWithHttpRequestI):
    """
    Deletes the usage ledger — ``DELETE /api/usage``.

    The server‑side half of ``llm-router usage clear``: it removes the key
    buckets, the model roll‑ups, the per‑(key, model) breakdown and the
    reservation buckets of one period, or of every period, and answers with
    what went.  Prometheus counters are monotonic and are **not** reset — the
    ledger, the budget gate's settled history and ``/api/usage`` are.

    Auth: **not public** — like the ``GET`` on the same route, the bare
    ``/usage`` is not in ``LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS``, so the
    ``delete:/api/usage`` entry of the permission map asks for the ``builtin``
    permission once ``LLM_ROUTER_AUTH_ENABLED`` is on.

    Query parameters (all optional):

    ``period``
        ``YYYY-MM`` of the month to clear; the current month by default.
    ``all_periods``
        ``true`` / ``1`` to clear every recorded month instead of one.

    Attributes:
        REQUIRED_ARGS (list): Empty list – no required arguments.
        OPTIONAL_ARGS (list): ``period``, ``all_periods``.
        SYSTEM_PROMPT_NAME (dict): Not set - as None
    """

    EP_DONT_NEED_GUARDRAIL_AND_MASKING = True

    REQUIRED_ARGS: List[str] = []
    OPTIONAL_ARGS = ["period", "all_periods"]
    #: This endpoint answers from the ledger; it has no prompt of its own.
    SYSTEM_PROMPT_NAME: Any = None
    #: The base class allows ``GET``/``POST``; a clear is addressed by
    #: ``DELETE`` on the route its ``GET`` sibling already owns.  The verb is
    #: allowed here and only here, so the base contract stays as narrow as it
    #: was for every other endpoint.
    METHODS = ["GET", "POST", "DELETE"]

    def __init__(
        self,
        logger_file_name: Optional[str] = None,
        logger_level: Optional[str] = REST_API_LOG_LEVEL,
        model_handler: Optional[ModelHandler] = None,
        prompt_handler: Optional[PromptHandler] = None,
        ep_name: str = "usage",
        dont_add_api_prefix: bool = False,
    ):
        """
        Initialize the ``UsageClear`` endpoint.

        Parameters
        ----------
        logger_file_name : Optional[str]
            Name of the log file; if omitted a default logger configuration is used.
        logger_level : Optional[str]
            Logging level; defaults to :data:`REST_API_LOG_LEVEL`.
        model_handler : Optional[ModelHandler]
            Model handler instance (unused by this endpoint).
        prompt_handler : Optional[PromptHandler]
            Prompt handler instance (unused by this endpoint).
        ep_name : str
            Endpoint name used for routing; defaults to ``"usage"``.
        dont_add_api_prefix : bool
            When ``True`` the global API prefix is not added to the route.
        """
        super().__init__(
            method="DELETE",
            ep_name=ep_name,
            logger_file_name=logger_file_name,
            logger_level=logger_level,
            prompt_handler=prompt_handler,
            model_handler=model_handler,
            dont_add_api_prefix=dont_add_api_prefix,
            api_types=["builtin"],
        )

    @EP.response_time
    def prepare_payload(
        self, params: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        Delete the ledger buckets and return what went.

        Parameters
        ----------
        params : Optional[Dict[str, Any]]
            Query parameters of the request (``period``, ``all_periods``);
            all optional.

        Returns
        -------
        Dict
            ``{"status": True, "body": {...}}`` with the clear summary: the
            bucket counts by kind and the tokens/cost the deleted buckets had
            added up to.
        """
        from llm_router_api.core.usage import get_usage_ledger

        params = params or {}
        self.direct_return = True

        period = str(params.get("period") or "").strip() or None
        all_periods = str(params.get("all_periods", "false")).strip().lower() in (
            "true",
            "1",
            "yes",
            "t",
        )

        ledger = get_usage_ledger()
        summary = ledger.clear(period=period, all_periods=all_periods)
        return self.return_response_ok(summary)
