"""
Cost‑aware provider‑selection strategies.

Every other strategy in this package answers "which provider is *free*?".
None of them asked what a provider *charges*, even though the price is right
there in the provider's own ``pricing`` block — the same block the usage ledger
and ``llm_router_cost_usd_total`` already price a response with.  A model served
by a self‑hosted vLLM *and* by a hosted API is balanced evenly between them,
and every request that lands on the hosted one costs money the local one would
not have.

Two strategies, one estimate:

* :class:`CheapestStrategy` (``cheapest``) — every request goes to the provider
  that charges least for it.  No spread, no counters: the price list is the
  whole policy.  Failover still works, because a provider that answers with an
  error is dropped from the candidates before the strategy is asked again.
* :class:`CostWeightedStrategy` (``cost_weighted``) — traffic is spread over
  the providers in proportion to how cheap they are, so an expensive one keeps
  serving a slice of the traffic (capacity, a warm cache, a contract) without
  being preferred.

The estimate
------------
A provider is priced per million tokens in two directions, and the cost of one
request is ``input_per_mtok × prompt + output_per_mtok × completion``.  The
strategy is asked *before* the request is sent, so neither count is known yet;
:data:`DEFAULT_INPUT_TOKENS` and :data:`DEFAULT_OUTPUT_TOKENS` stand in for
them.  Only their *ratio* decides the ranking, so the defaults are a stated
assumption rather than a tuned number — and a caller that does know may put
``input_tokens`` / ``output_tokens`` (or a ``max_tokens`` family key) into
``options`` and get the real shape instead.

Both dimensions stay in the comparison on purpose.  A provider that is cheap on
input and dear on output is not "cheaper" in the abstract; with the assumed
shape it is ranked on the cost of an actual request rather than on whichever
half of the price list happens to be lower.

Unknown prices
--------------
A provider without a ``pricing`` block is treated as **the dearest known
provider** of that model, never as free.  "We do not know what it costs" is not
a reason to prefer it, and it makes declaring the price the way to be chosen.
When *no* provider of a model is priced, both strategies degrade to the
uniform distribution rather than guessing.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from llm_router_api.core.lb.strategy_interface import ChooseProviderStrategyI
from llm_router_api.core.lb.strategies.weighted import WeightedStrategy
from llm_router_api.core.pricing import ProviderPricing

#: Prompt tokens assumed for a request whose length nobody stated.
DEFAULT_INPUT_TOKENS = 1_000

#: Completion tokens assumed for the same request.  Half a prompt: replies are
#: usually shorter than what asked for them, while the output price is usually
#: several times the input price — so with these two numbers a request lands in
#: the same order of magnitude the price list is quoted in.
DEFAULT_OUTPUT_TOKENS = 500

#: Options keys carrying the prompt length, first match wins.
INPUT_TOKENS_KEYS = ("input_tokens", "prompt_tokens")

#: Options keys carrying the completion length.  The ``max_*`` family is the
#: client's own ceiling on the reply, which is the closest thing to it that
#: reaches the strategy.
OUTPUT_TOKENS_KEYS = (
    "output_tokens",
    "max_tokens",
    "max_completion_tokens",
    "max_new_tokens",
    "num_predict",
)


def _options_tokens(options: Optional[Dict[str, Any]]) -> Optional[Tuple[int, int]]:
    """
    Read a request's token shape out of *options*.

    Parameters
    ----------
    options : Optional[Dict[str, Any]]
        Request options, may be ``None``.

    Returns
    -------
    Optional[Tuple[int, int]]
        ``(input_tokens, output_tokens)`` when both could be read and are
        positive, else ``None`` — the caller then uses its assumptions.
    """
    if not options:
        return None

    def _first(keys: Tuple[str, ...]) -> Optional[int]:
        for key in keys:
            raw = options.get(key)
            if raw is None or isinstance(raw, bool):
                continue
            try:
                value = int(raw)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return None

    prompt = _first(INPUT_TOKENS_KEYS)
    completion = _first(OUTPUT_TOKENS_KEYS)
    if prompt is None or completion is None:
        return None
    return prompt, completion


def estimated_request_cost(
    provider: Dict[str, Any],
    input_tokens: int = DEFAULT_INPUT_TOKENS,
    output_tokens: int = DEFAULT_OUTPUT_TOKENS,
) -> Optional[float]:
    """
    Estimate what one request costs on *provider*.

    Parameters
    ----------
    provider : Dict[str, Any]
        Provider configuration; its ``pricing`` block is the source.
    input_tokens : int, default 1000
        Prompt tokens to price.
    output_tokens : int, default 500
        Completion tokens to price.

    Returns
    -------
    Optional[float]
        Cost of the request, or ``None`` when the provider declares no price at
        all (a declared ``0`` is a price — a self‑hosted provider is free).
    """
    pricing = ProviderPricing.from_config(provider)
    if pricing is None or not pricing.is_known():
        return None
    return pricing.cost_usd(input_tokens, output_tokens)


class CheapestStrategy(ChooseProviderStrategyI):
    """
    Select the provider that charges least for this request.

    Deterministic: ties are won by the provider configured first, so a fleet of
    identically priced providers behaves exactly like ``balanced`` over one
    counter‑free choice — every request goes to the first one.  Add a ``weight``
    or prices to break the tie, or use :class:`CostWeightedStrategy` when a
    spread is wanted.

    Parameters
    ----------
    models_config_path : str
        Path to ``models-config.json`` (used by the base class).
    logger : Optional[logging.Logger]
        Logger for the selection path.
    input_tokens : int, default 1000
        Prompt tokens assumed when *options* does not say.
    output_tokens : int, default 500
        Completion tokens assumed when *options* does not say.
    """

    def __init__(
        self,
        models_config_path: str,
        logger: Optional[logging.Logger] = None,
        input_tokens: int = DEFAULT_INPUT_TOKENS,
        output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    ) -> None:
        super().__init__(models_config_path=models_config_path, logger=logger)
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens

    def _shape(self, options: Optional[Dict[str, Any]]) -> Tuple[int, int]:
        """
        The token shape to price with: *options* when it states one.
        """

        stated = _options_tokens(options)
        if stated is None:
            return self._input_tokens, self._output_tokens
        return stated

    def get_provider(
        self,
        model_name: str,
        providers: List[Dict[str, Any]],
        options: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Return the cheapest provider of *model_name*.

        Parameters
        ----------
        model_name : str
            Name of the model being served.
        providers : List[Dict]
            Provider configurations of that model.
        options : Optional[Dict[str, Any]], default None
            Request options; may carry the token shape to price with.

        Returns
        -------
        Optional[Dict]
            The selected provider, or the first one when the model's providers
            are empty.

        Raises
        ------
        ValueError
            If *providers* is empty.
        """
        if not providers:
            raise ValueError(f"No providers configured for model '{model_name}'")

        input_tokens, output_tokens = self._shape(options)

        best: Optional[Dict[str, Any]] = None
        best_cost: Optional[float] = None
        for provider in providers:
            cost = estimated_request_cost(provider, input_tokens, output_tokens)
            if cost is None:
                # Unpriced: only worth taking when nothing else is.
                continue
            if best_cost is None or cost < best_cost:
                best, best_cost = provider, cost

        if best is not None:
            return best
        # Nobody of this model is priced — the price list has nothing to say.
        return providers[0]


class CostWeightedStrategy(WeightedStrategy):
    """
    Spread traffic in proportion to how cheap each provider is.

    The weight of a provider is

    .. math::

        w = \\mathrm{clamp}(weight) \\times \\frac{1}{1 + cost / cost_{max}}

    where ``cost`` is the estimated price of one request and ``cost_max`` the
    dearest estimate among the model's providers.  The ratio is dimensionless,
    so the same rule reads the same whether the fleet is priced in cents or in
    dollars, and a free provider (``cost = 0``) weighs exactly twice as much as
    the dearest one — a *preference*, not a monopoly; that is
    :class:`CheapestStrategy`'s job.

    A configured ``weight`` multiplies the result, so an operator can still say
    "this one has twice the GPUs" on top of the price.

    Parameters
    ----------
    models_config_path : str
        Path to ``models-config.json``.
    logger : Optional[logging.Logger]
        Logger for the selection path.
    redis_client : Optional[Any]
        Shared Redis client for the selection sequence; ``None`` falls back to
        in‑process counters.
    key_prefix : str
        Prefix of the Redis keys.
    ttl : int
        Optional TTL (seconds) of the counter keys.
    input_tokens : int, default 1000
        Prompt tokens assumed when *options* does not say.
    output_tokens : int, default 500
        Completion tokens assumed when *options* does not say.
    """

    def __init__(
        self,
        models_config_path: str,
        logger: Optional[logging.Logger] = None,
        redis_client: Optional[Any] = None,
        key_prefix: str = "llm-router:lb",
        ttl: int = 0,
        input_tokens: int = DEFAULT_INPUT_TOKENS,
        output_tokens: int = DEFAULT_OUTPUT_TOKENS,
    ) -> None:
        super().__init__(
            models_config_path=models_config_path,
            logger=logger,
            redis_client=redis_client,
            key_prefix=key_prefix,
            ttl=ttl,
        )
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens

    def _normalized_weights(
        self,
        providers: List[Dict[str, Any]],
        options: Optional[Dict[str, Any]] = None,
    ) -> List[float]:
        """
        Weight each provider by its cheapness.

        Parameters
        ----------
        providers : List[Dict]
            Provider configurations of the model.
        options : Optional[Dict[str, Any]], default None
            Request options; may carry the token shape to price with.

        Returns
        -------
        List[float]
            Normalized weights, one per provider, in the order given.
        """
        stated = _options_tokens(options)
        input_tokens, output_tokens = stated or (
            self._input_tokens,
            self._output_tokens,
        )
        costs = [
            estimated_request_cost(provider, input_tokens, output_tokens)
            for provider in providers
        ]
        known = [cost for cost in costs if cost is not None]
        if not known:
            # Nothing priced: no reason to prefer any of them.
            count = len(providers)
            return [1.0 / count] * count

        dearest = max(known)
        weights: List[float] = []
        for provider, cost in zip(providers, costs):
            # An unpriced provider is priced as the dearest one: unknown is not
            # a discount.
            effective = dearest if cost is None else cost
            price_weight = 1.0 / (1.0 + (effective / dearest if dearest else 0.0))
            weights.append(
                self._clamp_weight(provider.get("weight", 1.0)) * price_weight
            )

        total = sum(weights)
        if total <= 0.0:
            count = len(providers)
            return [1.0 / count] * count
        return [weight / total for weight in weights]
