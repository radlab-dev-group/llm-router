"""
llm_router_api.core.pricing
===========================

Token pricing — the money half of :mod:`llm_router_api.core.usage`.

A provider declares ``pricing`` on its own entry of ``providers`` /
``providers_sleep``::

    {
      "qwen_models": {
        "qwen/qwen3-coder:30b": {
          "providers": [
            {"id": "…", "api_type": "bedrock",
             "pricing": {"input": 0.9, "output": 3.5}},
            {"id": "…", "api_type": "vertex_ai",
             "pricing": {"input": 0.6, "output": 2.8}}
          ]
        }
      }
    }

Both numbers are **USD per 1 million tokens**.  The price belongs on the
provider, because the provider is the unit that actually answers the request:
the same model behind a local vLLM and behind Bedrock is billed differently, and
a failover leg to a cheaper provider is cheaper in the numbers too — pricing the
model would only ever price the average of its providers.

A model‑level block is the shorthand for "all of my providers cost the same" and
is inherited by the providers that do not price themselves
(:meth:`ProviderPricing.inherit_into_model` performs that merge once, when the
configuration is loaded); it never overrides a provider that does.

Three states matter and ``0.0`` is deliberately *not* one of them:

* **absent** — no ``pricing`` anywhere: tokens are counted, money is not
  estimated (no cost metric, no cost in the ledger);
* **present** — the price is known, even when it is ``0.0`` (vLLM/Ollama on
  hardware you already pay for): a ``0.0`` cost is an answer, not a gap;
* **half present** — only one direction priced: the other contributes
  nothing and the estimate is simply low.

A block may carry a third price, ``cache``: what an input token served from
the provider's prefix cache costs per 1M.  Vendors that cache a repeated
prompt price the cached part lower — Anthropic at a tenth of the input
price, the OpenAI‑shaped APIs at half or less — and the tap reports how
much of a prompt was cached, so the two parts can be priced at their own
rates.  A block without ``cache`` prices cached tokens at the input price:
the key only ever lowers an estimate, never raises it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

#: Key that holds the pricing block, on a model or on a provider.
PRICING_KEY = "pricing"

#: Field names inside the pricing block.
INPUT_KEY = "input"
OUTPUT_KEY = "output"
#: Price of an input token served from the provider's prefix cache.  Optional:
#: without it the cached tokens are priced at :data:`INPUT_KEY`.
CACHE_KEY = "cache"
CURRENCY_KEY = "currency"

#: Currency assumed when the block does not name one.  Cost is accumulated in
#: this unit; the ledger and the ``llm_router_cost_usd_total`` counter both
#: speak it.
DEFAULT_CURRENCY = "USD"

#: Tokens the prices are quoted per.
TOKENS_PER_UNIT = 1_000_000


def _coerce_price(value: Any, field: str, provider_id: str) -> Optional[float]:
    """
    Coerce one price entry to a non‑negative float.

    Numeric strings are accepted (the same tolerance
    :meth:`~llm_router_api.core.model_handler.ApiModel.from_config` gives
    ``input_size``); anything else warns once and degrades to ``None``, so a
    typo in the config lowers the estimate instead of killing the request.

    Parameters
    ----------
    value : Any
        Raw value from the configuration.
    field : str
        Field name, used in the warning (``"input"`` / ``"output"`` /
        ``"cache"``).
    provider_id : str
        Provider identifier, used in the warning.

    Returns
    -------
    Optional[float]
        The price per 1M tokens, or ``None`` when it is not a usable number.
    """
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        logger.warning(
            "[pricing] Invalid %s price %r for provider %r: expected a number",
            field,
            value,
            provider_id,
        )
        return None
    try:
        price = float(value)
    except (TypeError, ValueError):
        logger.warning(
            "[pricing] Invalid %s price %r for provider %r: expected a number",
            field,
            value,
            provider_id,
        )
        return None
    if price < 0:
        logger.warning(
            "[pricing] Negative %s price %r for provider %r",
            field,
            price,
            provider_id,
        )
        return None
    return price


@dataclass(frozen=True)
class ProviderPricing:
    """
    Immutable price list of one provider (or one model, as the fallback).

    Attributes
    ----------
    input_per_mtok : Optional[float]
        USD per 1M prompt tokens; ``None`` when input is not priced.
    output_per_mtok : Optional[float]
        USD per 1M completion tokens; ``None`` when output is not priced.
    cache_per_mtok : Optional[float]
        USD per 1M prompt tokens served from the provider's prefix cache;
        ``None`` when the block does not price them, and they are then
        priced at :attr:`input_per_mtok`.
    currency : str
        Currency of the prices (``"USD"`` unless the block says otherwise).
    """

    input_per_mtok: Optional[float] = None
    output_per_mtok: Optional[float] = None
    cache_per_mtok: Optional[float] = None
    currency: str = DEFAULT_CURRENCY

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    @staticmethod
    def from_config(cfg: Dict[str, Any]) -> Optional["ProviderPricing"]:
        """
        Build a pricing from one configuration dictionary.

        The dictionary is normally a provider entry, but a model entry works
        too (that is how :meth:`inherit_into_model` reads the fallback).

        Parameters
        ----------
        cfg : Dict[str, Any]
            Configuration dictionary that may carry a ``pricing`` block.

        Returns
        -------
        Optional[ProviderPricing]
            ``None`` when the block is missing or is not an object — i.e.
            "this provider's price is unknown".
        """
        block = cfg.get(PRICING_KEY) if isinstance(cfg, dict) else None
        if block is None:
            return None
        if not isinstance(block, dict):
            logger.warning(
                "[pricing] %r must be an object, got %s — cost will not be "
                "estimated for %r",
                PRICING_KEY,
                type(block).__name__,
                cfg.get("id", "?"),
            )
            return None

        provider_id = str(cfg.get("id", "?"))
        currency = str(block.get(CURRENCY_KEY) or DEFAULT_CURRENCY).strip().upper()
        return ProviderPricing(
            input_per_mtok=_coerce_price(
                block.get(INPUT_KEY), INPUT_KEY, provider_id
            ),
            output_per_mtok=_coerce_price(
                block.get(OUTPUT_KEY), OUTPUT_KEY, provider_id
            ),
            cache_per_mtok=_coerce_price(
                block.get(CACHE_KEY), CACHE_KEY, provider_id
            ),
            currency=currency or DEFAULT_CURRENCY,
        )

    @staticmethod
    def inherit_into_model(model_cfg: Dict[str, Any]) -> None:
        """
        Copy a model‑level ``pricing`` down to the providers that lack one.

        The price is a provider property — that is where it is written in the
        example configs — and this merge is only the shorthand for a model whose
        providers all cost the same.  It runs once per model when the
        configuration is loaded, so the rest of the code only ever looks at a
        provider dictionary, which is also the dictionary the load‑balancing
        strategy hands back and therefore the only place the price can be read
        from at request time.

        Parameters
        ----------
        model_cfg : Dict[str, Any]
            Model configuration (the value under a model name), mutated in
            place: every provider of ``providers`` and ``providers_sleep``
            without its own ``pricing`` receives the model's block.
        """
        if not isinstance(model_cfg, dict):
            return
        block = model_cfg.get(PRICING_KEY)
        if not block:
            return
        for list_key in ("providers", "providers_sleep"):
            providers = model_cfg.get(list_key)
            if not isinstance(providers, list):
                continue
            for provider in providers:
                if isinstance(provider, dict) and provider.get(PRICING_KEY) is None:
                    provider[PRICING_KEY] = dict(block)

    # ------------------------------------------------------------------ #
    # Use
    # ------------------------------------------------------------------ #
    def is_known(self) -> bool:
        """
        Return ``True`` when at least one direction has a price.

        ``0.0`` counts as known: a self‑hosted provider is priced, it is
        simply free.
        """
        return self.input_per_mtok is not None or self.output_per_mtok is not None

    def cost_usd(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> float:
        """
        Estimate the cost of one response.

        Parameters
        ----------
        prompt_tokens : int
            Prompt (input) tokens reported by the provider.
        completion_tokens : int
            Completion (output) tokens reported by the provider.
        cached_tokens : int
            The part of the prompt served from the provider's prefix cache —
            a subset of *prompt_tokens*, clamped to it.  Priced at
            :attr:`cache_per_mtok` when the block carries one, at
            :attr:`input_per_mtok` when it does not.

        Returns
        -------
        float
            Estimated cost in :attr:`DEFAULT_CURRENCY`.  ``0.0`` when no
            direction is priced, or when the provider reported nothing.
        """
        if not self.is_known():
            return 0.0
        total = 0.0
        if self.input_per_mtok is not None and prompt_tokens:
            cached = max(0, min(int(cached_tokens or 0), prompt_tokens))
            if cached and self.cache_per_mtok is not None:
                total += (
                    (prompt_tokens - cached) * self.input_per_mtok / TOKENS_PER_UNIT
                )
                total += cached * self.cache_per_mtok / TOKENS_PER_UNIT
            else:
                total += prompt_tokens * self.input_per_mtok / TOKENS_PER_UNIT
        if self.output_per_mtok is not None and completion_tokens:
            total += completion_tokens * self.output_per_mtok / TOKENS_PER_UNIT
        return total

    def cached_cost_usd(self, cached_tokens: int) -> float:
        """
        Estimate what the cached part of a prompt costs, on its own.

        The money half of the split: :meth:`cost_usd` prices the prompt as
        one number, this prices the part the cache served, at the same rate
        ``cost_usd`` would charge it — the ``cache`` price when the block
        carries one, the input price when it does not.  It is a **subset**
        of the input cost, the same way *cached_tokens* is a subset of the
        prompt: ``(prompt - cached)`` at the input price plus this is what
        ``cost_usd`` charges for the prompt, to the cent.

        Parameters
        ----------
        cached_tokens : int
            The part of the prompt served from the provider's prefix cache,
            already clamped to the prompt — a negative or empty count is
            ignored here as well.

        Returns
        -------
        float
            Estimated cost in :attr:`DEFAULT_CURRENCY`.  ``0.0`` when the
            block carries no input price — then ``cost_usd`` charges nothing
            for the prompt either — or when nothing was cached.
        """
        if self.input_per_mtok is None:
            return 0.0
        price = (
            self.cache_per_mtok
            if self.cache_per_mtok is not None
            else self.input_per_mtok
        )
        return max(0, int(cached_tokens or 0)) * price / TOKENS_PER_UNIT

    def as_dict(self) -> Dict[str, Any]:
        """
        Return the pricing as a plain, JSON‑serialisable dictionary.

        Only the fields that are actually set are included, so a provider
        without prices stays out of the ``/models`` output entirely.
        """
        data: Dict[str, Any] = {}
        if self.input_per_mtok is not None:
            data[INPUT_KEY] = self.input_per_mtok
        if self.output_per_mtok is not None:
            data[OUTPUT_KEY] = self.output_per_mtok
        if self.cache_per_mtok is not None:
            data[CACHE_KEY] = self.cache_per_mtok
        if self.currency != DEFAULT_CURRENCY:
            data[CURRENCY_KEY] = self.currency
        return data

    def __str__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"{self.input_per_mtok}/{self.output_per_mtok} {self.currency}"
            f" per {TOKENS_PER_UNIT // 1000}k tokens"
        )
