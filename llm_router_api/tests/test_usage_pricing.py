"""
Tests for :mod:`llm_router_api.core.pricing` — the price list behind
``llm_router_cost_usd_total``.

Covers parsing (including the ugly values a hand-edited config produces), the
model→provider inheritance performed at load time, the cost arithmetic — where
``0.0`` has to stay distinguishable from "not priced" — and the round trip
through :class:`ApiModel`.
"""

from __future__ import annotations

import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from typing import Any, Dict  # noqa: E402

from llm_router_api.core.model_config import ApiModelConfig  # noqa: E402
from llm_router_api.core.model_handler import ApiModel  # noqa: E402
from llm_router_api.core.pricing import (  # noqa: E402
    TOKENS_PER_UNIT,
    ProviderPricing,
)


def _provider(pricing: Any = "skip", provider_id: str = "p1") -> Dict[str, Any]:
    """Build a minimal provider dict, optionally with a pricing block."""
    cfg: Dict[str, Any] = {
        "id": provider_id,
        "api_type": "vllm",
        "api_host": "http://provider.local:7000",
    }
    if pricing != "skip":
        cfg["pricing"] = pricing
    return cfg


class TestFromConfig:
    """``ProviderPricing.from_config`` reads one config dictionary."""

    def test_absent_block_is_unknown(self):
        assert ProviderPricing.from_config(_provider()) is None

    def test_both_directions(self):
        pricing = ProviderPricing.from_config(
            _provider({"input": 2.5, "output": 10.0})
        )
        assert pricing is not None
        assert pricing.input_per_mtok == 2.5
        assert pricing.output_per_mtok == 10.0
        assert pricing.currency == "USD"
        assert pricing.is_known() is True

    def test_output_only(self):
        pricing = ProviderPricing.from_config(_provider({"output": 0.4}))
        assert pricing is not None
        assert pricing.input_per_mtok is None
        assert pricing.output_per_mtok == 0.4
        assert pricing.is_known() is True

    def test_zero_is_known(self):
        """Self-hosted vLLM is priced — it is simply free."""
        pricing = ProviderPricing.from_config(
            _provider({"input": 0.0, "output": 0.0})
        )
        assert pricing is not None
        assert pricing.is_known() is True
        assert pricing.cost_usd(1000, 1000) == 0.0

    def test_numeric_strings_are_accepted(self):
        pricing = ProviderPricing.from_config(
            _provider({"input": "0.9", "output": "3.5"})
        )
        assert pricing is not None
        assert pricing.input_per_mtok == 0.9
        assert pricing.output_per_mtok == 3.5

    def test_bad_values_degrade_to_none(self):
        pricing = ProviderPricing.from_config(
            _provider({"input": "cheap", "output": -1.0})
        )
        assert pricing is not None
        assert pricing.input_per_mtok is None
        assert pricing.output_per_mtok is None
        assert pricing.is_known() is False

    def test_bool_is_rejected(self):
        pricing = ProviderPricing.from_config(_provider({"input": True}))
        assert pricing is not None
        assert pricing.input_per_mtok is None

    def test_block_that_is_not_an_object(self):
        pricing = ProviderPricing.from_config(_provider({"input": 1.0}))
        assert pricing is not None
        assert ProviderPricing.from_config(_provider(1.0)) is None

    def test_currency_is_upper_cased(self):
        pricing = ProviderPricing.from_config(
            _provider({"input": 1.0, "currency": "eur"})
        )
        assert pricing is not None
        assert pricing.currency == "EUR"

    def test_non_dict_config(self):
        assert ProviderPricing.from_config(None) is None  # type: ignore[arg-type]

    def test_cache_price(self):
        pricing = ProviderPricing.from_config(
            _provider({"input": 3.0, "output": 15.0, "cache": 0.3})
        )
        assert pricing is not None
        assert pricing.cache_per_mtok == 0.3

    def test_cache_price_absent_reads_none(self):
        pricing = ProviderPricing.from_config(_provider({"input": 3.0}))
        assert pricing is not None
        assert pricing.cache_per_mtok is None

    def test_bad_cache_price_degrades_to_none(self):
        pricing = ProviderPricing.from_config(
            _provider({"input": 1.0, "cache": "cheap"})
        )
        assert pricing is not None
        assert pricing.cache_per_mtok is None


class TestInheritIntoModel:
    """The model-level block is the fallback for unpriced providers."""

    def test_provider_without_pricing_inherits(self):
        cfg = {
            "pricing": {"input": 3.0, "output": 15.0},
            "providers": [_provider(), _provider()],
        }
        ProviderPricing.inherit_into_model(cfg)
        for provider in cfg["providers"]:
            assert provider["pricing"] == {"input": 3.0, "output": 15.0}

    def test_provider_block_wins(self):
        cfg = {
            "pricing": {"input": 3.0, "output": 15.0},
            "providers": [_provider({"input": 0.0, "output": 0.0}, "local")],
        }
        ProviderPricing.inherit_into_model(cfg)
        assert cfg["providers"][0]["pricing"] == {"input": 0.0, "output": 0.0}

    def test_providers_sleep_is_covered(self):
        cfg = {
            "pricing": {"input": 1.0},
            "providers": [],
            "providers_sleep": [_provider(provider_id="sleepy")],
        }
        ProviderPricing.inherit_into_model(cfg)
        assert cfg["providers_sleep"][0]["pricing"] == {"input": 1.0}

    def test_model_without_pricing_is_untouched(self):
        cfg = {"providers": [_provider()]}
        ProviderPricing.inherit_into_model(cfg)
        assert "pricing" not in cfg["providers"][0]

    def test_inherited_block_is_a_copy(self):
        cfg = {"pricing": {"input": 1.0}, "providers": [_provider()]}
        ProviderPricing.inherit_into_model(cfg)
        cfg["providers"][0]["pricing"]["input"] = 99.0
        assert cfg["pricing"]["input"] == 1.0

    def test_the_cache_price_travels_with_the_block(self):
        cfg = {
            "pricing": {"input": 3.0, "output": 15.0, "cache": 0.3},
            "providers": [_provider()],
        }
        ProviderPricing.inherit_into_model(cfg)
        assert cfg["providers"][0]["pricing"] == {
            "input": 3.0,
            "output": 15.0,
            "cache": 0.3,
        }

    def test_non_dict_model_cfg(self):
        ProviderPricing.inherit_into_model(None)  # type: ignore[arg-type]


class TestCostUsd:
    """The arithmetic, at the 1M-tokens scale the prices are quoted in."""

    def test_both_directions(self):
        pricing = ProviderPricing(input_per_mtok=2.0, output_per_mtok=8.0)
        # 1M in + 1M out == 2 + 8
        assert pricing.cost_usd(TOKENS_PER_UNIT, TOKENS_PER_UNIT) == 10.0

    def test_single_direction(self):
        pricing = ProviderPricing(input_per_mtok=0.1, output_per_mtok=0.4)
        assert round(pricing.cost_usd(1000, 0), 10) == 0.0001
        assert round(pricing.cost_usd(0, 500), 10) == 0.0002

    def test_unpriced_direction_contributes_nothing(self):
        pricing = ProviderPricing(input_per_mtok=0.02)
        assert round(pricing.cost_usd(1000, 5000), 10) == 0.00002

    def test_unknown_pricing_is_zero(self):
        assert ProviderPricing().cost_usd(1000, 1000) == 0.0

    def test_empty_response_is_zero(self):
        pricing = ProviderPricing(input_per_mtok=2.0, output_per_mtok=8.0)
        assert pricing.cost_usd(0, 0) == 0.0


class TestCachePricing:
    """The ``cache`` price — what a prefix‑cache hit costs, per 1M."""

    def test_the_cached_part_is_priced_at_the_cache_price(self):
        pricing = ProviderPricing(
            input_per_mtok=2.0, output_per_mtok=8.0, cache_per_mtok=0.5
        )
        # 700k uncached @2/M + 300k cached @0.5/M == 1.4 + 0.15
        assert round(pricing.cost_usd(TOKENS_PER_UNIT, 0, 300_000), 10) == 1.55

    def test_the_output_stays_beside_the_cache_split(self):
        pricing = ProviderPricing(
            input_per_mtok=2.0, output_per_mtok=8.0, cache_per_mtok=0.5
        )
        # 1M in (300k of it cached) + 1M out == 1.55 + 8
        assert (
            round(pricing.cost_usd(TOKENS_PER_UNIT, TOKENS_PER_UNIT, 300_000), 6)
            == 9.55
        )

    def test_without_a_cache_price_the_input_price_is_used(self):
        pricing = ProviderPricing(input_per_mtok=2.0)
        # No ``cache`` in the block: the count only ever splits the input
        # cost, it does not raise it — the fallback is the input price.
        assert round(pricing.cost_usd(TOKENS_PER_UNIT, 0, 300_000), 10) == 2.0

    def test_no_cached_tokens_is_the_plain_input_cost(self):
        pricing = ProviderPricing(
            input_per_mtok=2.0, output_per_mtok=8.0, cache_per_mtok=0.5
        )
        assert round(pricing.cost_usd(TOKENS_PER_UNIT, 0), 10) == 2.0

    def test_cached_is_clamped_to_the_prompt(self):
        pricing = ProviderPricing(input_per_mtok=2.0, cache_per_mtok=0.5)
        # More cached than the prompt: the cache cannot cover more than the
        # prompt, and the excess drops instead of going negative.
        assert round(pricing.cost_usd(100, 0, 500), 10) == round(
            100 * 0.5 / TOKENS_PER_UNIT, 10
        )

    def test_a_negative_cached_count_is_ignored(self):
        pricing = ProviderPricing(input_per_mtok=2.0, cache_per_mtok=0.5)
        assert round(pricing.cost_usd(100, 0, -5), 10) == round(
            100 * 2.0 / TOKENS_PER_UNIT, 10
        )

    def test_a_cache_price_without_an_input_price_prices_nothing(self):
        pricing = ProviderPricing(cache_per_mtok=0.5)
        assert pricing.cost_usd(TOKENS_PER_UNIT, 0, 100) == 0.0

    def test_the_cached_part_costs_its_own_amount(self):
        pricing = ProviderPricing(
            input_per_mtok=2.0, output_per_mtok=8.0, cache_per_mtok=0.5
        )
        # 300k cached @0.5/M, priced on its own: 0.15
        assert round(pricing.cached_cost_usd(300_000), 10) == 0.15

    def test_without_a_cache_price_the_input_price_is_the_fallback(self):
        pricing = ProviderPricing(input_per_mtok=2.0)
        # No ``cache`` in the block: the cost only ever splits the input
        # cost, it does not raise it — the fallback is the input price.
        assert round(pricing.cached_cost_usd(300_000), 10) == 0.6

    def test_the_two_parts_add_up_to_the_whole_prompt(self):
        pricing = ProviderPricing(
            input_per_mtok=2.0, output_per_mtok=8.0, cache_per_mtok=0.5
        )
        # The split decomposes cost_usd to the cent: the uncached part at
        # the input price plus the cached part is what it charges.
        whole = pricing.cost_usd(TOKENS_PER_UNIT, 0, 300_000)
        uncached = (TOKENS_PER_UNIT - 300_000) * 2.0 / TOKENS_PER_UNIT
        assert round(whole, 10) == round(
            uncached + pricing.cached_cost_usd(300_000), 10
        )

    def test_no_input_price_means_no_cache_cost(self):
        assert ProviderPricing(cache_per_mtok=0.5).cached_cost_usd(100) == 0.0
        assert ProviderPricing().cached_cost_usd(100) == 0.0

    def test_a_negative_count_is_ignored(self):
        pricing = ProviderPricing(input_per_mtok=2.0, cache_per_mtok=0.5)
        assert pricing.cached_cost_usd(-5) == 0.0


class TestAsDict:
    """Only the fields that are set are serialised."""

    def test_both(self):
        assert ProviderPricing(1.0, 2.0).as_dict() == {"input": 1.0, "output": 2.0}

    def test_input_only(self):
        assert ProviderPricing(1.0, None).as_dict() == {"input": 1.0}

    def test_cache_when_set(self):
        assert ProviderPricing(1.0, 2.0, 0.5).as_dict() == {
            "input": 1.0,
            "output": 2.0,
            "cache": 0.5,
        }

    def test_currency_only_when_not_default(self):
        assert ProviderPricing(1.0, currency="PLN").as_dict() == {
            "input": 1.0,
            "currency": "PLN",
        }

    def test_empty(self):
        assert ProviderPricing().as_dict() == {}


class TestApiModelIntegration:
    """The price survives the trip through the model object."""

    def test_from_config_reads_pricing(self):
        model = ApiModel.from_config(
            "m", _provider({"input": 0.25, "output": 1.5}, "gemini")
        )
        assert model.pricing is not None
        assert model.pricing.input_per_mtok == 0.25
        assert model.pricing.cost_usd(TOKENS_PER_UNIT, 0) == 0.25

    def test_from_config_without_pricing(self):
        assert ApiModel.from_config("m", _provider()).pricing is None

    def test_as_dict_carries_pricing(self):
        model = ApiModel.from_config(
            "m", _provider({"input": 0.25, "output": 1.5}, "gemini")
        )
        assert model.as_dict()["pricing"] == {"input": 0.25, "output": 1.5}

    def test_as_dict_omits_unknown_pricing(self):
        """No price → no key, so the dictionary keeps its historical shape."""
        assert "pricing" not in ApiModel.from_config("m", _provider()).as_dict()

    def test_round_trip_through_as_dict(self):
        model = ApiModel.from_config(
            "m", _provider({"input": 3.0, "output": 15.0}, "bedrock")
        )
        again = ApiModel.from_config("m", model.as_dict())
        assert again.pricing is not None
        assert again.pricing.output_per_mtok == 15.0


class TestLoadedConfig:
    """The shipped example config loads with prices attached."""

    @staticmethod
    def _write(tmp_path, models):
        import json

        path = tmp_path / "models-config.json"
        path.write_text(json.dumps(models), encoding="utf-8")
        return str(path)

    def test_model_level_price_reaches_the_provider(self, tmp_path):
        path = self._write(
            tmp_path,
            {
                "m": {
                    "paid": {
                        "pricing": {"input": 0.1, "output": 0.4},
                        "providers": [_provider(provider_id="api")],
                    }
                },
                "active_models": {"m": ["paid"]},
            },
        )
        cfg = ApiModelConfig(path).models_configs["paid"]
        model = ApiModel.from_config("paid", cfg["providers"][0])
        assert model.pricing is not None
        assert model.pricing.input_per_mtok == 0.1

    def test_one_model_priced_per_provider(self, tmp_path):
        """
        The reason the price lives on the provider.

        A model behind three providers bills three ways — an API with a published
        price, an EU deployment at a premium, a self-hosted box at zero — and the
        router bills whichever one answered, so the counter has to carry three
        different prices for the same ``model_name``.
        """
        path = self._write(
            tmp_path,
            {
                "m": {
                    "paid": {
                        "providers": [
                            _provider({"input": 3.0, "output": 15.0}, "bedrock-us"),
                            _provider({"input": 3.3, "output": 16.5}, "bedrock-eu"),
                            _provider({"input": 0.0, "output": 0.0}, "vllm"),
                        ],
                        "providers_sleep": [
                            _provider({"input": 0.3, "output": 2.5}, "vertex")
                        ],
                    }
                },
                "active_models": {"m": ["paid"]},
            },
        )
        cfg = ApiModelConfig(path).models_configs["paid"]
        providers = cfg["providers"] + cfg["providers_sleep"]
        prices = [
            (provider["id"], ApiModel.from_config("paid", provider).pricing)
            for provider in providers
        ]
        assert [(pid, p.input_per_mtok, p.output_per_mtok) for pid, p in prices] == [
            ("bedrock-us", 3.0, 15.0),
            ("bedrock-eu", 3.3, 16.5),
            ("vllm", 0.0, 0.0),
            ("vertex", 0.3, 2.5),
        ]
        assert all(p.is_known() for _pid, p in prices)
        # Same model, same token count, four different invoices.
        assert [p.cost_usd(1_000_000, 0) for _pid, p in prices] == [
            3.0,
            3.3,
            0.0,
            0.3,
        ]

    def test_a_model_block_never_overwrites_a_provider(self, tmp_path):
        """The shorthand fills the gaps; it does not merge into a price."""
        path = self._write(
            tmp_path,
            {
                "m": {
                    "paid": {
                        "pricing": {"input": 3.0, "output": 15.0, "currency": "EUR"},
                        "providers": [
                            _provider(provider_id="cheap"),
                            _provider({"input": 0.3, "output": 2.5}, "vertex"),
                        ],
                        "providers_sleep": [_provider(provider_id="sleeping")],
                    }
                },
                "active_models": {"m": ["paid"]},
            },
        )
        cfg = ApiModelConfig(path).models_configs["paid"]
        providers = cfg["providers"] + cfg["providers_sleep"]
        prices = [
            ApiModel.from_config("paid", provider).pricing for provider in providers
        ]
        assert [p.input_per_mtok for p in prices] == [3.0, 0.3, 3.0]
        assert [p.currency for p in prices] == ["EUR", "USD", "EUR"]

    def test_provider_level_price_overrides_the_model(self, tmp_path):
        path = self._write(
            tmp_path,
            {
                "m": {
                    "paid": {
                        "pricing": {"input": 3.0, "output": 15.0},
                        "providers": [
                            _provider({"input": 0.3, "output": 2.5}, "vertex")
                        ],
                    }
                },
                "active_models": {"m": ["paid"]},
            },
        )
        cfg = ApiModelConfig(path).models_configs["paid"]
        model = ApiModel.from_config("paid", cfg["providers"][0])
        assert model.pricing is not None
        assert model.pricing.input_per_mtok == 0.3
        assert model.pricing.output_per_mtok == 2.5
