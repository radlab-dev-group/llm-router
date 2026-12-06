"""
Unit tests for ``llm_router_api.core.lb.strategies.cost_aware``.

Covers the request-cost estimate, the token shape read from *options*, the
:func:`CheapestStrategy` choice and the weight distribution of
:class:`CostWeightedStrategy`.  Config files are written to ``tmp_path``; no
external services are required (the counters stay in-process).
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")
os.environ.setdefault("LLM_ROUTER_REDIS_HOST", "")

import pytest  # noqa: E402

from llm_router_api.base.constants_base import (  # noqa: E402
    POSSIBLE_BALANCE_STRATEGIES,
)
from llm_router_api.core.lb.provider_strategy_facade import (  # noqa: E402
    ProviderStrategyFacade,
    STRATEGIES,
)
from llm_router_api.core.lb.strategies.cost_aware import (  # noqa: E402
    DEFAULT_INPUT_TOKENS,
    DEFAULT_OUTPUT_TOKENS,
    CheapestStrategy,
    CostWeightedStrategy,
    _options_tokens,
    estimated_request_cost,
)


def _write_config(tmp_path) -> str:
    path = tmp_path / "models-config.json"
    path.write_text(
        json.dumps({"active_models": {}, "openapi": {}}), encoding="utf-8"
    )
    return str(path)


def _provider(pid: str, pricing=None, **extra) -> dict:
    cfg = {"id": pid, "api_host": f"http://{pid}:8080"}
    if pricing is not None:
        cfg["pricing"] = pricing
    cfg.update(extra)
    return cfg


# 3 / 15 per 1M tokens — the shape of a hosted frontier model.
HOSTED = {"input": 3.0, "output": 15.0}
# A tenth of the hosted price in both directions.
MID = {"input": 0.3, "output": 1.5}
# Self-hosted: declared, and free.
LOCAL = {"input": 0.0, "output": 0.0}


def _cheapest(tmp_path, **kwargs) -> CheapestStrategy:
    return CheapestStrategy(_write_config(tmp_path), **kwargs)


def _cost_weighted(tmp_path, **kwargs) -> CostWeightedStrategy:
    return CostWeightedStrategy(_write_config(tmp_path), **kwargs)


class TestEstimatedRequestCost:
    def test_priced_provider(self):
        cost = estimated_request_cost(
            _provider("p", HOSTED), input_tokens=1_000_000, output_tokens=0
        )
        assert cost == pytest.approx(3.0)

    def test_both_directions(self):
        cost = estimated_request_cost(
            _provider("p", HOSTED), input_tokens=1_000_000, output_tokens=1_000_000
        )
        assert cost == pytest.approx(18.0)

    def test_uses_the_assumed_shape_by_default(self):
        cost = estimated_request_cost(_provider("p", HOSTED))
        expected = (DEFAULT_INPUT_TOKENS * 3.0 + DEFAULT_OUTPUT_TOKENS * 15.0) / 1e6
        assert cost == pytest.approx(expected)

    def test_unpriced_provider_is_unknown_not_free(self):
        assert estimated_request_cost(_provider("p")) is None

    def test_half_priced_provider(self):
        cost = estimated_request_cost(
            _provider("p", {"input": 2.0}), input_tokens=500_000, output_tokens=0
        )
        assert cost == pytest.approx(1.0)

    def test_declared_zero_is_a_price(self):
        """A self-hosted provider is free, which is not the same as unknown."""
        assert estimated_request_cost(_provider("p", LOCAL)) == 0.0

    def test_broken_price_degrades_to_unknown(self):
        assert estimated_request_cost(_provider("p", {"input": "abc"})) is None

    def test_broken_block_degrades_to_unknown(self):
        assert estimated_request_cost(_provider("p", [1, 2])) is None


class TestOptionsTokens:
    def test_none(self):
        assert _options_tokens(None) is None

    def test_empty(self):
        assert _options_tokens({}) is None

    def test_both_required(self):
        assert _options_tokens({"input_tokens": 100}) is None
        assert _options_tokens({"output_tokens": 100}) is None

    def test_pair(self):
        assert _options_tokens({"input_tokens": 120, "output_tokens": 30}) == (
            120,
            30,
        )

    def test_prompt_tokens_alias(self):
        assert _options_tokens({"prompt_tokens": 10, "output_tokens": 5}) == (10, 5)

    @pytest.mark.parametrize(
        "key",
        [
            "max_tokens",
            "max_completion_tokens",
            "max_new_tokens",
            "num_predict",
        ],
    )
    def test_completion_ceiling_keys(self, key):
        shape = _options_tokens({"input_tokens": 10, key: 64})
        assert shape == (10, 64)

    def test_first_match_wins(self):
        options = {"input_tokens": 10, "prompt_tokens": 20, "output_tokens": 5}
        assert _options_tokens(options) == (10, 5)

    def test_zero_is_not_a_shape(self):
        assert _options_tokens({"input_tokens": 0, "output_tokens": 5}) is None

    def test_garbage_is_skipped(self):
        options = {
            "input_tokens": "abc",
            "prompt_tokens": True,
            "output_tokens": 5,
        }
        assert _options_tokens(options) is None

    def test_numeric_strings(self):
        assert _options_tokens({"input_tokens": "10", "output_tokens": "5"}) == (
            10,
            5,
        )


class TestCheapestStrategy:
    def test_picks_the_cheapest(self, tmp_path):
        strategy = _cheapest(tmp_path)
        providers = [
            _provider("hosted", HOSTED),
            _provider("local", LOCAL),
            _provider("mid", MID),
        ]
        assert strategy.get_provider("m", providers)["id"] == "local"

    def test_empty_providers_raise(self, tmp_path):
        with pytest.raises(ValueError, match="No providers configured"):
            _cheapest(tmp_path).get_provider("m", [])

    def test_deterministic(self, tmp_path):
        strategy = _cheapest(tmp_path)
        providers = [_provider("b", MID), _provider("a", HOSTED)]
        first = strategy.get_provider("m", providers)
        for _ in range(5):
            assert strategy.get_provider("m", providers) is first

    def test_tie_goes_to_the_first_configured(self, tmp_path):
        strategy = _cheapest(tmp_path)
        providers = [_provider("one", LOCAL), _provider("two", LOCAL)]
        assert strategy.get_provider("m", providers)["id"] == "one"

    def test_unpriced_provider_is_not_preferred(self, tmp_path):
        """Unknown is not a discount."""
        strategy = _cheapest(tmp_path)
        providers = [_provider("mystery"), _provider("hosted", HOSTED)]
        assert strategy.get_provider("m", providers)["id"] == "hosted"

    def test_nobody_priced_falls_back_to_the_first(self, tmp_path):
        strategy = _cheapest(tmp_path)
        providers = [_provider("one"), _provider("two")]
        assert strategy.get_provider("m", providers)["id"] == "one"

    def test_options_change_the_winner(self, tmp_path):
        """
        The shape of the request decides which direction matters.

        ``cheap-input`` is dear on output and the reverse of ``cheap-output``;
        a long reply must flip the choice.
        """
        cheap_input = _provider("cheap-input", {"input": 1.0, "output": 20.0})
        cheap_output = _provider("cheap-output", {"input": 9.0, "output": 2.0})
        strategy = _cheapest(tmp_path)

        short_reply = strategy.get_provider(
            "m",
            [cheap_input, cheap_output],
            {"input_tokens": 1000, "output_tokens": 100},
        )
        long_reply = strategy.get_provider(
            "m",
            [cheap_input, cheap_output],
            {"input_tokens": 100, "output_tokens": 5000},
        )
        assert short_reply["id"] == "cheap-input"
        assert long_reply["id"] == "cheap-output"

    def test_constructor_shape_is_used_without_options(self, tmp_path):
        cheap_input = _provider("cheap-input", {"input": 1.0, "output": 20.0})
        cheap_output = _provider("cheap-output", {"input": 9.0, "output": 2.0})
        strategy = _cheapest(tmp_path, input_tokens=100, output_tokens=5000)
        assert strategy.get_provider("m", [cheap_input, cheap_output])["id"] == (
            "cheap-output"
        )

    def test_options_override_the_constructor(self, tmp_path):
        cheap_input = _provider("cheap-input", {"input": 1.0, "output": 20.0})
        cheap_output = _provider("cheap-output", {"input": 9.0, "output": 2.0})
        strategy = _cheapest(tmp_path, input_tokens=100, output_tokens=5000)
        chosen = strategy.get_provider(
            "m",
            [cheap_input, cheap_output],
            {"input_tokens": 1000, "output_tokens": 10},
        )
        assert chosen["id"] == "cheap-input"


class TestCostWeightedStrategy:
    def test_weights_sum_to_one(self, tmp_path):
        weights = _cost_weighted(tmp_path)._normalized_weights(
            [
                _provider("local", LOCAL),
                _provider("mid", MID),
                _provider("h", HOSTED),
            ]
        )
        assert sum(weights) == pytest.approx(1.0)

    def test_cheaper_gets_more(self, tmp_path):
        weights = _cost_weighted(tmp_path)._normalized_weights(
            [_provider("local", LOCAL), _provider("hosted", HOSTED)]
        )
        assert weights[0] > weights[1]

    def test_free_weights_twice_the_dearest(self, tmp_path):
        """``1 / (1 + cost/cost_max)``: 0 costs 1, the dearest costs 1/2."""
        weights = _cost_weighted(tmp_path)._normalized_weights(
            [_provider("local", LOCAL), _provider("hosted", HOSTED)]
        )
        assert weights[0] / weights[1] == pytest.approx(2.0)

    def test_cost_weighted_is_a_preference_not_a_monopoly(self, tmp_path):
        """Unlike ``cheapest``, the dear provider still serves traffic."""
        strategy = _cost_weighted(tmp_path)
        providers = [_provider("local", LOCAL), _provider("hosted", HOSTED)]
        seen = set()
        for _ in range(200):
            seen.add(strategy.get_provider("m", providers)["id"])
        assert seen == {"local", "hosted"}

    def test_configured_weight_multiplies(self, tmp_path):
        one = _cost_weighted(tmp_path)._normalized_weights(
            [_provider("a", LOCAL), _provider("b", LOCAL)]
        )
        doubled = _cost_weighted(tmp_path)._normalized_weights(
            [_provider("a", LOCAL, weight=0.5), _provider("b", LOCAL)]
        )
        assert one == pytest.approx([0.5, 0.5])
        assert doubled == pytest.approx([1 / 3, 2 / 3])

    def test_zero_weight_never_selected(self, tmp_path):
        strategy = _cost_weighted(tmp_path)
        providers = [
            _provider("off", LOCAL, weight=0.0),
            _provider("on", LOCAL),
        ]
        for _ in range(50):
            assert strategy.get_provider("m", providers)["id"] == "on"

    def test_unpriced_is_priced_as_the_dearest(self, tmp_path):
        weights = _cost_weighted(tmp_path)._normalized_weights(
            [_provider("local", LOCAL), _provider("mid", MID), _provider("mystery")]
        )
        # The unpriced one carries the dearest estimate of the model, so it
        # weighs exactly as much as that one — and never more.
        assert weights[2] == pytest.approx(weights[1])
        assert weights[2] < weights[0]

    def test_nobody_priced_is_uniform(self, tmp_path):
        weights = _cost_weighted(tmp_path)._normalized_weights(
            [_provider("a"), _provider("b"), _provider("c")]
        )
        assert weights == pytest.approx([1 / 3, 1 / 3, 1 / 3])

    def test_everyone_free_is_uniform(self, tmp_path):
        weights = _cost_weighted(tmp_path)._normalized_weights(
            [_provider("a", LOCAL), _provider("b", LOCAL)]
        )
        assert weights == pytest.approx([0.5, 0.5])

    def test_empty_providers_raise(self, tmp_path):
        with pytest.raises(ValueError, match="No providers configured"):
            _cost_weighted(tmp_path).get_provider("m", [])

    def test_options_reach_the_weighting(self, tmp_path, monkeypatch):
        """The request's shape changes the weights, not just ``cheapest``."""
        strategy = _cost_weighted(tmp_path)
        providers = [
            _provider("cheap-input", {"input": 1.0, "output": 20.0}),
            _provider("cheap-output", {"input": 9.0, "output": 2.0}),
        ]
        short = strategy._normalized_weights(
            providers, {"input_tokens": 1000, "output_tokens": 10}
        )
        long = strategy._normalized_weights(
            providers, {"input_tokens": 100, "output_tokens": 5000}
        )
        assert short[0] > short[1]
        assert long[0] < long[1]

    def test_constructor_shape_is_used_without_options(self, tmp_path):
        strategy = _cost_weighted(tmp_path, input_tokens=100, output_tokens=5000)
        weights = strategy._normalized_weights(
            [
                _provider("cheap-input", {"input": 1.0, "output": 20.0}),
                _provider("cheap-output", {"input": 9.0, "output": 2.0}),
            ]
        )
        assert weights[1] > weights[0]

    def test_distribution_follows_the_weights(self, tmp_path):
        """A long run lands close to the weights the strategy computed."""
        strategy = _cost_weighted(tmp_path)
        providers = [_provider("local", LOCAL), _provider("hosted", HOSTED)]
        expected = strategy._normalized_weights(providers)
        counts = {"local": 0, "hosted": 0}
        for _ in range(2000):
            counts[strategy.get_provider("m", providers)["id"]] += 1
        total = sum(counts.values())
        for pid, weight in zip(("local", "hosted"), expected):
            assert counts[pid] / total == pytest.approx(weight, abs=0.03)


class TestRegistration:
    def test_registered_by_name(self):
        assert STRATEGIES["cheapest"] is CheapestStrategy
        assert STRATEGIES["cost_weighted"] is CostWeightedStrategy

    def test_accepted_as_a_balance_strategy(self):
        assert "cheapest" in POSSIBLE_BALANCE_STRATEGIES
        assert "cost_weighted" in POSSIBLE_BALANCE_STRATEGIES

    @pytest.mark.parametrize(
        "name, expected",
        [("cheapest", CheapestStrategy), ("cost_weighted", CostWeightedStrategy)],
    )
    def test_facade_builds_it(self, tmp_path, name, expected):
        facade = ProviderStrategyFacade(_write_config(tmp_path), strategy_name=name)
        assert isinstance(facade.strategy, expected)

    def test_facade_selection(self, tmp_path):
        facade = ProviderStrategyFacade(
            _write_config(tmp_path), strategy_name="cheapest"
        )
        providers = [_provider("hosted", HOSTED), _provider("local", LOCAL)]
        assert facade.get_provider("m", providers)["id"] == "local"

    def test_cost_weighted_shares_the_counter_signature(self):
        """The facade passes ``redis_client`` only to counter-based strategies."""
        import inspect

        params = inspect.signature(CostWeightedStrategy).parameters
        assert "redis_client" in params
        assert "key_prefix" in params
