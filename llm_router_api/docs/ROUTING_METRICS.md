# Router Prometheus Metrics

Additional Prometheus metrics for the LLM router core (routing, provider lifecycle, pipeline funnel).

Enabling these metrics requires `LLM_ROUTER_USE_PROMETHEUS=true` and the `metrics` extra (`pip install .[metrics]`).

## Overview

The router tracks **11 metrics** across four categories:

| Category           | Metrics | Purpose                                                               |
|--------------------|---------|-----------------------------------------------------------------------|
| Routing & Provider | 4       | Visibility into provider selection, latency, errors, and LB strategy  |
| Pipeline Funnel    | 3       | Track how many requests pass through each pipeline stage              |
| Token Usage        | 2       | Track input/output token consumption and its cost per model           |
| Streaming & Format | 2       | Track streaming vs non-streaming distribution and payload conversions |

---

## A. Routing & Provider Metrics

### `llm_router_provider_calls_total` *(Counter)*

Total number of successful calls to each provider type, grouped by model name.

**Labels:** `provider_type`, `model_name`

**Example output:**

```
llm_router_provider_calls_total{provider_type="openai", model_name="google/gemma-3-12b-it"} 42
llm_router_provider_calls_total{provider_type="ollama", model_name="google/gemma-3-12b-it"} 18
```

**Use case:** Track provider utilization distribution across models.

### `llm_router_provider_latency_seconds` *(Histogram)*

Latency of outbound calls to specific providers, independent of end-to-end client latency.

**Labels:** `provider_type`, `model_name`

**Buckets:** 10ms → 30s (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)

**Example output:**

```
llm_router_provider_latency_seconds_count{provider_type="vllm", model_name="google/gemma-3-12b-it"} 100
llm_router_provider_latency_seconds_sum{provider_type="vllm", model_name="google/gemma-3-12b-it"} 45.2
```

**Use case:** Identify slow/degraded providers independently of client-side factors. Query example:

```promql
histogram_quantile(0.95, rate(llm_router_provider_latency_seconds_bucket[5m]))
```

### `llm_router_provider_error_total` *(Counter)*

Provider errors by type and HTTP error code (for retriable status codes) or classification (timeout, connection_error).

**Labels:** `provider_type`, `model_name`, `error_code`

**Example output:**

```
llm_router_provider_error_total{provider_type="ollama", model_name="gpt-oss:120b", error_code="429"} 5
llm_router_provider_error_total{provider_type="openai", model_name="google/gemma-3-12b-it", error_code="timeout"} 2
```

**Use case:** Alert on specific provider error spikes. Query example:

```promql
sum by (provider_type) (rate(llm_router_provider_error_total[5m]))
```

### `llm_router_lb_strategy_selected_total` *(Counter)*

Load balancing strategy selections per model, tracking which strategies are used for each model's providers.

**Labels:** `strategy`, `model_name`

**Example output:**

```
llm_router_lb_strategy_selected_total{strategy="balanced", model_name="google/gemma-3-12b-it"} 80
llm_router_lb_strategy_selected_total{strategy="weighted", model_name="openai/gpt-4"} 35
```

**Use case:** Verify load balancing strategy distribution. Useful when debugging or tuning LB strategies.

---

## B. Pipeline / Request Funnel Metrics

### `llm_router_pipeline_stage_total` *(Counter)*

Request counts at each pipeline stage with pass/fail result. Stages tracked:

| Stage               | Possible Results     |
|---------------------|----------------------|
| `provider_resolved` | `success`, `failure` |
| `request_received`  | `total` (always)     |
| `guardrail_request` | `pass`, `block`      |
| `masking`           | `applied`, `skipped` |

**Labels:** `stage`, `result`

**Example output:**

```
llm_router_pipeline_stage_total{stage="provider_resolved", result="success"} 1200
llm_router_pipeline_stage_total{stage="guardrail_request", result="block"} 45
```

**Use case:** Build a request funnel chart to see where requests drop off. Query example:

```promql
# Guardrail block rate
sum(rate(llm_router_pipeline_stage_total{stage="guardrail_request", result="block"}[5m])) / sum(rate(llm_router_pipeline_stage_total{stage="guardrail_request"}[5m]))
```

### `llm_router_retry_total` *(Counter)*

Retry attempts per model and HTTP error code that triggered the retry. **Every** 4xx/5xx answer moves the
request to another provider of the model (and, once all of them were tried, to its `fallback_model`), so any
error status can appear here.

**Labels:** `model_name`, `error_code`

**Example output:**

```
llm_router_retry_total{model_name="gpt-oss:120b", error_code="429"} 12
llm_router_retry_total{model_name="google/gemma-3-12b-it", error_code="503"} 3
```

**Use case:** Monitor provider reliability. High retry rates indicate infrastructure instability.

### `llm_router_retry_exhausted_total` *(Counter)*

Requests where all retry attempts were exhausted: no provider of the model - and of its `fallback_model`
chain - was left to try, so the last provider error was returned to the client.

**Labels:** `model_name`, `last_error_code`

**Example output:**

```
llm_router_retry_exhausted_total{model_name="gpt-oss:120b", last_error_code="503"} 8
```

**Use case:** Monitor unrecoverable provider failures for SLA tracking.

---

## C. Token Usage & Cost Metrics

### `llm_router_tokens_total` *(Counter)*

Input/output token usage per model and provider, parsed from the LLM provider's response `usage` field.

**Labels:** `model_name`, `direction` (`input` / `output` / `cached`), `provider_type`

`direction="cached"` is the part of the input the provider served from its
prefix cache — a **subset** of `direction="input"`, not a third share of it:
summing the directions counts the cached part twice by design, and the series
is only emitted when the provider reports a cache at all.

**Example output:**

```
llm_router_tokens_total{model_name="google/gemma-3-12b-it", direction="input", provider_type="vllm"} 150000
llm_router_tokens_total{model_name="google/gemma-3-12b-it", direction="output", provider_type="vllm"} 45000
llm_router_tokens_total{model_name="qwen/Qwen4-35B-A3B-Uncensored", direction="cached", provider_type="llama.cpp"} 92000
```

**Use case:** Throughput analysis — how many tokens the router moves, per model and
provider, and in which direction. Query example:

```promql
# Total input tokens per model in last hour
sum by (model_name) (rate(llm_router_tokens_total{direction="input"}[1h]))
```

### `llm_router_cost_usd_total` *(Counter)*

Cost of the tokens above, in **USD**, computed from the `pricing` block of the
**provider that answered** (USD per 1M tokens, falling back to that model's block —
see [MODELS_CONFIG.md](MODELS_CONFIG.md)). The router — not the dashboard — knows
the price, so a query no longer has to hard‑code it.

**Labels:** `model_name`, `direction` (`input` / `output` / `cached`), `provider_type`, `provider_id`

`provider_id` is the label that makes a failover leg billable to the provider that
actually answered.  `direction="cached"` is the money half of the token split: what
the part of the input the prefix cache served cost on its own — at the `cache` price
when the provider's `pricing` block carries one and at the `input` price when it does
not.  It is a **subset** of `direction="input"` cost, the same way the cached tokens
are a subset of the input tokens: summing the directions counts the cached part twice
by design, and the series is only emitted when the cached part costs something.

**Only priced providers are counted.** A provider without a `pricing` block (and
whose model has none to inherit) emits tokens but no cost — which is the correct
answer for a self‑hosted vLLM/Ollama provider on your own hardware
(`"input": 0, "output": 0` says exactly that: priced, at zero).

**Example output:**

```
llm_router_cost_usd_total{model_name="claude-sonnet-4", direction="input", provider_type="bedrock_converse", provider_id="bedrock-1"} 37.5
llm_router_cost_usd_total{model_name="claude-sonnet-4", direction="cached", provider_type="bedrock_converse", provider_id="bedrock-1"} 30.0
llm_router_cost_usd_total{model_name="claude-sonnet-4", direction="output", provider_type="bedrock_converse", provider_id="bedrock-1"} 150.0
llm_router_cost_usd_total{model_name="google/gemma-3-12b-it", direction="input", provider_type="vllm", provider_id="vllm-1"} 0
```

**Use case:** Spend tracking and per‑model unit economics. Query examples:

```promql
# USD spent per day, split by model
sum by (model_name) (increase(llm_router_cost_usd_total[1d]))

# USD per day, split by the provider that answered (failover legs bill separately)
sum by (model_name, provider_id) (increase(llm_router_cost_usd_total[1d]))

# Cost per 1k tokens of a model, to spot a provider that got more verbose
sum(rate(llm_router_cost_usd_total{model_name="claude-sonnet-4"}[1h]))
  / sum(rate(llm_router_tokens_total{model_name="claude-sonnet-4"}[1h])) * 1000

# Monthly run rate, forecast from the last 7 days
sum(increase(llm_router_cost_usd_total[7d])) / 7 * 30
```

> **Aggregates only.** `key_id` is deliberately not a label here: keys are created
> and rotated per tenant, so such a label would be unbounded cardinality. The
> per‑key view lives in the ledger in Redis and is served by `GET /api/usage`
> and `llm-router usage show` (see
> [AUTHENTICATION.md](AUTHENTICATION.md#token-budget) for the budget gate that
> reads the same numbers).

**Per‑key budgets are two gauges**, published by the auth layer for keys whose
policy declares a limit:

```promql
# How close a key is to its monthly token budget
key_budget_usage_tokens / key_budget_usage_tokens

# ... and to its monthly cost budget, in USD
key_budget_usage_cost_usd / on(key_id) key_budget_usage_cost_usd
```

The `budget_total` label carries the limit, so `used / on(...) budget_total` is
the fraction consumed; a key that declares only one of the two budgets emits
only that gauge.

---

## D. Streaming & Response Format Metrics

### `llm_router_response_format_total` *(Counter)*

Distribution of streamed vs non-streamed responses per model and provider.

**Labels:** `format` (`streamed` / `non_streamed`), `model_name`, `provider_type`

**Example output:**

```
llm_router_response_format_total{format="streamed", model_name="google/gemma-3-12b-it", provider_type="ollama"} 95
llm_router_response_format_total{format="non_streamed", model_name="google/gemma-3-12b-it", provider_type="vllm"} 180
```

**Use case:** Monitor client streaming preferences and capacity planning for long-polling connections.

### `llm_router_payload_conversion_total` *(Counter)*

Number of payload conversions between provider types (e.g., when the endpoint format differs from the provider format).
Conversion paths include: `openai->ollama`, `ollama->openai`, `openai->anthropic`, `anthropic->openai`,
`openai->lmstudio`, `ollama->lmstudio`.

**Labels:** `from_type`, `to_type`

**Example output:**

```
llm_router_payload_conversion_total{from_type="openai", to_type="ollama"} 250
llm_router_payload_conversion_total{from_type="anthropic", to_type="openai"} 180
```

**Use case:** Track conversion overhead. Each conversion adds serialization/deserialization cost and potential for bugs.

---

## Grafana Dashboard Snippet

The shipped dashboard is
[`resources/configs/prometheus/grafana-llm-router-dashboard-v1.json`](../../resources/configs/prometheus/grafana-llm-router-dashboard-v1.json)
(import it through *Dashboards → Import*, and pick the Prometheus data source it asks
for).  Its rows follow this document: *Podsumowanie*, *Czas odpowiedzi*, *Routing i
dostawcy*, *Retry i pipeline*, *Tokeny i format odpowiedzi*, **Koszty i budżet**,
*HTTP i bezpieczenstwo*.  The cost row is the one that reads
`llm_router_cost_usd_total`: spend in the selected window, the blended price per 1M
tokens, a monthly run rate, then the same money split by `model_name` and by
`provider_id` (a failover leg to a cheaper provider is visible there and only there),
the cost per 1k tokens as a verbosity check, and finally the two budget gauges per key.

Here's a sample JSON panel config for the most important metrics:

```json
{
  "title": "Provider Calls (last hour)",
  "type": "graph",
  "targets": [
    {
      "expr": "sum by (provider_type) (rate(llm_router_provider_calls_total[1h]))",
      "legendFormat": "{{provider_type}}"
    }
  ]
}
```

Key PromQL queries for monitoring:

| Alert / Dashboard            | PromQL Query                                                                                                        |
|------------------------------|---------------------------------------------------------------------------------------------------------------------|
| Provider error rate per type | `sum by (provider_type) (rate(llm_router_provider_error_total[5m]))`                                                |
| Retry rate                   | `sum(rate(llm_router_retry_total[5m])) / sum(rate(llm_router_pipeline_stage_total{stage="provider_resolved"}[5m]))` |
| Average provider latency     | `rate(llm_router_provider_latency_seconds_sum[5m]) / rate(llm_router_provider_latency_seconds_count[5m])`           |
| Token usage per model        | `sum by (model_name) (rate(llm_router_tokens_total[1h]))`                                                           |

---

## Implementation Notes

- All metrics are **no-op when Prometheus is disabled** (`USE_PROMETHEUS=false`) — they silently skip recording.
- Metric recording failures are **caught and logged as debug-level** — they never break the request path.
- Uses `multiprocess.MultiProcessCollector` for Gunicorn multi-worker support (same pattern as existing metrics).
- Registered in `engine.py::__register_router_metrics_if_needed()` and stored on
  `flask_app.extensions["router_metrics"]`.
