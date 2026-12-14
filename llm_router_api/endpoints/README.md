## Endpoints Overview

> **Creating new endpoints?** See the [Endpoint Development Guide](../docs/ENDPOINT_DEV.md)
> (`llm_router_api/docs/ENDPOINT_DEV.md`).

All endpoints are exposed under the REST API service. Unless stated otherwise, methods are POST and consume/produce
JSON.

The default API prefix is `/api` (configurable via `LLM_ROUTER_EP_PREFIX`). Endpoints registered with
`dont_add_api_prefix=True` appear without this prefix (e.g. `/models` instead of `/api/models`).

### Authentication

When `LLM_ROUTER_AUTH_ENABLED=true`, endpoints are divided into **public** and **auth‑required**:

| Scope         | Description                                                 | Env var                            |
|---------------|-------------------------------------------------------------|------------------------------------|
| Public        | Bypass all auth checks — always accessible                  | `LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS` |
| Auth‑required | Return **401 Unauthorized** if no valid API key is provided | `LLM_ROUTER_AUTH_ENABLED=true`     |

Public endpoints: `LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS`, **default `/metrics,/health`** — and for every entry, `/v1{entry}`
as well. The list is compared against the full request path, so a bare entry never matches a prefixed route: endpoints
built with `dont_add_api_prefix=False` live under `LLM_ROUTER_EP_PREFIX` (`/api` by default) and need the prefixed entry
(`LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS="/metrics,/health,/api/ping"`). Everything else requires a valid API key with the
appropriate policy permission:

| Permission type | What it grants access to                               |
|-----------------|--------------------------------------------------------|
| `chat`          | Chat completions, model listing, responses             |
| `embedding`     | Embeddings endpoints                                   |
| `anthropic`     | Anthropic Messages API (`/v1/messages`)                |
| `ollama`        | Ollama‑style chat completion                           |
| `builtin`       | Built‑in utility endpoints (translate, generate, etc.) |

API keys are checked in order of priority:

1. `Authorization: Bearer <key>` header
2. `x-api-key` header
3. Query parameters `api_key` / `api-key` are **rejected** (logged as a warning) — use one of the headers

---

### Health & Info

Public by default (`LLM_ROUTER_AUTH_PUBLIC_ENDPOINTS="/metrics,/health"`), reachable without a key whatever
`LLM_ROUTER_AUTH_ENABLED` says:

- **GET** `/health` – Router health check → `{"status": true, "body": "healthy", "stream": false}`.
- **GET** `/metrics` – Prometheus metrics (requires `LLM_ROUTER_USE_PROMETHEUS=1`). Registered straight on the app, so the
  path is literal `/metrics` — `LLM_ROUTER_EP_PREFIX` does not apply.

Everything else below needs a key once auth is on; the permission in brackets comes from
`_ENDPOINT_PERMISSION_MAP`:

- **GET** `/models` – List OpenAI‑compatible models (`chat`).
- **GET** `/v1/models` – List OpenAI‑compatible models, v1 (`chat`).
- **GET** `/` – Ollama health endpoint → `Ollama is running` (`chat`).
- **GET** `/api/ping` – Simple health‑check → `{"status": true, "body": "pong", "stream": false}` (`builtin`).
- **GET** `/api/version` – Return the router version → `{"version": "<semver>", "stream": false}` (`builtin`); this is the
  path `llm_router_lib` clients call.
- **GET** `/api/usage` – Token usage and cost of the calling key for the current month →
  `{"status": true, "body": {"requests": …, "input_tokens": …, "cached_tokens": …,
  "output_tokens": …, "input_cost_usd": …, "cached_cost_usd": …, "output_cost_usd": …,
  "cost_usd": …, "by_model": […]}}` (`builtin`);
  `?key_id=`, `?period=YYYY-MM` and `?by_model=false` narrow it.  The cost fields carry the
  per-direction split the provider's `pricing` block is set in, `cached_tokens` is the
  part of the input the provider's prefix cache served — a subset of `input_tokens`, not
  an addition to it — and `cached_cost_usd` is what that part cost on its own, a subset
  of `input_cost_usd` the same way.
  `?by_key=true` adds a `keys` array: every key with its totals and its own per‑model rows.
  `?by_provider=true` attaches the providers' rows to every `by_model` row: what each of the
  model's providers served.
  The same ledger is what `llm-router usage show` reads and `budget_monthly_tokens` is enforced
  against (see [AUTHENTICATION.md](../docs/AUTHENTICATION.md)).
- **DELETE** `/api/usage` – Deletes the ledger buckets of one period (`?period=YYYY-MM`, the current
  month by default) or of every period (`?all_periods=true`), and answers with what went →
  `{"status": true, "body": {"buckets": …, "keys": …, "tokens": …, "cost_usd": …}}` (`builtin`).
  Prometheus counters are monotonic and are not reset. This is the server‑side half of
  `llm-router usage clear` and the only way into a ledger that lives in the memory of the workers.
- **GET** `/api/tags` – List available Ollama model tags (`chat`).
- **GET** `/api/v0/models` – List LM Studio models (`chat`).

### Auth‑required Endpoints

#### Chat completions

- **POST** `/chat/completions` — OpenAI‑style chat completion (requires `chat` permission).
- **POST** `/api/chat/completions` — OpenAI‑style chat completion with prefix (requires `chat` permission).
- **POST** `/v1/chat/completions` — vLLM‑like chat completion (requires `chat` permission).
- **POST** `/api/chat` — Ollama‑style chat completion (requires `ollama` permission).

#### Responses

This is the endpoint the **Codex CLI** coding agent talks to (`wire_api = "responses"`) when the
`agentic_routing_codex` utils plugin is enabled: the request arrives with the trigger model `auto_codex`
and the plugin rewrites `payload["model"]` to the resolved work-mode model before provider dispatch
(see [Codex Agentic Routing](../../README.md#codex-agentic-routing) and
[ENV_DEFINITIONS.md](../docs/ENV_DEFINITIONS.md#codex-agentic-routing-variables)).

For routing calibration and offline evaluation, see the guides in the `llm-router-plugins` Codex directory:
[CODEX_EVAL_HOWTO_PL.md (Polski)](https://github.com/radlab-dev-group/llm-router-plugins/blob/main/llm_router_plugins/utils/routing/agentic_routing/codex/CODEX_EVAL_HOWTO_PL.md)
and [CODEX_EVAL_HOWTO_EN.md (English)](https://github.com/radlab-dev-group/llm-router-plugins/blob/main/llm_router_plugins/utils/routing/agentic_routing/codex/CODEX_EVAL_HOWTO_EN.md).
They cover configuration, scores and thresholds, calibration/holdout replay, evaluation metrics and the
`scripts/codex-tune-eval.sh` automation; these measurements do not call response-generating models or use production Redis.

- **POST** `/responses` — OpenAI‑like responses endpoint (requires `chat` permission).
- **POST** `/v1/responses` — OpenAI‑like responses endpoint v1 (requires `chat` permission).

A Codex session with MCP servers arrives here carrying its MCP tools as `type: "namespace"` groups —
a shape a local backend does not understand. The `codex_mcp_compat` utils plugin flattens them into
flat `function` tools on the way out and stashes the flat → `(namespace, name)` mapping; the
responses endpoint restores the `function_call` identities on the way back — a non-streaming body
after its response conversion, and a stream (the CLI's default) through the SSE rewriter in
`core/sse_rewriter.py`, which the stream handler arms only when the request carried namespace tools.
Both hooks fail open, and the layer has no endpoint flag of its own: listing the plugin turns it on
(`LLM_ROUTER_CODEX_MCP_ENABLED=false`, the off switch, is the only thing that turns it back off),
and a request without namespace tools passes through untouched. See the
[Codex MCP compatibility README](https://github.com/radlab-dev-group/llm-router-plugins/blob/main/llm_router_plugins/utils/codex_mcp/README.md).

#### Embeddings

- **POST** `/embeddings` — Standard embeddings (requires `embedding` permission).
- **POST** `/api/embeddings` — Standard embeddings with prefix (requires `embedding` permission).
- **POST** `/v1/embeddings` — OpenAI‑compatible embeddings endpoint (requires `embedding` permission).
- **POST** `/api/embed` — Ollama‑native embeddings endpoint (requires `embedding` permission).

#### Anthropic

- **POST** `/v1/messages` — Anthropic Messages API compatible endpoint (requires `anthropic` permission).

#### Chat & Completions (Built‑in, requires `builtin` permission)

- **POST** `/api/conversation_with_model` — Standard chat endpoint (OpenAI‑compatible payload).
- **POST** `/api/extended_conversation_with_model` — Chat with extended fields support.
- **POST** `/api/generative_answer` — Answer a question using provided context.
- **POST** `/api/generative_answer_with_citations` — Generate a RAG answer with citations. Requires
  `model_name`, `question_str`, and nonempty `enumerated_documents`; always enables
  `system_prompt_with_enumerated_documents`, even when omitted or false. Preserves custom `system_prompt`,
  document order and supplied `n` values. Returns `response`, `citations` (all context fragments with metadata),
  and `generation_time`. Unknown numeric `[n]` references fail response validation instead of returning an
  unsupported citation. See [request and client examples](../../llm_router_lib/README.md#query-rewriting-and-cited-rag-answers).

#### Utility Endpoints (Built‑in, requires `builtin` permission)

- **POST** `/api/rewrite_query` — Rewrite `user_last_statement` using optional `historical_messages`
  (chronological `{user, assistant}` turns). Requires `model_name`; accepts `language` and generation
  options. Returns `rewritten_query` and `generation_time`, without answering the question.
- **POST** `/api/generate_questions` — Generate questions from input texts.
- **POST** `/api/polarity_3c` — Detect 3-class polarity (`ambivalent`, `positive`, `negative`) for input texts.
- **POST** `/api/translate` — Translate a list of texts.
- **POST** `/api/simplify_text` — Simplify input texts.
- **POST** `/api/generate_label` — Generate a category name (label) from input texts. Returns a single, concise name
  capturing the common essence of the texts.
- **POST** `/api/generate_article_from_text` — Generate a short article from a single text.
- **POST** `/api/create_full_article_from_texts` — Generate a full article from multiple texts.

#### Masking Endpoint (Built‑in, requires `builtin` permission when auth enabled)

- **POST** `/api/fast_text_mask` — Mask PII in plain text using the built‑in FastText masking ruleset. Accepts a `text`
  field in the JSON body and returns masked content. Does not use guardrails or provider routing
  (`EP_DONT_NEED_GUARDRAIL_AND_MASKING = True`).

### Streaming vs. Non‑Streaming Responses

- **Streaming (`stream: true` – default)**
  The proxy opens an HTTP **chunked** connection and forwards each token/segment from the upstream LLM as soon as it
  arrives. Clients can process partial output in real time (e.g., live UI updates).

- **Non‑Streaming (`stream: false`)**
  The proxy collects the full response from the provider, then returns a single JSON object containing the complete
  text. Use this mode when you need the whole answer before proceeding.

Both modes are supported for every provider that implements the streaming interface (OpenAI, Ollama, vLLM, Anthropic, Vertex AI). The `stream`
flag lives in the request schema (`OpenAIChatModel` and analogous models) and is honoured automatically by the proxy.

### Payload format

**Payload format** follows the OpenAI schema (`model`, `messages`, optional `stream`, etc.) unless a custom endpoint
overrides it.

All endpoints automatically:

- Validate required arguments (via `REQUIRED_ARGS`).
- Resolve the appropriate provider using the configured **load‑balancing strategy**.
- Inject system prompts when `SYSTEM_PROMPT_NAME` is defined.
- Return a JSON response with `{ "status": true, "body": … }` or an error payload.
