# llm_router_lib

## Overview

`llm_router_lib` bundles **Pydantic data‑model definitions** **and** a **thin, opinionated client wrapper** for the
LLM‑Router service.

- The **data models** live in `llm_router_lib/data_models` and describe every request payload the router accepts.
- The **client** (`LLMRouterClient`) offers a high‑level, Pythonic API that hides HTTP details, retries, and error
  handling.
- The **async client** (`AsyncLLMRouterClient`, `httpx`‑based) offers the same API for `asyncio` applications
  (e.g. FastAPI), plus streaming conversation methods.
- Low‑level **service classes** (`ConversationWithModelService`, `ExtendedConversationWithModelService`,
  `TranslateService`,
  `GenerativeAnswerService`, health services) perform the actual HTTP calls and can be used directly when finer‑grained
  control is required.
- `HttpRequester` (in `utils/http.py`) is a small wrapper around `requests` that adds logging, configurable retries
  (connection errors on any method, error-status retries on idempotent methods only), and unified error translation.
- `AsyncHttpRequester` (in `utils/http_async.py`) is its `httpx`‑based asynchronous counterpart with the same retry
  and error‑translation contract (plus a `stream()` helper for SSE responses).
- A dedicated **exception hierarchy** (`exceptions.py`) maps HTTP errors to meaningful Python exceptions.

In short, `llm_router_lib` provides **both** the contract (the “schema”) **and** a convenient client to consume the
router service.

## Installation

The library targets **Python 3.10.6** and uses a `virtualenv`. Install it in editable mode for development:

```bash

# Clone the repository (if you haven't already)

git clone https://github.com/radlab-dev-group/llm-router.git
cd llm-router/llm_router_lib

# Create and activate a virtual environment

python3 -m venv .venv
source .venv/bin/activate

# Install the package and its dependencies

pip install -e .
```

All runtime dependencies (`requests`, `pydantic`, plus the packages listed in `requirements.txt`) are declared in the
project’s `requirements.txt`.

## Quick start

```python
from llm_router_lib import LLMRouterClient

# Initialise the client – point it at the router’s host (do **not** include the `/api` prefix)

client = LLMRouterClient(
    api="http://localhost:8080",  # router host URL
    token="YOUR_ROUTER_TOKEN",  # optional, if router requires auth
)

# Call the standard conversation endpoint with named keyword arguments –
# the client builds the Pydantic request model for you.

response = client.conversation_with_model(
    user_last_statement="Hello, how are you?",
    model="google/gemma-3-12b-it",
    temperature=0.7,
    max_new_tokens=128,
)

# response is a typed `ConversationResponse` model:
print(response.response)  # → the assistant's reply text
print(response.generation_time)  # → seconds taken by the server
```

You can also pass a ready‑made `pydantic` request model via the `payload`
keyword (all endpoint parameters are keyword‑only – there are no positional arguments):

```python
from llm_router_lib.data_models.builtin_chat import ConversationWithModelRequest

payload = ConversationWithModelRequest(
    model_name="google/gemma-3-12b-it",
    user_last_statement="Hello, how are you?",
    temperature=0.7,
    max_new_tokens=128,
)

response = client.conversation_with_model(payload=payload)
```

> **Note:** raw `dict` payloads are no longer accepted – passing a `dict` as
> `payload` raises `TypeError`. Build the matching Pydantic model explicitly
> (e.g. `ConversationWithModelRequest(**dict_payload)`) or use the named
> keyword arguments. Calling a generation method with neither `payload` nor
> enough named arguments raises `NoArgsAndNoPayloadError`.

## Data models

All request payloads are defined in `llm_router_lib/data_models`.  
A common base class supplies shared options:

```python
class BaseModelOptions(BaseModel):
    """Options shared across many endpoint models."""
    mask_payload: bool = False
    masker_pipeline: Optional[List[str]] = None
```

### Conversation models

| Model                                  | Required fields                     | Optional / extra fields                                   |
|----------------------------------------|-------------------------------------|-----------------------------------------------------------|
| `ConversationWithModelRequest`         | `model_name`, `user_last_statement` | `temperature`, `max_new_tokens`, `historical_messages`, … |
| `ExtendedConversationWithModelRequest` | All of the above + `system_prompt`  | –                                                         |

### Utility models (selected examples)

| Model                                 | Required fields                        | Optional fields (generation parameters)                                   |
|---------------------------------------|----------------------------------------|---------------------------------------------------------------------------|
| `GenerateQuestionsModel`              | `texts` + `model_name`                 | `number_of_questions`, generation opts                                    |
| `GenerateArticleFromTextModel`        | `text` + `model_name`                  | generation opts                                                           |
| `TranslateModel`                      | `texts` + `model_name`                 | generation opts                                                           |
| `GenerativeAnswerModel`               | `question_str`, `texts` + `model_name` | `doc_name_in_answer`, `question_prompt`, `system_prompt`, generation opts |
| `OpenAIChatModel` (OpenAI‑compatible) | `model`, `messages`                    | `stream`, `keep_alive`, `language`, `options`                             |
| `SimplifyTextModel`                   | `texts`, `model_name`                  | generation opts                                                           |
| `CreateFullArticleFromTextsModel`     | `user_query`, `texts`, `model_name`    | `article_type`, generation opts                                           |
| `GenerateLabelModel`                  | `texts` + `model_name`                 | generation opts                                                           |

*(All utility models inherit from `BaseModelOptions` and therefore share the `mask_payload` and `masker_pipeline`
flags.)*

## Services (low‑level wrappers)

If you need direct access to the HTTP layer, the library exposes a set of service classes in `llm_router_lib/services`:

| Service class                          | Endpoint (relative to `api`)            | Payload model (if any)                 |
|----------------------------------------|-----------------------------------------|----------------------------------------|
| `ConversationWithModelService`         | `/api/conversation_with_model`          | `ConversationWithModelRequest`         |
| `ExtendedConversationWithModelService` | `/api/extended_conversation_with_model` | `ExtendedConversationWithModelRequest` |
| `TranslateService`                     | `/api/translate`                        | `TranslateModel`                       |
| `SimplifyTextService`                  | `/api/simplify_text`                    | `SimplifyTextModel`                    |
| `GenerativeAnswerService`              | `/api/generative_answer`                | `GenerativeAnswerModel`                |
| `GenerativeAnswerWithCitationsService` | `/api/generative_answer_with_citations` | `GenerativeAnswerModel`                |
| `RewriteQueryService`                  | `/api/rewrite_query`                    | `RewriteQueryModel`                    |
| `GenerateQuestionsService`             | `/api/generate_questions`               | `GenerateQuestionsModel`               |
| `GenerateLabelService`                 | `/api/generate_label`                   | `GenerateLabelModel`                   |
| `PingService`                          | `/api/ping`                             | *none*                                 |
| `VersionService`                       | `/api/version`                          | *none*                                 |

These services inherit from `BaseConversationServiceInterface`, which provides `call_post` and `call_get` helpers that
perform JSON parsing and raise the library‑specific exceptions on failure.

### Example: using a service directly

```python
from llm_router_lib.services.conversation import ConversationWithModelService
from llm_router_lib.utils.http import HttpRequester
import logging

http = HttpRequester(base_url="http://localhost:8080", token="...", timeout=10)
logger = logging.getLogger("demo")

service = ConversationWithModelService(http, logger)
payload = {
    "model_name": "google/gemma-3-12b-it",
    "user_last_statement": "Hi!",
}
response = service.call_post(payload)
print(response)
```

## Thin client wrapper (`LLMRouterClient`)

`LLMRouterClient` aggregates the low‑level services and exposes a concise, high‑level API:

Every endpoint method shares **one keyword‑only calling contract**: pass a pre‑built Pydantic request model via
`payload=…`, **or** pass the named domain arguments (plus `model` and optional `temperature` / `max_new_tokens`) and the
client builds the request model for you. Raw `dict` payloads are rejected (`TypeError`); generation defaults come from
the Pydantic models. Calling a generation method with neither `payload` nor enough named arguments raises
`NoArgsAndNoPayloadError`.

| Method                                  | Endpoint                                     | Domain arguments (all keyword‑only)                                                                     |
|-----------------------------------------|----------------------------------------------|---------------------------------------------------------------------------------------------------------|
| `conversation_with_model(...)`          | `POST /api/conversation_with_model`          | `user_last_statement`, `historical_messages`, `model`, `temperature`, `max_new_tokens`                  |
| `extended_conversation_with_model(...)` | `POST /api/extended_conversation_with_model` | `user_last_statement`, `historical_messages`, `system_prompt`, `model`, `temperature`, `max_new_tokens` |
| `polarity_3c(...)`                      | `POST /api/polarity_3c`                      | `texts`, `model`, `temperature`, `max_new_tokens`                                                       |
| `translate(...)`                        | `POST /api/translate`                        | `texts`, `model`, `temperature`, `max_new_tokens`                                                       |
| `simplify_text(...)`                    | `POST /api/simplify_text`                    | `texts`, `model`, `temperature`, `max_new_tokens`                                                       |
| `generative_answer(...)`                | `POST /api/generative_answer`                | `texts`, `question_str`, `model`, `temperature`, `max_new_tokens`                                       |
| `generative_answer_with_citations(...)` | `POST /api/generative_answer_with_citations` | `enumerated_documents`, `question_str`, `system_prompt`, `model`, `temperature`, `max_new_tokens`       |
| `rewrite_query(...)`                    | `POST /api/rewrite_query`                    | `user_last_statement`, `historical_messages`, `model`, `lang`, `temperature`, `max_new_tokens`          |
| `generate_article_from_text(...)`       | `POST /api/generate_article_from_text`       | `text`, `model`, `temperature`, `max_new_tokens`                                                        |
| `generate_article_from_texts(...)`      | `POST /api/generate_article_from_texts`      | `texts`, `model`, `temperature`, `max_new_tokens`                                                       |
| `create_full_article_from_texts(...)`   | `POST /api/create_full_article_from_texts`   | `user_query`, `texts`, `article_type`, `model`, `temperature`, `max_new_tokens`                         |
| `generate_questions(...)`               | `POST /api/generate_questions`               | `texts`, `number_of_questions`, `model`, `temperature`, `max_new_tokens`                                |
| `generate_label(...)`                   | `POST /api/generate_label`                   | `texts`, `model`, `temperature`, `max_new_tokens`                                                       |
| `ping()`                                | `GET /api/ping`                              | – (health‑check endpoint)                                                                               |
| `version()`                             | `GET /api/version`                           | – (router version information)                                                                          |
| `models()`                              | `GET /v1/models`                             | – (available model list; use `.ids` / `.data`)                                                          |

Every method above also accepts `payload=<RequestModel>` as the alternative to the named arguments (e.g.
`translate(payload=TranslateModel(...))`).

All methods return a **typed response model** (a Pydantic `BaseModel`) validated from the JSON body — see
[`RESPONSE_MODELS.md`](RESPONSE_MODELS.md) for the full reference and the method→model mapping. Call
`.model_dump()` on the result to get the plain `dict` back. Errors from the underlying HTTP layer are translated into
the following exceptions (defined in `exceptions.py`):

- `LLMRouterError` – base class for all library‑specific errors.
- `AuthenticationError` – HTTP 401/403 (invalid or missing token).
- `RateLimitError` – HTTP 429 (too many requests).
- `PayloadValidationError` – HTTP 400 (malformed payload).
- `NoArgsAndNoPayloadError` – client‑side validation: raised when a generation method is called without `payload` and
  without enough named arguments.

> **Naming.** This exception used to be called `ValidationError`, which collides with `pydantic.ValidationError` — a real
> hazard in modules importing both, where `except ValidationError` silently catches the wrong one. The old name is still
> exported as an alias of `PayloadValidationError` so existing code keeps working, but new code should use
> `PayloadValidationError`.

### Query rewriting and cited RAG answers

Both `LLMRouterClient` and `AsyncLLMRouterClient` expose these dedicated methods. They use the normal
keyword-only `payload=...` or named-argument contract, default model selection, authentication, and error
handling. The asynchronous methods have the same arguments and are awaited.

```python
from llm_router_lib import LLMRouterClient
from llm_router_lib.data_models import GenerativeAnswerModel

with LLMRouterClient(api="http://localhost:8080", default_model="my-model") as client:
    query = client.rewrite_query(
        user_last_statement="When was it founded?",
        historical_messages=[{"user": "Who founded Acme?", "assistant": "Ada."}],
        lang="en",
    )
    print(query.rewritten_query)  # Standalone search query, not an answer

    documents = [
        {"n": 8, "text_str": "Acme was founded in 2000.", "document_name": "acme.pdf",
         "document_id": "doc-1", "text_id": "fragment-a", "page_number": 4},
        {"n": 3, "text_str": "Ada founded Acme.", "document_name": "acme.pdf",
         "document_id": "doc-1", "text_id": "fragment-b", "page_number": 7},
    ]
    answer = client.generative_answer_with_citations(
        question_str=query.rewritten_query,
        enumerated_documents=documents,
        system_prompt="Answer briefly in English.",
    )
    print(answer.response)  # Generated answer with references such as [8]
    print([(citation.n, citation.text_id) for citation in answer.citations])

    # A prebuilt model also supports advanced options such as question_prompt.
    payload = GenerativeAnswerModel(
        model_name="my-model",
        question_str=query.rewritten_query,
        enumerated_documents=documents,
        system_prompt_with_enumerated_documents=True,
        system_prompt="Answer briefly in English.",
        question_prompt="Be precise.",
    )
    answer = client.generative_answer_with_citations(payload=payload)
```

- `POST /api/rewrite_query` accepts `RewriteQueryModel`: required `model_name` and
  `user_last_statement`, optional `historical_messages` (chronological complete `{user, assistant}`
  turns, default `[]`), `language` and generation options. The client argument `lang` maps to the wire
  field `language`. It returns `RewriteQueryResponse` with `.rewritten_query` and `.generation_time`.
- `POST /api/generative_answer_with_citations` accepts `model_name`, `question_str`, nonempty
  `enumerated_documents`, optional `system_prompt`, `question_prompt`, `language` and generation
  options. It generates an answer and returns `GenerativeAnswerResponse` with `.response`,
  `.citations` and `.generation_time`. Numbered context is forced on even when
  `system_prompt_with_enumerated_documents` is omitted or false in the HTTP request or named client
  arguments. Prebuilt `GenerativeAnswerModel` instances need the flag set to `True` to validate
  numbered context at construction time. `texts` cannot supply or replace this numbered context.
- Each fragment requires a unique positive integer `n`, nonblank `text_str`, and `document_name`.
  Optional metadata includes `text_id`, `document_id`, `page_number`, `char_start`, `char_end`;
  extra metadata is preserved. The router preserves supplied order and numbers (including gaps),
  does not shuffle, merge, or drop fragments, and appends citation instructions to custom system
  prompts. `.citations` contains **all fragments actually supplied as context**, not just the cited
  subset, allowing unambiguous mapping even when fragments share a document name.
- Unknown numeric `[n]` references fail response validation instead of being returned as valid
  citations. The router does not claim to verify the factual accuracy of a model's citations.
- Existing `generative_answer(texts=..., question_str=...)` remains compatible. Its optional
  `system_prompt_with_enumerated_documents=True` and `enumerated_documents` also use the shared
  numbered-context implementation. There is no separate prompt-only endpoint.
- Both dedicated routes require the `builtin` permission when authentication is enabled.

:::tip **Field naming across models**

Models for the built‑in generative endpoints use ``model_name`` as the field key (e.g.
``ConversationWithModelRequest``). The OpenAI‑compatible endpoint model uses ``model`` instead, to match the official
OpenAI API schema:

| Model class                      | Key for model identifier |
|----------------------------------|--------------------------|
| ``ConversationWithModelRequest`` | ``model_name``           |
| ``OpenAIChatModel``              | ``model``                |

:::

:::tip **Context manager support**

All public types (`LLMRouterClient`, `HttpRequester`) implement ``__enter__`` / ``__exit__``, so they can be used with
the
``with`` statement to guarantee resource cleanup:

```python
from llm_router_lib import LLMRouterClient

with LLMRouterClient(api="http://localhost:8080", token="...") as client:
    result = client.conversation_with_model(  # session closed automatically
        user_last_statement="Hi!",
        model="google/gemma-3-12b-it",
    )
```

:::

## Async client (`AsyncLLMRouterClient`)

`AsyncLLMRouterClient` (in `async_client.py`, backed by `httpx`) is a drop‑in `async` alternative to
`LLMRouterClient` for `asyncio` applications (e.g. FastAPI): **the same 14 methods, the same keyword‑only calling
contract and the same typed response models**, plus streaming support. It shares the retry policy (connection errors
on any method, error-status retries on idempotent methods only, exponential back‑off), the bearer‑token handling and
the error translation of the synchronous client, and the payload‑building contract (`utils/payload.py`) is the single
source of truth for both clients.

```python
import asyncio
from llm_router_lib import AsyncLLMRouterClient

async def main():
    async with AsyncLLMRouterClient(
        api="http://localhost:8080",  # router host URL
        token="YOUR_ROUTER_TOKEN",
    ) as client:  # client closed automatically
        # same unified contract as the sync client:
        response = await client.conversation_with_model(
            user_last_statement="Hello, how are you?",
            model="google/gemma-3-12b-it",
        )
        print(response.response)

asyncio.run(main())
```

### Streaming

The two conversation endpoints have streaming variants that send the request with `stream: true` and yield
normalised `StreamEvent` objects (`text` – the text delta, `raw` – the original parsed chunk, `done` – end of the
generation). The router forwards provider streams as‑is, so the client transparently handles both
OpenAI‑compatible SSE chunks and Ollama NDJSON chunks:

```python
async def main():
    async with AsyncLLMRouterClient(api="http://localhost:8080", token="...") as client:
        async for event in client.stream_conversation_with_model(
            user_last_statement="Hello!",
            model="google/gemma-3-12b-it",
        ):
            if event.text:
                print(event.text, end="", flush=True)
            if event.done:
                break
        print()

        # or aggregate the whole stream into the final text:
        text = await client.collect_stream_text(
            client.stream_conversation_with_model(
                user_last_statement="Hello!",
                model="google/gemma-3-12b-it",
            )
        )

asyncio.run(main())
```

Notes:

- `stream_timeout` (constructor argument, default `None`) is the read timeout for streamed bodies; `None` disables
  it so long generations are not cut off by the short default request timeout.
- Streaming requests are **never retried** (a partial body would make a blind retry unsafe); unary requests follow
  the same retry policy as the synchronous client, including the rule that a `POST` answered with an error status is
  not re‑sent (see [Retry policy](#retry-policy)).
- A streamed `{"error": ...}` chunk raises `LLMRouterError`.
- `httpx` is a runtime dependency of the async client (installed with the API requirements – see `requirements.txt`).

| Streaming method                              | Endpoint                                     | Domain arguments (all keyword‑only)                                                                     |
|-----------------------------------------------|----------------------------------------------|---------------------------------------------------------------------------------------------------------|
| `stream_conversation_with_model(...)`         | `POST /api/conversation_with_model`          | `user_last_statement`, `historical_messages`, `model`, `temperature`, `max_new_tokens`                  |
| `stream_extended_conversation_with_model(...)`| `POST /api/extended_conversation_with_model` | `user_last_statement`, `historical_messages`, `system_prompt`, `model`, `temperature`, `max_new_tokens` |

All 14 unary methods of the async client are async equivalents of the sync ones listed above
(`conversation_with_model`, `extended_conversation_with_model`, the nine utility methods and `ping` / `version` /
`models`).

## Retry policy

The transport retries in two clearly separated ways, and both clients share the policy:

- **Connection errors** (the request never reached the router) are retried for **every** method, `POST` included —
  nothing was sent, so re-sending is safe.
- **Error statuses** (`429`, `500`, `502`, `503`, `504` — `RETRY_STATUS_CODELIST`) are retried for the **idempotent
  methods only** (`GET` / `PUT` / `DELETE`). A `POST` that the router answered with an error may already have been
  executed and billed by a provider, and picking a different provider for the next attempt is the router's own
  failover job — retrying it in the SDK would multiply that work on the provider that just failed. Such a response
  is translated to the matching exception (`RateLimitError` / `LLMRouterError`) and raised immediately.

Back‑off is exponential with `RETRY_BACKOFF_FACTOR`; the attempt budget is `retries` (default
`DEFAULT_RETRIES` from `core/constants.py`), and `stream`ed requests are never retried.

## Utilities

- **`utils/http.py` – `HttpRequester`**  
  Handles URL construction, bearer‑token injection, configurable retries (via `urllib3.Retry`), and unified error
  mapping. It returns the raw `requests.Response` after validation.

- **`utils/http_async.py` – `AsyncHttpRequester`**
  The `httpx`‑based async counterpart: same URL construction, bearer‑token injection, retry policy and error mapping,
  plus `stream()` (an async context manager for SSE responses).

- **`utils/payload.py` – `build_payload`**
  The shared payload‑building contract (Pydantic model / named arguments / dict rejection) used by both clients.

- **`utils/stream.py` – `parse_stream_line` / `iter_events`**
  Normalise raw stream lines (OpenAI SSE, Ollama NDJSON, error chunks, `data: [DONE]`) into typed `StreamEvent`s.

- **`exceptions.py`** – centralised exception definitions (see above).

## Development & testing

Manual end‑to‑end harnesses live in [`examples/integration`](../examples/integration/README.md). They are *smoke
scripts*, not tests: they require a reachable router, so `pytest` never collects them and no CI job runs them. Example
usage:

```bash
LLM_API_HOST=http://127.0.0.1:8080 LLM_API_TOKEN=... \
    python examples/integration/smoke_llm_router_client.py
```

This script spins up a `LLMRouterClient` instance and runs a suite of end‑to‑end tests covering conversation, extended
conversation, translation, generative answering, and health checks.

The asynchronous equivalent (`examples/integration/smoke_async_llm_router_client.py`) exercises
`AsyncLLMRouterClient` against a live router, including a token‑by‑token streaming conversation.

The unit tests (including the async ones – `pytest-asyncio`) are run with the regular test suite:

```bash
pytest llm_router_lib/tests
```
