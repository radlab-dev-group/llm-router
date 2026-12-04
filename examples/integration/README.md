# Integration smoke scripts

Manual, end-to-end checks you run **against a live router** with your own key.

These are not tests. They hit a real deployment, print what came back and exit,
so `pytest` deliberately does not collect them (nothing here is named
`test_*.py`), and no CI job runs them. The automated suites live next to the
code they cover: `llm_router_lib/tests`, `llm_router_api/tests`,
`llm_router_cli/tests`.

They used to live in `llm_router_lib/tests/` under names like
`llm_router_client.py` and `builtin_utils.py`, where they looked like tests
without being ones.

## Configuration

| Variable        | Default                | Meaning                          |
|-----------------|------------------------|----------------------------------|
| `LLM_API_HOST`  | `http://127.0.0.1:8080`| Base URL of the router           |
| `LLM_API_TOKEN` | *(empty)*              | API key sent as the bearer token |

## Scripts

Run from the repository root, after `pip install -e .`:

```bash
# Sync client: conversation, extended conversation, generative answer,
# translation, simplification, question generation, labelling, ping, version.
LLM_API_HOST=http://127.0.0.1:8080 LLM_API_TOKEN=sk-... \
    python examples/integration/smoke_llm_router_client.py

# Async client: meta endpoints, one completion, one token-by-token stream.
LLM_API_HOST=http://127.0.0.1:8080 LLM_API_TOKEN=sk-... \
    python examples/integration/smoke_async_llm_router_client.py
```

| File                                 | What it does                                                              |
|--------------------------------------|---------------------------------------------------------------------------|
| `smoke_llm_router_client.py`         | Entry point for the sync `LLMRouterClient` — run this one.                |
| `smoke_async_llm_router_client.py`   | Entry point for the `AsyncLLMRouterClient`, including streaming.          |
| `smoke_base.py`                      | `BaseEndpointTest`: payload + client method + run, shared by the cases.   |
| `smoke_builtin_conversation.py`      | Conversation / extended conversation / generative answer cases.           |
| `smoke_builtin_utils.py`             | Polarity, translation, simplification, questions, labels.                 |
| `smoke_builtin_health.py`            | `ping` and `version`.                                                     |
| `openai_response_simple.py`          | Router over the OpenAI Responses protocol (official SDK), single prompt.  |
| `openai_response_history.py`         | Same protocol check with a prepared multi-turn history.                   |

`openai_response_*.py` need the `openai` package (`examples/requirements.txt`);
the `smoke_*` scripts need only `llm_router_lib` (and `httpx` for the async one).

## Adding a case

Subclass `BaseEndpointTest` in one of the `smoke_builtin_*.py` modules — set
`payload`, `payload_model` and `client_method()` — then append it to
`prepare_tests()` in `smoke_llm_router_client.py`.
