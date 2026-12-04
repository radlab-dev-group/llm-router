# Integration Examples with LLM Router

This directory contains example boilerplates that demonstrate how easy it is to integrate popular LLM libraries with the
router by simply switching the host.

---

## Available Examples

- **[LlamaIndex](llamaindex_example.py)** – Integration with LlamaIndex (GPT Index)
- **[Using LlamaIndex with Local Models](README_LLAMAINDEX.md)** – Guide for mapping OpenAI model names to local models
  via the router.
- **[LangChain](langchain_example.py)** – Integration with LangChain
- **[OpenAI SDK](openai_example.py)** – Direct integration with the OpenAI Python SDK
- **[LiteLLM](litellm_example.py)** – Integration with LiteLLM
- **[Haystack](haystack_example.py)** – Integration with Haystack
- **[Integration smoke scripts](integration/README.md)** – Manual end‑to‑end checks against a live router: sync/async
  `LLMRouterClient` harnesses and OpenAI Responses protocol probes. Not tests – nothing here is collected by pytest.

## Core Principle

All examples work on the same principle: **just change `base_url` / `api_base` to the address of your router**, and the
router will automatically:

1. ✅ Distribute traffic among available providers
2. ✅ Perform load balancing
3. ✅ Provide health checking
4. ✅ Supply monitoring and metrics
5. ✅ Handle streaming and non‑streaming responses

---

## Quick Start

Each example can be run directly:

```shell script
# LlamaIndex
python examples/llamaindex_example.py

# LangChain
python examples/langchain_example.py

# OpenAI SDK
python examples/openai_example.py

# LiteLLM
python examples/litellm_example.py

# Haystack
python examples/haystack_example.py

# Integration smoke scripts (need a running router)
LLM_API_HOST=http://127.0.0.1:8080 LLM_API_TOKEN=... \
    python examples/integration/smoke_llm_router_client.py
```

---

## Example Structure

Each example includes:

1. **Basic configuration** – how to point the library at the router
2. **Streaming** – handling streaming responses
3. **Non‑streaming** – handling full responses
4. **Error handling** – managing errors

---

## Full Stack with Local Models

The quick‑start guides for running the full stack with **local models** are included in the repository:

- **Gemma 3 12B‑IT** – [README](quickstart/google-gemma3-12b-it/README.md)
- **Bielik 11B‑v2.3‑Instruct** – [README](quickstart/speakleash-bielik-11b-v2_3-Instruct/README.md)

These guides walk you through:

1. Installing **vLLM** and the respective model.
2. Setting up **LLM‑Router** with the provided `models-config.json`.
3. Testing the end‑to‑end flow (router → vLLM).

Follow the linked README files for step‑by‑step instructions to launch a complete stack locally.

---

## Additional Information

Learn more about the router:

- [Main README](../README.md)
- [API Documentation](../llm_router_api/README.md)
- [Endpoints Overview](../llm_router_api/endpoints/README.md)
- [Load‑Balancing Strategies](../llm_router_api/docs/LB_STRATEGIES.md)
