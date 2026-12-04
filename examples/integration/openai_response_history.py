"""
Smoke script: the official OpenAI SDK against a live router (multi-turn history).

Same protocol check as ``openai_response_simple.py`` but passing a prepared
conversation instead of a single prompt.  Needs a reachable router, so it is a
smoke script rather than a test.

Usage::

    LLM_API_HOST=http://127.0.0.1:8080 LLM_API_TOKEN=... \
        python examples/integration/openai_response_history.py
"""

import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LLM_API_HOST", "http://127.0.0.1:8080"),
    api_key=os.getenv("LLM_API_TOKEN", "ollama"),
)

conversation = [
    {
        "role": "system",
        "content": "Jesteś pomocnym asystentem, odpowiadasz zwięźle.",
    },
    {"role": "user", "content": "Podaj krótko, czym jest AI."},
    {
        "role": "assistant",
        "content": "AI to dziedzina tworząca systemy uczące się z danych.",
    },
    {"role": "user", "content": "Wymień 2 zastosowania AI w medycynie."},
]

RESPONSE_RESULT = client.responses.create(
    model="google/gemma-3-12b-it",
    # model="gpt-oss:120b",
    input=conversation,
)

print(RESPONSE_RESULT.output_text)
