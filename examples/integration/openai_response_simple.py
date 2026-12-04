"""
Smoke script: the official OpenAI SDK against a live router (single prompt).

Checks that the router speaks the OpenAI Responses protocol end to end.  Needs
a reachable router, so it is a smoke script rather than a test.

Usage::

    LLM_API_HOST=http://127.0.0.1:8080 LLM_API_TOKEN=... \
        python examples/integration/openai_response_simple.py
"""

import os

from openai import OpenAI

client = OpenAI(
    base_url=os.getenv("LLM_API_HOST", "http://127.0.0.1:8080"),
    api_key=os.getenv("LLM_API_TOKEN", "ollama"),
)

RESPONSE_RESULT = client.responses.create(
    model="google/gemma-3-12b-it",
    # model="gpt-oss:120b",
    input="Write a short poem about the color blue",
)
print(RESPONSE_RESULT.output_text)
