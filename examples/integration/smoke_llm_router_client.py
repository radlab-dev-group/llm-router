"""
Manual end-to-end smoke run of :class:`LLMRouterClient` against a live router.

Walks the endpoints registered in :func:`prepare_tests` and prints every
request payload and response, so a deployed router can be checked by eye.
This is a *smoke script*, not a unit test: it needs a reachable router and is
therefore never collected by pytest.

Usage (``pip install -e .`` first)::

    LLM_API_HOST=http://127.0.0.1:8080 LLM_API_TOKEN=... \
        python examples/integration/smoke_llm_router_client.py
"""

import os
import json

from llm_router_lib import LLMRouterClient
from smoke_builtin_conversation import (
    ConversationWithModelTest,
    ExtendedConversationWithModelTest,
    GenerativeAnswerModelTest,
)
from smoke_builtin_health import PingTest, VersionTest
from smoke_builtin_utils import (
    TranslateModelTest,
    SimplifyTextModelTest,
    GenerateQuestionsModelTest,
    GenerateLabelModelTest,
)


class Models:
    google_gemma_vllm = "google/gemma-3-12b-it"
    speakleash_bielik_2_3 = "speakleash/Bielik-11B-v2.3-Instruct"


def prepare_tests(client: LLMRouterClient):
    return [
        [ConversationWithModelTest(client=client), Models.google_gemma_vllm],
        [ExtendedConversationWithModelTest(client=client), Models.google_gemma_vllm],
        [GenerativeAnswerModelTest(client=client), Models.google_gemma_vllm],
        [TranslateModelTest(client=client), Models.speakleash_bielik_2_3],
        [SimplifyTextModelTest(client=client), Models.speakleash_bielik_2_3],
        [
            GenerateQuestionsModelTest(client=client),
            Models.speakleash_bielik_2_3,
        ],
        [
            GenerateLabelModelTest(client=client),
            Models.speakleash_bielik_2_3,
        ],
        [PingTest(client=client), None],
        [VersionTest(client=client), None],
    ]


def main():
    api_host = os.getenv("LLM_API_HOST", "http://127.0.0.1:8080")
    token = os.getenv("LLM_API_TOKEN", "")

    client = LLMRouterClient(api=api_host, token=token, timeout=180)

    for test, model_name in prepare_tests(client):
        print("--" * 50)
        test_result = test.run(model_name=model_name)
        # Client methods now return typed response models; serialise to a
        # plain dict before JSON-printing so both shapes work.
        if hasattr(test_result, "model_dump"):
            test_result = test_result.model_dump()
        print(" =========== response =========== ")
        print(json.dumps(test_result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
