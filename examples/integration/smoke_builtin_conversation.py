"""
Smoke scripts for the conversation / generative-answer endpoints.

Defines the concrete :class:`smoke_base.BaseEndpointTest` subclasses used by
``smoke_llm_router_client.py`` (conversation, extended conversation and
generative answer).  Not collected by pytest.
"""

from llm_router_lib.data_models.builtin_utils import GenerativeAnswerModel

from llm_router_lib.data_models.builtin_chat import (
    ConversationWithModelRequest,
    ExtendedConversationWithModelRequest,
)

from smoke_base import BaseEndpointTest


class ConversationWithModelTest(BaseEndpointTest):
    payload = {
        "model_name": "google/gemma-3-12b-it",
        "user_last_statement": "Cześć, jak się masz?",
        "historical_messages": [
            {"user": "Witaj"},
            {"assistant": "Witam!"},
        ],
        "temperature": 0.7,
        "max_new_tokens": 128,
    }
    payload_model = ConversationWithModelRequest

    def client_method(self):
        return self._client.conversation_with_model


class ExtendedConversationWithModelTest(BaseEndpointTest):
    payload = {
        "model_name": "google/gemma-3-12b-it",
        "user_last_statement": "Cześć, jak się masz?",
        "system_prompt": "Odpowiadaj jak mistrz Yoda.",
        "temperature": 0.7,
        "max_new_tokens": 128,
    }
    payload_model = ExtendedConversationWithModelRequest

    def client_method(self):
        return self._client.extended_conversation_with_model


class GenerativeAnswerModelTest(BaseEndpointTest):
    payload = {
        "model_name": "google/gemma-3-12b-it",
        "question_str": "Jakie kolory występują w tekstach?",
        "texts": [
            "Jesień przeplatała się kolorami pomarańczowymi z czerwienią!",
            "Białe buty zawsze szybko się brudzą!",
            "Tęcza ma wszelakie kolory! A białego nie ma?!",
        ],
        "system_prompt": "Odpowiadaj jak mistrz Yoda.",
        "question_prompt": "Podaj z osobna dla każdego tekstu",
        "temperature": 0.7,
        "max_new_tokens": 128,
    }
    payload_model = GenerativeAnswerModel

    def client_method(self):
        return self._client.generative_answer
