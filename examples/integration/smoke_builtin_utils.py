"""
Smoke scripts for the utility endpoints (polarity, translation, simplification,
question generation, labelling).

Used by ``smoke_llm_router_client.py``.  Not collected by pytest.
"""

from llm_router_lib.data_models.builtin_utils import (
    Polarity3cModel,
    TranslateModel,
    SimplifyTextModel,
    GenerateQuestionsModel,
    GenerateLabelModel,
)

from smoke_base import BaseEndpointTest


class Polarity3cModelTest(BaseEndpointTest):
    payload = {
        "model_name": "google/gemma-3-12b-it",
        "language": "pl",
        "texts": [
            "To jest niesamowity, wspaniały produkt! Bardzo polecam!",
            "Totalna katastrofa, nie polecam nikomu, produkt zepsuty.",
            "Produkt spełnia podstawowe wymagania, "
            "ale niczym szczególnym się nie wyróżnia.",
        ],
        "temperature": 0.0,
    }
    payload_model = Polarity3cModel

    def client_method(self):
        return self._client.polarity_3c


class TranslateModelTest(BaseEndpointTest):
    payload = {
        "model_name": "google/gemma-3-12b-it",
        "language": "pl",
        "texts": [
            "Jesień przeplatała się kolorami pomarańczowymi z czerwienią!",
            "Białe buty zawsze szybko się brudzą!",
            "Tęcza ma wszelakie kolory! A białego nie ma?!",
        ],
        "temperature": 0.2,
    }
    payload_model = TranslateModel

    def client_method(self):
        return self._client.translate


class SimplifyTextModelTest(BaseEndpointTest):
    payload = {
        "model_name": "google/gemma-3-12b-it",
        "language": "pl",
        "texts": [
            "Zgodnie z postanowieniami rozporządzenia ministerialnego, "
            "podmioty gospodarcze zobowiązane są do terminowego "
            "przekazywania stosownych raportów.",
            "Konsekwencje nieprawomocnego orzeczenia sądu niższej instancji "
            "należą przeanalizować pod kątem dalszych kroków procesowych.",
        ],
        "temperature": 0.2,
    }
    payload_model = SimplifyTextModel

    def client_method(self):
        return self._client.simplify_text


class GenerateQuestionsModelTest(BaseEndpointTest):
    payload = {
        "model_name": "google/gemma-3-12b-it",
        "language": "pl",
        "texts": [
            "Jesień przeplatała się kolorami pomarańczowymi z czerwienią!",
            "Białe buty zawsze szybko się brudzą!",
            "Tęcza ma wszelakie kolory! A białego nie ma?!",
        ],
        "number_of_questions": 2,
        "temperature": 0.2,
    }
    payload_model = GenerateQuestionsModel

    def client_method(self):
        return self._client.generate_questions


class GenerateLabelModelTest(BaseEndpointTest):
    payload = {
        "model_name": "google/gemma-3-12b-it",
        "language": "pl",
        "texts": [
            "Nowe smartfony z większą baterią i szybszym ładowaniem "
            "trafiają na rynek.",
            "Firma ogłosiła premierę kolejnej generacji "
            "swoich aparatów fotograficznych.",
            "Technologiczny gigant zaprezentował nową linię laptopów o niższej cenie.",
        ],
        "temperature": 0.2,
    }
    payload_model = GenerateLabelModel

    def client_method(self):
        return self._client.generate_label
