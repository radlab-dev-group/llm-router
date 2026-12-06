"""
Tests for the provider with no host — ``api_type: mock``.

Covered, without a socket anywhere:

* the endpoint descriptors, the headers and the ping path of
  :class:`~llm_router_api.core.api_types.mock.MockApiType`;
* the knobs of ``provider_options.mock`` and the text they act on (echo,
  declared reply, fallback), the token estimate and the delta split;
* the three shapes of an answer: a completion, a stream of SSE frames, an
  embedding vector;
* the dispatcher hooks that make the transport ask before it dials;
* the executor's two short‑circuits, including the usage tap a mocked stream
  is fed through;
* one request through the real Flask app, so the seam the unit tests stub —
  endpoint → load balancing → executor → mock — is proven once.
"""

from __future__ import annotations

import json
import math
import os
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

import pytest  # noqa: E402

from llm_router_api.core.api_types import mock as mock_ep  # noqa: E402
from llm_router_api.core.api_types.dispatcher import (  # noqa: E402
    API_TYPES,
    ApiTypesDispatcher,
)
from llm_router_api.core.model_handler import ApiModel  # noqa: E402
from llm_router_api.core.api_types.mock import (  # noqa: E402
    DEFAULT_CHUNKS,
    DEFAULT_EMBEDDING_DIMENSIONS,
    FALLBACK_REPLY,
    MAX_LATENCY_MS,
    MOCK_API_TYPE,
    SYSTEM_FINGERPRINT,
    MockApiType,
    embedding_vector,
    estimate_tokens,
    mock_options,
    prompt_text,
    reply_text,
    split_reply,
)
from llm_router_api.endpoints.endpoint_i import (  # noqa: E402
    EndpointWithHttpRequestI,
)
from llm_router_api.core.stream_handler import (  # noqa: E402
    StreamConversion,
)
from llm_router_api.endpoints.httprequest import HttpRequestExecutor  # noqa: E402


def _provider(**overrides) -> dict:
    base = {
        "id": "mock-1",
        "name": "mock/echo",
        "model_path": "mock/echo",
        "api_host": "mock://local",
        "api_token": "",
        "api_type": MOCK_API_TYPE,
        "is_embedding": False,
        "provider_options": {},
    }
    base.update(overrides)
    return base


def _api_model(**overrides) -> ApiModel:
    """
    The provider as the executor sees it: an ``ApiModel``, not a mapping.

    The executor reads the provider's fields as attributes, so a test that
    hands it a dict is testing a shape nothing produces.
    """
    cfg = _provider(**overrides)
    return ApiModel.from_config(cfg["name"], cfg)


def _decode(frames) -> list:
    """
    Decode SSE frames into their payloads (``None`` for ``[DONE]``).
    """
    out = []
    for chunk in frames:
        for line in chunk.decode("utf-8").split("\n"):
            line = line.strip()
            if not line.startswith("data:"):
                continue
            body = line[len("data:") :].strip()
            out.append(None if body == "[DONE]" else json.loads(body))
    return out


class _DummyEndpoint(EndpointWithHttpRequestI):
    """Minimal concrete endpoint to host the executor."""

    def __init__(self, method: str = "POST"):
        super().__init__(ep_name="mock_ep", api_types=["openai"], method=method)

    def prepare_payload(self, params):
        return params


class TestEndpointDescriptors:
    def test_the_paths_are_the_openai_ones(self):
        api_type = MockApiType()
        assert api_type.chat_ep() == "v1/chat/completions"
        assert api_type.completions_ep() == "v1/chat/completions"
        assert api_type.responses_ep() == "v1/responses"
        assert api_type.embeddings_ep() == "v1/embeddings"

    def test_the_endpoint_name_is_resolved_like_any_other(self):
        dispatcher = ApiTypesDispatcher
        assert (
            dispatcher.get_proper_endpoint(
                api_type=MOCK_API_TYPE, endpoint_url="/v1/chat/completions"
            )
            == "v1/chat/completions"
        )
        assert (
            dispatcher.get_proper_endpoint(
                api_type=MOCK_API_TYPE, endpoint_url="/v1/embeddings"
            )
            == "v1/embeddings"
        )

    def test_it_answers_locally(self):
        assert MockApiType().answers_locally() is True
        assert ApiTypesDispatcher.answers_locally(MOCK_API_TYPE) is True

    def test_headers_of_a_call_that_is_never_made(self):
        headers = MockApiType().request_headers(_provider())
        assert headers["Content-Type"] == "application/json"
        assert headers["Authorization"] == "Bearer mock"

    def test_a_declared_token_is_used(self):
        headers = MockApiType().request_headers(_provider(api_token="sekret"))
        assert headers["Authorization"] == "Bearer sekret"

    def test_there_is_no_host_to_ping(self):
        assert MockApiType().ping_path(_provider()) is None
        assert ApiTypesDispatcher.ping_path(MOCK_API_TYPE, _provider()) is None

    def test_messages_are_normalised_by_the_router(self):
        assert MockApiType().owns_message_normalization() is False

    def test_the_body_hook_is_the_openai_one(self):
        payload = MockApiType().request_body({"messages": []}, _provider())
        assert payload["model"] == "mock/echo"


class TestMockOptions:
    def test_a_dict_provider(self):
        provider = _provider(provider_options={"mock": {"chunks": 7}})
        assert mock_options(provider) == {"chunks": 7}

    def test_an_object_provider(self):
        provider = SimpleNamespace(
            api_type=MOCK_API_TYPE, provider_options={"mock": {"reply": "hi"}}
        )
        assert mock_options(provider) == {"reply": "hi"}

    @pytest.mark.parametrize(
        "provider_options",
        [None, {}, {"mock": None}, {"mock": "echo"}, {"other": {}}],
    )
    def test_nothing_declared(self, provider_options):
        assert mock_options(_provider(provider_options=provider_options)) == {}

    def test_a_provider_without_the_field(self):
        assert mock_options(SimpleNamespace(api_type=MOCK_API_TYPE)) == {}

    def test_the_callers_block_is_not_handed_out(self):
        block = {"chunks": 2}
        provider = _provider(provider_options={"mock": block})
        assert mock_options(provider) is not block


class TestPromptAndReply:
    @pytest.mark.parametrize(
        ("params", "prompt_str", "expected"),
        [
            (
                {"messages": [{"role": "user", "content": "first"}]},
                None,
                "first",
            ),
            (
                {
                    "messages": [
                        {"role": "system", "content": "be nice"},
                        {"role": "user", "content": "asked"},
                        {"role": "assistant", "content": "answered"},
                        {"role": "user", "content": "asked again"},
                    ]
                },
                None,
                "asked again",
            ),
            (
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "a picture"},
                                {"type": "image_url"},
                            ],
                        }
                    ]
                },
                None,
                "a picture",
            ),
            ({}, "resolved prompt", "resolved prompt"),
            ({"prompt": "  bare prompt "}, None, "  bare prompt "),
            ({"messages": [{"role": "user", "content": ""}]}, None, ""),
            (None, None, ""),
            ({"messages": "nonsense"}, None, ""),
        ],
    )
    def test_prompt_text(self, params, prompt_str, expected):
        assert prompt_text(params, prompt_str) == expected

    def test_the_prompt_is_echoed_by_default(self):
        params = {"messages": [{"role": "user", "content": "hello there"}]}
        assert reply_text(params) == "hello there"

    def test_a_declared_reply_wins(self):
        params = {"messages": [{"role": "user", "content": "hello there"}]}
        assert reply_text(params, options={"reply": "the answer"}) == "the answer"

    def test_an_empty_declared_reply_falls_back_to_the_echo(self):
        params = {"messages": [{"role": "user", "content": "hello"}]}
        assert reply_text(params, options={"reply": ""}) == "hello"

    def test_nothing_to_echo(self):
        assert reply_text({}) == FALLBACK_REPLY

    def test_the_estimate_moves_with_the_text(self):
        assert estimate_tokens("") == 1
        assert estimate_tokens("abcd") == 1
        assert estimate_tokens("abcde") == 2
        assert estimate_tokens("x" * 400) == 100

    def test_a_split_keeps_the_text(self):
        """The pieces concatenate back to the reply, spaces included."""
        text = "one two three four five six seven eight"
        assert "".join(split_reply(text, 3)) == text
        assert "".join(split_reply(text)) == text

    def test_a_split_honours_the_declared_count(self):
        pieces = split_reply("a b c d e f g h i j", 5)
        assert len(pieces) == 5
        assert "".join(pieces).replace(" ", "") == "abcdefghij"

    @pytest.mark.parametrize("chunks", [None, 0, -3, "nonsense", 1, 10_000])
    def test_a_split_survives_a_bad_count(self, chunks):
        pieces = split_reply("one two three", chunks)
        assert pieces
        assert "".join(pieces) == "one two three"

    def test_a_split_of_nothing(self):
        assert split_reply("") == [""]

    def test_the_default_split_count(self):
        assert len(split_reply(" ".join(["word"] * 40))) == DEFAULT_CHUNKS


class TestEmbeddingVector:
    def test_it_is_deterministic(self):
        assert embedding_vector("hello") == embedding_vector("hello")

    def test_a_different_text_differs(self):
        assert embedding_vector("hello") != embedding_vector("world")

    def test_the_default_length(self):
        assert len(embedding_vector("hello")) == DEFAULT_EMBEDDING_DIMENSIONS

    def test_the_declared_length(self):
        assert len(embedding_vector("hello", 128)) == 128

    def test_it_has_unit_length(self):
        vector = embedding_vector("hello", 32)
        assert math.isclose(
            sum(value * value for value in vector), 1.0, rel_tol=1e-3
        )

    @pytest.mark.parametrize("dimensions", [None, 0, -1, "nonsense"])
    def test_a_bad_length_falls_back(self, dimensions):
        assert len(embedding_vector("hello", dimensions)) == (
            DEFAULT_EMBEDDING_DIMENSIONS
        )

    def test_the_empty_text_is_still_a_vector(self):
        assert len(embedding_vector("")) == DEFAULT_EMBEDDING_DIMENSIONS


class TestRespond:
    def test_a_completion(self):
        body = MockApiType().respond(
            _provider(), {"messages": [{"role": "user", "content": "hello"}]}
        )
        assert body["object"] == "chat.completion"
        assert body["model"] == "mock/echo"
        assert body["system_fingerprint"] == SYSTEM_FINGERPRINT
        assert body["id"].startswith("chatcmpl-")
        assert body["choices"][0]["message"] == {
            "role": "assistant",
            "content": "hello",
        }
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["usage"]["prompt_tokens"] == estimate_tokens("hello")
        assert body["usage"]["completion_tokens"] == estimate_tokens("hello")
        assert body["usage"]["total_tokens"] == 2 * body["usage"]["prompt_tokens"]

    def test_the_model_falls_back_to_the_logical_name(self):
        body = MockApiType().respond(
            _provider(model_path=""),
            {"messages": [{"role": "user", "content": "x"}]},
        )
        assert body["model"] == "mock/echo"

    def test_the_declared_counts_are_used_verbatim(self):
        body = MockApiType().respond(
            _provider(
                provider_options={
                    "mock": {"prompt_tokens": 100, "completion_tokens": 7}
                }
            ),
            {"messages": [{"role": "user", "content": "hello"}]},
        )
        assert body["usage"] == {
            "prompt_tokens": 100,
            "completion_tokens": 7,
            "total_tokens": 107,
        }

    def test_a_declared_count_may_be_a_string(self):
        body = MockApiType().respond(
            _provider(provider_options={"mock": {"completion_tokens": "12"}}),
            {"messages": [{"role": "user", "content": "hello"}]},
        )
        assert body["usage"]["completion_tokens"] == 12

    def test_a_negative_count_is_ignored(self):
        body = MockApiType().respond(
            _provider(provider_options={"mock": {"completion_tokens": -5}}),
            {"messages": [{"role": "user", "content": "hello"}]},
        )
        assert body["usage"]["completion_tokens"] == estimate_tokens("hello")

    def test_the_resolved_prompt_is_counted_as_the_input(self):
        body = MockApiType().respond(
            _provider(), {"messages": []}, prompt_str="x" * 40
        )
        assert body["usage"]["prompt_tokens"] == 10

    def test_an_embedding(self):
        body = MockApiType().respond(
            _provider(
                is_embedding=True, provider_options={"mock": {"dimensions": 8}}
            ),
            {"messages": [{"role": "user", "content": "hello"}]},
        )
        assert body["object"] == "list"
        assert body["id"].startswith("emb-")
        assert body["data"][0]["object"] == "embedding"
        assert body["data"][0]["index"] == 0
        assert len(body["data"][0]["embedding"]) == 8
        assert body["usage"]["completion_tokens"] == 0

    def test_an_embedding_of_a_config_mapping_provider(self):
        body = MockApiType().respond(
            {"id": "m", "name": "mock/embed", "is_embedding": True},
            {"input": "hello"},
        )
        assert len(body["data"][0]["embedding"]) == DEFAULT_EMBEDDING_DIMENSIONS


class TestStreamFrames:
    @staticmethod
    def _stream(**overrides):
        provider = _provider(**overrides)
        return MockApiType().respond(
            provider,
            {
                "messages": [{"role": "user", "content": "the question"}],
                "stream": True,
            },
            stream=True,
        )

    def test_the_deltas_are_the_reply(self):
        frames = _decode(self._stream())
        content = "".join(
            choice["delta"].get("content", "")
            for frame in frames
            if frame
            for choice in frame["choices"]
        )
        assert content == "the question"

    def test_the_first_delta_carries_the_role(self):
        frames = _decode(self._stream())
        first = next(
            frame
            for frame in frames
            if frame and frame["choices"] and "delta" in frame["choices"][0]
        )
        delta = first["choices"][0]["delta"]
        assert delta["role"] == "assistant"
        assert "the question".startswith(delta["content"])

    def test_the_finish_frame_then_the_usage_frame_then_done(self):
        frames = _decode(self._stream())
        assert frames[-1] is None  # data: [DONE]
        usage_frame = frames[-2]
        assert usage_frame["choices"] == []
        assert usage_frame["usage"]["prompt_tokens"] > 0
        assert usage_frame["object"] == "chat.completion.chunk"
        stop_frame = frames[-3]
        assert stop_frame["choices"][0]["delta"] == {}
        assert stop_frame["choices"][0]["finish_reason"] == "stop"

    def test_every_frame_is_an_openai_chunk(self):
        frames = _decode(self._stream())
        for frame in frames:
            if frame is None:
                continue
            assert frame["object"] == "chat.completion.chunk"
            assert frame["system_fingerprint"] == SYSTEM_FINGERPRINT

    def test_the_declared_chunk_count(self):
        frames = _decode(
            self._stream(
                provider_options={"mock": {"chunks": 3, "reply": "a b c d e"}}
            )
        )
        deltas = [
            frame
            for frame in frames
            if frame and frame["choices"] and frame["choices"][0]["delta"]
        ]
        assert len(deltas) == 3

    def test_the_declared_usage(self):
        frames = _decode(
            self._stream(
                provider_options={
                    "mock": {"prompt_tokens": 5, "completion_tokens": 6}
                }
            )
        )
        usage = frames[-2]["usage"]
        assert usage == {
            "prompt_tokens": 5,
            "completion_tokens": 6,
            "total_tokens": 11,
        }

    def test_the_think_time_is_spread_over_the_frames(self, monkeypatch):
        slept = []
        monkeypatch.setattr(mock_ep.time, "sleep", slept.append)
        list(
            self._stream(
                provider_options={"mock": {"latency_ms": 1000, "chunks": 4}}
            )
        )
        assert slept, "the declared think time must be slept"
        assert all(value > 0 for value in slept)
        # One sleep per frame, and the total is what was declared.
        assert math.isclose(sum(slept), 1.0, rel_tol=1e-3)

    def test_the_think_time_is_capped(self, monkeypatch):
        slept = []
        monkeypatch.setattr(mock_ep.time, "sleep", slept.append)
        list(self._stream(provider_options={"mock": {"latency_ms": 10**9}}))
        assert math.isclose(sum(slept), MAX_LATENCY_MS / 1000.0, rel_tol=1e-3)

    @pytest.mark.parametrize("latency", [None, 0, -5, "nonsense", True])
    def test_a_bad_think_time_sleeps_nothing(self, monkeypatch, latency):
        slept = []
        monkeypatch.setattr(mock_ep.time, "sleep", slept.append)
        list(self._stream(provider_options={"mock": {"latency_ms": latency}}))
        assert slept == []

    def test_the_usage_frame_is_what_the_tap_reads(self):
        """
        The tap sniffs usage out of the raw bytes of a stream.

        A frame the tap cannot read would leave a mocked stream uncounted, so
        the last frame is fed to the real thing and the numbers are asked for.
        """
        from llm_router_api.core.usage_tap import UsageTap

        tap = UsageTap(reporter=mock.Mock(), api_type=MOCK_API_TYPE)
        for frame in self._stream():
            tap.feed(frame)
        tap.close()
        prompt, completion, _ = tap.totals
        assert prompt is not None and completion is not None


class TestDispatcher:
    def test_mock_is_a_known_api_type(self):
        assert MOCK_API_TYPE in API_TYPES

    def test_the_registry_resolves_it(self):
        assert ApiTypesDispatcher.answers_locally(MOCK_API_TYPE) is True

    def test_a_real_provider_does_not(self):
        assert ApiTypesDispatcher.answers_locally("openai") is False

    def test_an_unknown_type_is_not_local(self):
        assert ApiTypesDispatcher.answers_locally("nonsense") is False
        assert ApiTypesDispatcher.answers_locally("") is False

    def test_an_unknown_type_does_not_answer(self):
        assert ApiTypesDispatcher.respond("nonsense", _provider()) is None

    def test_the_case_and_the_whitespace_are_ignored(self):
        assert ApiTypesDispatcher.answers_locally("  Mock ") is True

    def test_a_type_that_answers_locally_but_does_not_override_respond(self):
        class _Half(MockApiType):
            def respond(self, provider, params=None, prompt_str=None, stream=False):
                return None

        with mock.patch.dict(
            ApiTypesDispatcher._REGISTRY, {"half": _Half}, clear=False
        ):
            assert ApiTypesDispatcher.answers_locally("half") is True
            assert ApiTypesDispatcher.respond("half", _provider()) is None


class TestExecutor:
    def _executor(self):
        endpoint = _DummyEndpoint()
        return endpoint, HttpRequestExecutor(endpoint)

    @staticmethod
    def _stream_of(provider: ApiModel):
        _, executor = TestExecutor()._executor()
        return executor.stream_response(
            ep_url="v1/chat/completions",
            params={"messages": [{"role": "user", "content": "hello"}]},
            api_model_provider=provider,
        )

    def test_no_url_is_built_and_no_socket_is_opened(self, monkeypatch):
        _, executor = self._executor()

        def _explode(*args, **kwargs):
            raise AssertionError("a provider with no host has no URL to build")

        monkeypatch.setattr(HttpRequestExecutor, "_prepare_full_url_ep", _explode)
        body = executor.call_http_request(
            ep_url="v1/chat/completions",
            params={"messages": [{"role": "user", "content": "hello"}]},
            api_model_provider=_api_model(),
        )
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["content"] == "hello"

    def test_a_get_endpoint_answers_the_same(self, monkeypatch):
        endpoint = _DummyEndpoint(method="GET")
        executor = HttpRequestExecutor(endpoint)
        monkeypatch.setattr(
            HttpRequestExecutor, "_prepare_full_url_ep", lambda **kwargs: ""
        )
        body = executor.call_http_request(
            ep_url="/v1/chat/completions",
            params={"messages": [{"role": "user", "content": "hello"}]},
            api_model_provider=_api_model(),
        )
        assert body["choices"][0]["message"]["content"] == "hello"

    def test_a_real_provider_still_goes_through_the_url(self, monkeypatch):
        """The short-circuit is the mock's, not the executor's."""
        _, executor = self._executor()
        built = []
        monkeypatch.setattr(
            HttpRequestExecutor,
            "_prepare_full_url_ep",
            lambda *args, **kwargs: built.append(kwargs.get("ep_url"))
            or "http://h/v1",
        )
        monkeypatch.setattr(
            HttpRequestExecutor,
            "_call_post_with_payload",
            lambda *args, **kwargs: {"ok": True},
        )
        executor.call_http_request(
            ep_url="v1/chat/completions",
            params={"messages": []},
            api_model_provider=_api_model(api_type="openai"),
        )
        assert built == ["v1/chat/completions"]

    def test_a_stream_is_frames(self):
        _, executor = self._executor()
        frames = _decode(self._stream_of(_api_model()))
        assert frames[-1] is None
        assert frames[-2]["choices"] == []

    def test_the_stream_is_fed_to_the_usage_tap(self, monkeypatch):
        from llm_router_api.core.usage_tap import UsageTap

        fed = []
        closed = []

        class _Tap:
            def feed(self, chunk):
                fed.append(chunk)

            def close(self):
                closed.append(True)

        monkeypatch.setattr(
            UsageTap,
            "build",
            lambda endpoint, provider: _Tap(),
        )
        stream = self._stream_of(_api_model())
        assert closed == []  # built lazily, closed only when consumed
        list(stream)
        assert fed, "every frame is fed to the tap"
        assert closed == [True]

    def test_an_abandoned_stream_still_closes_the_tap(self, monkeypatch):
        from llm_router_api.core.usage_tap import UsageTap

        closed = []

        class _Tap:
            def feed(self, chunk):
                pass

            def close(self):
                closed.append(True)

        monkeypatch.setattr(UsageTap, "build", lambda endpoint, provider: _Tap())
        stream = self._stream_of(_api_model())
        next(stream)
        stream.close()
        assert closed == [True]

    def test_no_tap_is_needed(self, monkeypatch):
        from llm_router_api.core.usage_tap import UsageTap

        monkeypatch.setattr(UsageTap, "build", lambda endpoint, provider: None)
        frames = _decode(self._stream_of(_api_model()))
        assert frames[-1] is None

    def test_a_forced_text_is_fabricated_whatever_the_provider(self, monkeypatch):
        """
        A guardrail‑blocked stream is built by the router, not by a provider,
        so the local short‑circuit must not swallow it.
        """
        _, executor = self._executor()
        called = []
        monkeypatch.setattr(
            executor.stream_handler,
            "stream_openai",
            lambda **kwargs: called.append(kwargs) or iter([b"data: x\n\n"]),
        )
        stream = executor.stream_response(
            ep_url="v1/chat/completions",
            params={"messages": []},
            api_model_provider=_api_model(),
            stream_type=StreamConversion.OPENAI,
            force_text="blocked",
        )
        assert list(stream) == [b"data: x\n\n"]
        assert called and called[0]["force_text"] == "blocked"


class TestProviderEndToEnd:
    """
    One request through the real Flask app and the real config.

    Everything above stubs the executor or the api type; this proves the seam
    they sit in — endpoint → load balancing → executor → mock — and that the
    ledger the usage ends up in is the one ``/api/usage`` reads.
    """

    @pytest.fixture(scope="module")
    def app(self):
        from pathlib import Path

        from llm_router_api.core.engine import FlaskEngine

        engine = FlaskEngine(
            prompts_dir="resources/prompts",
            models_config_path=str(
                Path(__file__).resolve().parents[2]
                / "resources"
                / "configs"
                / "models-config.json"
            ),
        )
        return engine.prepare_flask_app()

    @pytest.fixture()
    def client(self, app):
        return app.test_client()

    def test_a_chat_completion_is_answered(self, client):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "mock/echo",
                "messages": [{"role": "user", "content": "hello mock"}],
            },
        )
        assert response.status_code == 200
        body = response.get_json()
        assert body["object"] == "chat.completion"
        assert body["model"] == "mock/echo"
        assert body["choices"][0]["message"]["content"] == "hello mock"
        assert body["usage"]["total_tokens"] > 0

    def test_a_streamed_completion_is_answered(self, client):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "mock/echo-slow",
                "messages": [{"role": "user", "content": "say something"}],
                "stream": True,
            },
        )
        assert response.status_code == 200
        text = response.get_data(as_text=True)
        assert text.startswith("data: {")
        assert text.rstrip().endswith("data: [DONE]")
        deltas = [
            frame["choices"][0]["delta"].get("content", "")
            for frame in (
                json.loads(line[len("data:") :])
                for line in text.split("\n")
                if line.startswith("data: {")
            )
            if frame["choices"]
        ]
        assert "".join(deltas) == "The router answered this one itself."

    def test_an_embedding_is_answered(self, client):
        response = client.post(
            "/v1/embeddings", json={"model": "mock/embed", "input": "hello"}
        )
        assert response.status_code == 200
        body = response.get_json()
        assert body["data"][0]["object"] == "embedding"
        assert len(body["data"][0]["embedding"]) == 32

    def test_the_answer_lands_in_the_ledger(self, client):
        client.post(
            "/v1/chat/completions",
            json={
                "model": "mock/echo",
                "messages": [{"role": "user", "content": "count me"}],
            },
        )
        usage = client.get("/api/usage").get_json()
        models = {row["model"]: row for row in usage["body"]["by_model"]}
        assert any(name.startswith("mock_echo") for name in models)
        row = next(
            row for name, row in models.items() if name.startswith("mock_echo")
        )
        assert row["requests"] >= 1
        assert row["input_tokens"] > 0
