"""
Unit tests for the Google Vertex AI (Gemini) provider type and converters
(``llm_router_api.core.api_types.vertex_ai``).

Covered: resource path building (project/region/api_version variants),
request headers (api_token / api_key / ADC), OpenAI→Gemini payload
translation (roles, tool results, multimodal parts, sampling params,
tools, provider options), embeddings translation, Gemini→OpenAI
response / stream‑chunk / embedding conversion, and the request‑adapter
hook wiring through :class:`ApiTypesDispatcher`.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

import pytest  # noqa: E402

from llm_router_api.core.api_types.dispatcher import (  # noqa: E402
    ApiTypesDispatcher,
)
from llm_router_api.core.api_types.auth.google import (  # noqa: E402
    GoogleAccessTokenProvider,
)
from llm_router_api.core.api_types.vertex_ai import (  # noqa: E402
    VertexAiConverters,
    VertexAiType,
)


def _provider(**overrides):
    base = {
        "id": "vertex-1",
        "name": "google/gemini-2.5-flash",
        "model_path": "gemini-2.5-flash",
        "api_host": "https://europe-central2-aiplatform.googleapis.com",
        "api_type": "vertex_ai",
        "api_token": "",
        "provider_options": {"project": "my-proj", "region": "europe-central2"},
    }
    base.update(overrides)
    return SimpleNamespace(**base)


#: A minimal OpenAI tool declaration, for tests that exercise function calling.
_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def _naive_utc_future(seconds):
    """
    A naive UTC datetime ``seconds`` ahead — the shape google-auth exposes.
    """
    import datetime as _datetime
    import time as _time

    return (
        _datetime.datetime.fromtimestamp(
            _time.time() + seconds, tz=_datetime.timezone.utc
        )
        .replace(tzinfo=None)
        .replace(microsecond=0)
    )


def _patch_google_auth(monkeypatch, build_credentials):
    """
    Make the token provider runnable without ``google-auth`` installed.
    """
    import llm_router_api.core.api_types.auth.google as ga

    monkeypatch.setattr(ga, "_GOOGLE_AUTH_AVAILABLE", True)
    monkeypatch.setattr(ga, "Request", lambda: None)
    monkeypatch.setattr(
        ga.GoogleAccessTokenProvider, "_build_credentials", build_credentials
    )
    ga.GoogleAccessTokenProvider.clear_cache()
    return ga


# ---------------------------------------------------------------------------
# Endpoint paths
# ---------------------------------------------------------------------------
class TestVertexEndpoints:
    def test_operations(self):
        api = VertexAiType()
        assert api.chat_ep() == ":generateContent"
        assert api.completions_ep() == ":generateContent"
        assert api.responses_ep() == ":generateContent"
        assert api.embeddings_ep() == ":batchEmbedContents"

    def test_chat_path_with_project_and_region(self):
        path = ApiTypesDispatcher.get_proper_endpoint(
            "vertex_ai", "v1/chat/completions", provider=_provider()
        )
        assert path == (
            "/v1/projects/my-proj/locations/europe-central2"
            "/publishers/google/models/gemini-2.5-flash:generateContent"
        )

    def test_stream_path_uses_stream_operation(self):
        path = ApiTypesDispatcher.get_proper_endpoint(
            "vertex_ai",
            "v1/chat/completions",
            provider=_provider(),
            stream=True,
        )
        assert path.endswith(
            "/publishers/google/models/gemini-2.5-flash"
            ":streamGenerateContent?alt=sse"
        )

    def test_embeddings_path(self):
        path = ApiTypesDispatcher.get_proper_endpoint(
            "vertex_ai", "v1/embeddings", provider=_provider()
        )
        assert path.endswith(
            "/publishers/google/models/gemini-2.5-flash:batchEmbedContents"
        )

    def test_api_host_already_carrying_project_prefix(self):
        provider = _provider(
            api_host=(
                "https://us-central1-aiplatform.googleapis.com"
                "/v1/projects/p2/locations/us-central1"
            ),
            provider_options={"project": "p2", "region": "us-central1"},
        )
        path = ApiTypesDispatcher.get_proper_endpoint(
            "vertex_ai", "v1/chat/completions", provider=provider
        )
        # the projects/locations prefix already lives in api_host, so the
        # returned path is the model resource only (no duplication).
        assert path == ("/publishers/google/models/gemini-2.5-flash:generateContent")
        assert "/projects/" not in path

    def test_custom_api_version_and_publisher(self):
        provider = _provider(
            provider_options={
                "project": "p3",
                "region": "europe-west1",
                "api_version": "v1beta",
                "publisher": "amazon",
            }
        )
        path = ApiTypesDispatcher.get_proper_endpoint(
            "vertex_ai", "v1/chat/completions", provider=provider
        )
        assert path.startswith("/v1beta/projects/p3/locations/europe-west1/")
        assert "/publishers/amazon/models/" in path

    def test_model_path_as_full_resource(self):
        provider = _provider(model_path="publishers/google/models/gemini-2.5-flash")
        path = ApiTypesDispatcher.get_proper_endpoint(
            "vertex_ai", "v1/chat/completions", provider=provider
        )
        assert path.endswith(
            "/publishers/google/models/gemini-2.5-flash:generateContent"
        )
        assert "models/gemini-2.5-flash/publishers" not in path

    def test_ping_path_is_resource_only(self):
        path = ApiTypesDispatcher.ping_path("vertex_ai", _provider().__dict__)
        assert path == (
            "/v1/projects/my-proj/locations/europe-central2"
            "/publishers/google/models/gemini-2.5-flash"
        )

    def test_owns_message_normalization(self):
        assert VertexAiType().owns_message_normalization() is True
        assert ApiTypesDispatcher.owns_message_normalization("vertex_ai")
        assert not ApiTypesDispatcher.owns_message_normalization("openai")
        assert not ApiTypesDispatcher.owns_message_normalization("unknown")


# ---------------------------------------------------------------------------
# Request headers
# ---------------------------------------------------------------------------
class TestVertexHeaders:
    def test_api_token_bearer_wins(self):
        headers = ApiTypesDispatcher.request_headers(
            "vertex_ai", _provider(api_token="ya29.x")
        )
        assert headers["Authorization"] == "Bearer ya29.x"
        assert "x-goog-api-key" not in headers

    def test_api_key_header(self):
        headers = ApiTypesDispatcher.request_headers(
            "vertex_ai",
            _provider(
                api_token="",
                provider_options={"project": "p", "region": "r", "api_key": "AIzaX"},
            ),
        )
        assert headers["x-goog-api-key"] == "AIzaX"
        assert "Authorization" not in headers

    def test_adc_token_used_when_no_token(self):
        with mock.patch.object(
            GoogleAccessTokenProvider, "get_token", return_value="adc-token"
        ) as fake:
            headers = ApiTypesDispatcher.request_headers(
                "vertex_ai",
                _provider(provider_options={"project": "p", "region": "r"}),
            )
        assert headers["Authorization"] == "Bearer adc-token"
        fake.assert_called_once_with({"project": "p", "region": "r"})

    def test_adc_failure_surfaces_as_runtime_error(self):
        with mock.patch.object(
            GoogleAccessTokenProvider,
            "get_token",
            side_effect=RuntimeError("google-auth is not installed"),
        ):
            with pytest.raises(RuntimeError, match="google-auth"):
                ApiTypesDispatcher.request_headers("vertex_ai", _provider())

    def test_on_response_status_evicts_adc_token_on_401(self):
        provider = _provider(provider_options={"project": "p", "region": "r"})
        with mock.patch.object(
            GoogleAccessTokenProvider, "invalidate"
        ) as invalidate:
            ApiTypesDispatcher.on_response_status("vertex_ai", provider, 401)
        invalidate.assert_called_once_with({"project": "p", "region": "r"})

    def test_on_response_status_leaves_operator_credentials_alone(self):
        cases = [
            # api_token / api_key are operator-managed: nothing to evict.
            _provider(api_token="ya29.x"),
            _provider(provider_options={"project": "p", "api_key": "AIzaX"}),
            # Not an authentication failure.
            _provider(),
        ]
        with mock.patch.object(
            GoogleAccessTokenProvider, "invalidate"
        ) as invalidate:
            ApiTypesDispatcher.on_response_status("vertex_ai", cases[0], 401)
            ApiTypesDispatcher.on_response_status("vertex_ai", cases[1], 403)
            ApiTypesDispatcher.on_response_status("vertex_ai", cases[2], 200)
        invalidate.assert_not_called()

    def test_on_response_status_unknown_api_type_is_tolerated(self):
        # Advisory bookkeeping must never break the response path.
        ApiTypesDispatcher.on_response_status("nope", _provider(), 500)


# ---------------------------------------------------------------------------
# Google access token provider (without google-auth installed / mocked)
# ---------------------------------------------------------------------------
class TestGoogleAccessTokenProvider:
    def test_missing_dependency_raises_install_hint(self, monkeypatch):
        import llm_router_api.core.api_types.auth.google as ga

        monkeypatch.setattr(ga, "_GOOGLE_AUTH_AVAILABLE", False)
        with pytest.raises(RuntimeError, match="radlab-llm-router\\[google\\]"):
            GoogleAccessTokenProvider.get_token()

    def test_token_cached_until_refresh_skew(self, monkeypatch):
        import llm_router_api.core.api_types.auth.google as ga

        monkeypatch.setattr(ga, "_GOOGLE_AUTH_AVAILABLE", True)
        GoogleAccessTokenProvider.clear_cache()

        calls = {"n": 0}

        def _fake_build(scopes, credentials_file):
            calls["n"] += 1

            class _Creds:
                token = "tok-1"
                # google-auth exposes ``expiry`` as a **naive UTC** datetime —
                # a naive local one would make this test timezone-dependent.
                expiry = _naive_utc_future(3600)

                def refresh(self, request):
                    return None

            return _Creds()

        monkeypatch.setattr(ga, "Request", lambda: None)
        with mock.patch.object(
            ga.GoogleAccessTokenProvider, "_build_credentials", _fake_build
        ):
            first = GoogleAccessTokenProvider.get_token({"project": "p"})
            second = GoogleAccessTokenProvider.get_token({"project": "p"})
        assert first == second == "tok-1"
        assert calls["n"] == 1
        GoogleAccessTokenProvider.clear_cache()

    def test_naive_expiry_is_treated_as_utc(self):
        # ``expiry.timestamp()`` reads a naive datetime as *local* time, which
        # shifted the cached token lifetime by the machine's UTC offset: tokens
        # refreshed on every request east of UTC and served expired west of it.
        import calendar
        import datetime as _datetime

        expiry = _datetime.datetime(2030, 1, 1, 12, 0, 0)
        assert GoogleAccessTokenProvider._to_epoch(expiry) == float(
            calendar.timegm(expiry.timetuple())
        )

    def test_aware_expiry_keeps_its_own_instant(self):
        import datetime as _datetime

        expiry = _datetime.datetime(
            2030, 1, 1, 12, 0, 0, tzinfo=_datetime.timezone.utc
        )
        assert GoogleAccessTokenProvider._to_epoch(expiry) == expiry.timestamp()

    def test_numeric_expiry_accepted_and_unparseable_ignored(self):
        assert GoogleAccessTokenProvider._to_epoch(1234.5) == 1234.5
        assert GoogleAccessTokenProvider._to_epoch(1234) == 1234.0
        assert GoogleAccessTokenProvider._to_epoch(None) is None
        assert GoogleAccessTokenProvider._to_epoch("later") is None

    def test_expiry_inside_skew_forces_refresh(self, monkeypatch):
        calls = {"n": 0}

        def _build(scopes, credentials_file):
            calls["n"] += 1

            class _Creds:
                token = "tok-2"
                expiry = _naive_utc_future(60)  # inside the 120s skew

                def refresh(self, request):
                    return None

            return _Creds()

        ga = _patch_google_auth(monkeypatch, _build)
        monkeypatch.setattr(ga, "TOKEN_REFRESH_SKEW_SECONDS", 120)
        assert GoogleAccessTokenProvider.get_token({"project": "p"}) == "tok-2"
        assert GoogleAccessTokenProvider.get_token({"project": "p"}) == "tok-2"
        assert calls["n"] == 2

    def test_concurrent_refresh_happens_once(self, monkeypatch):
        # A cold cache must mint one token for a burst of concurrent requests,
        # not one per request (the refresh used to run outside any lock).
        import threading
        import time as _time

        state = {"n": 0}
        guard = threading.Lock()

        def _build(scopes, credentials_file):
            with guard:
                state["n"] += 1
            _time.sleep(0.05)

            class _Creds:
                token = "tok-3"
                expiry = _naive_utc_future(3600)

                def refresh(self, request):
                    return None

            return _Creds()

        _patch_google_auth(monkeypatch, _build)

        tokens = []
        errors = []

        def _worker():
            try:
                tokens.append(GoogleAccessTokenProvider.get_token({"project": "p"}))
            except Exception as exc:  # pragma: no cover - guards the assertion
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert not errors
        assert state["n"] == 1
        assert tokens == ["tok-3"] * 8

    def test_invalidate_forces_a_new_refresh(self, monkeypatch):
        state = {"n": 0}

        def _build(scopes, credentials_file):
            state["n"] += 1

            class _Creds:
                token = "tok-4"
                expiry = _naive_utc_future(3600)

                def refresh(self, request):
                    return None

            return _Creds()

        _patch_google_auth(monkeypatch, _build)
        options = {"project": "p", "region": "r"}

        GoogleAccessTokenProvider.get_token(options)
        GoogleAccessTokenProvider.get_token(options)
        assert state["n"] == 1

        GoogleAccessTokenProvider.invalidate(options)
        GoogleAccessTokenProvider.get_token(options)
        assert state["n"] == 2

    def test_invalidate_only_touches_its_own_credential(self, monkeypatch):
        state = {"n": 0}

        def _build(scopes, credentials_file):
            state["n"] += 1

            class _Creds:
                token = f"tok-{state['n']}"
                expiry = _naive_utc_future(3600)

                def refresh(self, request):
                    return None

            return _Creds()

        _patch_google_auth(monkeypatch, _build)
        first_opts = {"credentials_file": "/x/a.json"}
        second_opts = {"credentials_file": "/x/b.json"}

        assert GoogleAccessTokenProvider.get_token(first_opts) == "tok-1"
        assert GoogleAccessTokenProvider.get_token(second_opts) == "tok-2"

        GoogleAccessTokenProvider.invalidate(first_opts)
        assert GoogleAccessTokenProvider.get_token(second_opts) == "tok-2"
        assert state["n"] == 2


# ---------------------------------------------------------------------------
# OpenAI → Gemini request payload
# ---------------------------------------------------------------------------
class TestVertexPayloadConverter:
    def _convert(self, params, provider=None):
        return ApiTypesDispatcher.request_body(
            "vertex_ai", params, provider or _provider(), None
        )

    def test_system_user_assistant_roles(self):
        body = self._convert(
            {
                "model": "m",
                "messages": [
                    {"role": "system", "content": "be terse"},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                ],
            }
        )
        assert body["systemInstruction"] == {"parts": [{"text": "be terse"}]}
        assert [c["role"] for c in body["contents"]] == ["user", "model"]
        assert body["contents"][0]["parts"] == [{"text": "hi"}]
        # no OpenAI‑specific keys leak into the body
        assert "model" not in body
        assert "messages" not in body
        assert "stream" not in body

    def test_consecutive_same_role_turns_merged(self):
        body = self._convert(
            {
                "messages": [
                    {"role": "user", "content": "a"},
                    {"role": "tool", "name": "f", "content": "res"},
                ],
            }
        )
        assert [c["role"] for c in body["contents"]] == ["user"]
        parts = body["contents"][0]["parts"]
        assert parts[0] == {"text": "a"}
        assert parts[1]["functionResponse"]["name"] == "f"
        assert parts[1]["functionResponse"]["response"] == {"content": "res"}

    def test_multimodal_content_parts(self):
        body = self._convert(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,QUJD"},
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://x.test/pic.jpg"},
                            },
                            {"type": "video_url", "video_url": {"url": "x"}},
                        ],
                    }
                ],
            }
        )
        parts = body["contents"][0]["parts"]
        assert parts == [
            {"text": "describe"},
            {"inlineData": {"mimeType": "image/png", "data": "QUJD"}},
            {
                "fileData": {
                    "mimeType": "image/jpeg",
                    "fileUri": "https://x.test/pic.jpg",
                }
            },
        ]

    def test_generation_config_mapping(self):
        body = self._convert(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.2,
                "top_p": 0.9,
                "max_tokens": 512,
                "stop": "END",
                "response_format": {"type": "json_object"},
                "n": 3,
                "presence_penalty": 0.1,
                "seed": 7,
            }
        )
        assert body["generationConfig"] == {
            "temperature": 0.2,
            "topP": 0.9,
            "maxOutputTokens": 512,
            "stopSequences": ["END"],
            "responseMimeType": "application/json",
        }

    def test_max_tokens_zero_dropped(self):
        body = self._convert(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 0,
            }
        )
        assert "maxOutputTokens" not in body.get("generationConfig", {})

    def test_stop_string_wrapped_in_list(self):
        body = self._convert(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["a", "b"],
            }
        )
        assert body["generationConfig"]["stopSequences"] == ["a", "b"]

    def test_tools_and_tool_choice(self):
        body = self._convert(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "weather",
                            "description": "weather",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "n": {"type": "integer"},
                                },
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "tool_choice": "required",
            }
        )
        declarations = body["tools"][0]["functionDeclarations"]
        assert declarations[0]["name"] == "weather"
        assert declarations[0]["parameters"]["type"] == "OBJECT"
        assert (
            declarations[0]["parameters"]["properties"]["city"]["type"] == "STRING"
        )
        assert declarations[0]["parameters"]["required"] == ["city"]
        assert body["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}

    def test_tool_choice_named_function(self):
        body = self._convert(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "f"}}],
                "tool_choice": {"type": "function", "function": {"name": "f"}},
            }
        )
        assert body["toolConfig"] == {
            "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": ["f"],
            }
        }

    def test_provider_options_overrides(self):
        provider = _provider(
            provider_options={
                "project": "p",
                "region": "r",
                "generation_config": {"maxOutputTokens": 999},
                "safety_settings": [
                    {
                        "category": "HARM_CATEGORY_HARASSMENT",
                        "threshold": "BLOCK_LOW_AND_ABOVE",
                    }
                ],
            }
        )
        body = self._convert(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 512,
            },
            provider=provider,
        )
        assert body["generationConfig"]["maxOutputTokens"] == 999
        assert body["safetySettings"][0]["category"] == ("HARM_CATEGORY_HARASSMENT")

    def test_system_message_hook_prepended(self):
        body = VertexAiType().request_body(
            {"messages": [{"role": "user", "content": "hi"}]},
            _provider(),
            {"role": "system", "content": "SYS"},
        )
        assert body["systemInstruction"] == {"parts": [{"text": "SYS"}]}

    # -- function-calling round trip -------------------------------------

    @staticmethod
    def _tool_round_trip_history():
        # A verbatim OpenAI function-calling conversation: the assistant asks
        # for a call, the client answers through ``tool_call_id`` (no ``name``).
        return [
            {"role": "user", "content": "weather in Warsaw?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "WAW"}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "21C"},
        ]

    def test_assistant_tool_calls_become_function_calls(self):
        body = self._convert(
            {"messages": self._tool_round_trip_history(), "tools": [_TOOL]}
        )
        model_turn = body["contents"][1]
        assert model_turn["role"] == "model"
        assert model_turn["parts"] == [
            {
                "functionCall": {
                    "name": "get_weather",
                    "args": {"city": "WAW"},
                }
            }
        ]

    def test_tool_response_name_resolved_from_tool_call_id(self):
        body = self._convert(
            {"messages": self._tool_round_trip_history(), "tools": [_TOOL]}
        )
        response = body["contents"][2]["parts"][0]["functionResponse"]
        assert response["name"] == "get_weather"
        assert response["response"] == {"content": "21C"}

    def test_parallel_tool_calls_are_named_from_ids(self):
        body = self._convert(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "ok",
                        "tool_calls": [
                            {
                                "id": "a",
                                "function": {
                                    "name": "f1",
                                    "arguments": '{"x": 1}',
                                },
                            },
                            {
                                "id": "b",
                                "function": {
                                    "name": "f2",
                                    "arguments": "",
                                },
                            },
                        ],
                    },
                    {"role": "tool", "tool_call_id": "a", "content": "1"},
                    {"role": "tool", "tool_call_id": "b", "content": "2"},
                ],
                "tools": [_TOOL],
            }
        )
        assert body["contents"][0]["parts"][0] == {"text": "ok"}
        assert [
            part["functionCall"]["name"] for part in body["contents"][0]["parts"][1:]
        ] == ["f1", "f2"]
        # Both results land in one user turn, each named after its call.
        assert body["contents"][1]["role"] == "user"
        assert [
            part["functionResponse"]["name"] for part in body["contents"][1]["parts"]
        ] == ["f1", "f2"]

    def test_unknown_tool_call_id_is_dropped_not_named_tool(self):
        # A trimmed history: Gemini rejects a functionResponse whose name matches
        # no submitted functionCall, so a placeholder would 400 the request.
        body = self._convert(
            {"messages": [{"role": "tool", "tool_call_id": "gone", "content": "x"}]}
        )
        assert body["contents"] == []

    def test_malformed_arguments_degrade_to_empty_args(self):
        body = self._convert(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "a",
                                "function": {"name": "f", "arguments": "{not json"},
                            }
                        ],
                    }
                ]
            }
        )
        part = body["contents"][0]["parts"][0]
        assert part["functionCall"] == {"name": "f", "args": {}}

    def test_only_orphan_tool_messages_yield_empty_contents(self):
        assert self._convert({"messages": [{"role": "tool", "content": "x"}]}) == {
            "contents": []
        }

    def test_text_and_tool_call_in_one_assistant_turn(self):
        body = self._convert(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "let me check",
                        "tool_calls": [
                            {
                                "id": "a",
                                "function": {
                                    "name": "f",
                                    "arguments": '{"k": "v"}',
                                },
                            }
                        ],
                    }
                ]
            }
        )
        parts = body["contents"][0]["parts"]
        assert parts[0] == {"text": "let me check"}
        assert parts[1]["functionCall"]["name"] == "f"

    def test_non_list_tool_calls_are_ignored(self):
        # A malformed ``tool_calls`` value must not raise; the turn degrades to
        # the empty-text fallback an assistant message with no content had.
        body = self._convert(
            {
                "messages": [
                    {"role": "assistant", "content": None, "tool_calls": "nope"}
                ]
            }
        )
        assert body["contents"] == [{"role": "model", "parts": [{"text": ""}]}]

    def test_payload_reattaches_thought_signature(self):
        body = self._convert(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "a",
                                "function": {"name": "f", "arguments": "{}"},
                                "thought_signature": "SIG123",
                            }
                        ],
                    }
                ]
            }
        )
        part = body["contents"][0]["parts"][0]
        assert part["functionCall"] == {"name": "f", "args": {}}
        # Gemini carries the signature on the Part, next to functionCall.
        assert part["thoughtSignature"] == "SIG123"

    def test_no_signature_key_when_upstream_sent_none(self):
        body = self._convert(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "a",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        ],
                    }
                ]
            }
        )
        assert "thoughtSignature" not in body["contents"][0]["parts"][0]


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
class TestVertexEmbeddings:
    def test_single_string_input(self):
        body = ApiTypesDispatcher.request_body(
            "vertex_ai",
            {"model": "m", "input": "hello"},
            _provider(model_path="text-embedding-004"),
            None,
        )
        assert len(body["requests"]) == 1
        request = body["requests"][0]
        assert request["model"] == "publishers/google/models/text-embedding-004"
        assert request["content"] == {"parts": [{"text": "hello"}]}
        assert "outputDimensionality" not in request

    def test_list_input_with_dimensions(self):
        body = ApiTypesDispatcher.request_body(
            "vertex_ai",
            {"model": "m", "input": ["a", "b"], "dimensions": 768},
            _provider(),
            None,
        )
        assert len(body["requests"]) == 2
        assert body["requests"][0]["outputDimensionality"] == 768

    def test_response_converted_to_openai(self):
        response = {
            "embeddings": [{"values": [0.1, 0.2]}, {"values": [0.3]}],
            "usageMetadata": {"totalTokenCount": 4},
        }
        assert VertexAiConverters.is_gemini_embedding_response(response)
        out = VertexAiConverters.FromGemini.convert_embedding(response)
        assert out["object"] == "list"
        assert out["data"][0] == {
            "object": "embedding",
            "index": 0,
            "embedding": [0.1, 0.2],
        }
        assert out["usage"]["total_tokens"] == 4

    def test_ollama_shape_not_detected_as_gemini(self):
        assert not VertexAiConverters.is_gemini_embedding_response(
            {"embeddings": [[0.1], [0.2]], "model": "m"}
        )


# ---------------------------------------------------------------------------
# Gemini → OpenAI responses
# ---------------------------------------------------------------------------
def _candidate(parts, finish_reason=None):
    candidate = {
        "content": {"role": "model", "parts": parts},
        "index": 0,
    }
    if finish_reason:
        candidate["finishReason"] = finish_reason
    return candidate


class TestVertexResponseConverter:
    def test_text_response(self):
        response = {
            "candidates": [_candidate([{"text": "a"}, {"text": "b"}], "STOP")],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 2,
                "totalTokenCount": 7,
            },
            "modelVersion": "gemini-2.5-flash-001",
        }
        out = VertexAiConverters.FromGemini.convert_response(response)
        assert out["object"] == "chat.completion"
        assert out["model"] == "gemini-2.5-flash-001"
        message = out["choices"][0]["message"]
        assert message["content"] == "ab"
        assert message["role"] == "assistant"
        assert message["tool_calls"] == []
        assert out["choices"][0]["finish_reason"] == "stop"
        assert out["usage"]["prompt_tokens"] == 5
        assert out["usage"]["completion_tokens"] == 2
        assert out["usage"]["total_tokens"] == 7

    @pytest.mark.parametrize(
        "finish_reason,expected",
        [
            ("MAX_TOKENS", "length"),
            ("SAFETY", "content_filter"),
            ("RECITATION", "content_filter"),
            ("PROHIBITED_CONTENT", "content_filter"),
            ("BLOCKLIST", "content_filter"),
            ("SPII", "content_filter"),
            ("TOOL_CALL", "stop"),
        ],
    )
    def test_finish_reason_mapping(self, finish_reason, expected):
        response = {"candidates": [_candidate([{"text": "x"}], finish_reason)]}
        out = VertexAiConverters.FromGemini.convert_response(response)
        assert out["choices"][0]["finish_reason"] == expected

    def test_function_call_becomes_tool_call(self):
        response = {
            "candidates": [
                _candidate(
                    [
                        {
                            "functionCall": {
                                "name": "weather",
                                "args": {"city": "WAW"},
                            }
                        },
                    ],
                    "STOP",
                )
            ]
        }
        out = VertexAiConverters.FromGemini.convert_response(response)
        message = out["choices"][0]["message"]
        assert message["content"] == ""
        assert len(message["tool_calls"]) == 1
        tool_call = message["tool_calls"][0]
        assert tool_call["type"] == "function"
        assert tool_call["function"]["name"] == "weather"
        assert '"city": "WAW"' in tool_call["function"]["arguments"]
        # no internal helper keys leak
        assert "_index" not in tool_call

    def test_empty_candidates(self):
        out = VertexAiConverters.FromGemini.convert_response({})
        assert out["choices"][0]["message"]["content"] == ""
        assert out["choices"][0]["finish_reason"] == "stop"

    def test_finish_reason_is_tool_calls_for_a_function_call(self):
        out = VertexAiConverters.FromGemini.convert_response(
            {
                "candidates": [
                    _candidate(
                        [{"functionCall": {"name": "f", "args": {"a": 1}}}], "STOP"
                    )
                ]
            }
        )
        assert out["choices"][0]["finish_reason"] == "tool_calls"

    def test_unknown_finish_reason_falls_back_to_stop(self):
        out = VertexAiConverters.FromGemini.convert_response(
            {"candidates": [_candidate([{"text": "x"}], "MALFORMED_FUNCTION_CALL")]}
        )
        assert out["choices"][0]["finish_reason"] == "stop"

    def test_response_surfaces_thought_signature(self):
        out = VertexAiConverters.FromGemini.convert_response(
            {
                "candidates": [
                    _candidate(
                        [
                            {
                                "functionCall": {"name": "f", "args": {}},
                                "thoughtSignature": "SIG-ABC",
                            }
                        ],
                        "STOP",
                    )
                ]
            }
        )
        call = out["choices"][0]["message"]["tool_calls"][0]
        assert call["thought_signature"] == "SIG-ABC"
        assert "_index" not in call

    def test_is_gemini_chat_response_markers(self):
        assert VertexAiConverters.is_gemini_chat_response({"candidates": []})
        assert VertexAiConverters.is_gemini_chat_response({"usageMetadata": {}})
        assert not VertexAiConverters.is_gemini_chat_response({"choices": []})


# ---------------------------------------------------------------------------
# Gemini → OpenAI stream chunks
# ---------------------------------------------------------------------------
class TestVertexStreamChunkConverter:
    def test_first_chunk_carries_role(self):
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("m-1")
        chunk = VertexAiConverters.FromGemini.convert_stream_chunk(
            {"candidates": [_candidate([{"text": "Hel"}])]}, ctx
        )
        assert chunk["object"] == "chat.completion.chunk"
        assert chunk["id"].startswith("chatcmpl-vertex-")
        assert chunk["model"] == "m-1"
        delta = chunk["choices"][0]["delta"]
        assert delta["role"] == "assistant"
        assert delta["content"] == "Hel"
        assert chunk["choices"][0]["finish_reason"] is None

    def test_later_chunk_omits_role_and_picks_up_model_version(self):
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("m-1")
        ctx["started"] = True
        chunk = VertexAiConverters.FromGemini.convert_stream_chunk(
            {
                "candidates": [_candidate([{"text": "lo"}], "STOP")],
                "usageMetadata": {
                    "promptTokenCount": 1,
                    "candidatesTokenCount": 1,
                    "totalTokenCount": 2,
                },
                "modelVersion": "gemini-2.5-flash-001",
            },
            ctx,
        )
        delta = chunk["choices"][0]["delta"]
        assert "role" not in delta
        assert delta["content"] == "lo"
        assert chunk["choices"][0]["finish_reason"] == "stop"
        assert chunk["model"] == "gemini-2.5-flash-001"
        assert chunk["usage"]["total_tokens"] == 2

    def test_function_call_delta(self):
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("m-1")
        ctx["started"] = True
        chunk = VertexAiConverters.FromGemini.convert_stream_chunk(
            {
                "candidates": [
                    _candidate([{"functionCall": {"name": "f", "args": {}}}])
                ]
            },
            ctx,
        )
        tool_calls = chunk["choices"][0]["delta"]["tool_calls"]
        assert tool_calls[0]["function"]["name"] == "f"
        assert tool_calls[0]["id"] == "vertex_fc_0"

    def test_usage_only_chunk(self):
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("m-1")
        ctx["started"] = True
        chunk = VertexAiConverters.FromGemini.convert_stream_chunk(
            {"usageMetadata": {"promptTokenCount": 3}}, ctx
        )
        assert chunk["choices"][0]["delta"] == {}
        assert chunk["usage"]["prompt_tokens"] == 3

    def test_empty_chunk_returns_none(self):
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("m-1")
        assert VertexAiConverters.FromGemini.convert_stream_chunk({}, ctx) is None

    # -- tool calls in a stream ------------------------------------------

    @staticmethod
    def _fc_chunk(name, args=None):
        return {
            "candidates": [
                _candidate([{"functionCall": {"name": name, "args": args or {}}}])
            ]
        }

    def test_tool_call_indexes_are_unique_across_chunks(self):
        # Gemini sends each call in its own chunk; OpenAI clients accumulate
        # deltas by ``index``, so a per-chunk counter would merge them into one.
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("m-1")
        first = VertexAiConverters.FromGemini.convert_stream_chunk(
            self._fc_chunk("a"), ctx
        )
        second = VertexAiConverters.FromGemini.convert_stream_chunk(
            self._fc_chunk("b"), ctx
        )
        first_call = first["choices"][0]["delta"]["tool_calls"][0]
        second_call = second["choices"][0]["delta"]["tool_calls"][0]
        assert (first_call["index"], first_call["id"]) == (0, "vertex_fc_0")
        assert (second_call["index"], second_call["id"]) == (1, "vertex_fc_1")

    def test_parallel_function_calls_in_one_chunk_get_distinct_indexes(self):
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("m-1")
        chunk = {
            "candidates": [
                _candidate(
                    [
                        {"functionCall": {"name": "a", "args": {}}},
                        {"functionCall": {"name": "b", "args": {}}},
                    ]
                )
            ]
        }
        out = VertexAiConverters.FromGemini.convert_stream_chunk(chunk, ctx)
        tool_calls = out["choices"][0]["delta"]["tool_calls"]
        assert [call["index"] for call in tool_calls] == [0, 1]
        assert [call["id"] for call in tool_calls] == ["vertex_fc_0", "vertex_fc_1"]
        assert ctx["tool_seq"] == 2

    def test_stream_chunk_surfaces_thought_signature(self):
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("m-1")
        chunk = {
            "candidates": [
                _candidate(
                    [
                        {
                            "functionCall": {"name": "a", "args": {}},
                            "thoughtSignature": "SIG-XYZ",
                        }
                    ]
                )
            ]
        }
        out = VertexAiConverters.FromGemini.convert_stream_chunk(chunk, ctx)
        call = out["choices"][0]["delta"]["tool_calls"][0]
        assert call["thought_signature"] == "SIG-XYZ"

    @pytest.mark.parametrize(
        "reason",
        ["MALFORMED_FUNCTION_CALL", "OTHER", "UNEXPECTED_TOOL_CALL"],
    )
    def test_stream_unknown_finish_reason_is_not_null(self, reason):
        # A terminal chunk with a null finish_reason leaves clients waiting for
        # an end that never arrives.
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("m-1")
        ctx["started"] = True
        out = VertexAiConverters.FromGemini.convert_stream_chunk(
            {"candidates": [_candidate([], reason)]}, ctx
        )
        assert out["choices"][0]["finish_reason"] == "stop"

    def test_stream_finish_reason_is_tool_calls_after_a_function_call(self):
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("m-1")
        VertexAiConverters.FromGemini.convert_stream_chunk(self._fc_chunk("a"), ctx)
        out = VertexAiConverters.FromGemini.convert_stream_chunk(
            {"candidates": [_candidate([], "STOP")]}, ctx
        )
        assert out["choices"][0]["finish_reason"] == "tool_calls"

    def test_new_final_chunk_reuses_the_stream_envelope(self):
        ctx = VertexAiConverters.FromGemini.new_stream_ctx("gemini-2.5-flash")
        final = VertexAiConverters.FromGemini.new_final_chunk(ctx, "tool_calls")
        assert final["id"] == ctx["id"]
        assert final["created"] == ctx["created"]
        assert final["model"] == "gemini-2.5-flash"
        assert final["object"] == "chat.completion.chunk"
        assert final["choices"] == [
            {"index": 0, "delta": {}, "finish_reason": "tool_calls"}
        ]


# ----------------------------------------------------------------------
# Converter and adapter edges
# ----------------------------------------------------------------------
class TestVertexEdges:
    def test_embedding_body_edges(self):
        kind = VertexAiType()
        body = kind._build_embedding_body({"input": 7}, _provider())
        assert body["requests"][0]["content"]["parts"][0]["text"] == "7"
        body = kind._build_embedding_body(
            {"input": "x", "dimensions": "wide"}, _provider()
        )
        assert "outputDimensionality" not in body["requests"][0]

    def test_message_parts_edges(self):
        parts = VertexAiConverters._message_parts
        assert parts(None) == [{"text": ""}]
        assert parts(7) == [{"text": "7"}]
        assert parts(["a", 5, {"text": "b"}]) == [{"text": "a"}, {"text": "b"}]

    def test_schema_translation_edges(self):
        to_gemini = VertexAiConverters._openai_schema_to_gemini
        assert to_gemini("x") == {"type": "STRING"}
        assert to_gemini({"type": ["string", "null"]}) == {"type": "STRING"}
        assert to_gemini({"type": "array", "items": {"type": "string"}}) == {
            "type": "ARRAY",
            "items": {"type": "STRING"},
        }
        assert to_gemini({"type": "string", "enum": ["a", "b"]}) == {
            "type": "STRING",
            "enum": ["a", "b"],
        }

    def test_function_declarations_skip_junk(self):
        assert (
            VertexAiConverters._function_declarations(
                ["junk", {"type": "custom"}, {"function": {}}]
            )
            == []
        )

    def test_tool_config_edges(self):
        assert VertexAiConverters._tool_config("weird") is None
        assert VertexAiConverters._tool_config({"type": "other"}) is None

    def test_convert_payload_skips_junk_messages(self):
        body = VertexAiConverters.Payload.convert_payload(
            {"messages": ["junk", {"role": "user", "content": "hi"}]}
        )
        assert len(body["contents"]) == 1
        assert body["contents"][0]["parts"] == [{"text": "hi"}]

    def test_parse_function_args_accepts_a_dict(self):
        assert VertexAiConverters.Payload._parse_function_args({"a": 1}) == {"a": 1}

    def test_function_call_parts_skip_unnamed_calls(self):
        parts = VertexAiConverters.Payload._function_call_parts(
            ["junk", {"function": {}}, {"function": {"name": "f"}}]
        )
        assert len(parts) == 1

    def test_warn_orphan_tool_history_survives_junk(self):
        VertexAiConverters.Payload._warn_orphan_tool_history(
            ["junk", {"role": "tool", "tool_call_id": "t1"}]
        )

    def test_generation_config_edges(self):
        config = VertexAiConverters.Payload._generation_config(
            {
                "max_tokens": "lots",
                "response_format": {
                    "type": "json_object",
                    "schema": {"type": "object"},
                },
            },
            None,
        )
        assert "maxOutputTokens" not in config
        assert config["responseMimeType"] == "application/json"
        assert config["responseSchema"] == {"type": "object"}

    def test_convert_stream_chunk_ignores_non_dict_parts(self):
        ctx = VertexAiConverters.FromGemini.new_stream_ctx()
        ctx["started"] = True
        chunk = VertexAiConverters.FromGemini.convert_stream_chunk(
            {"candidates": [{"content": {"parts": ["junk"]}}]}, ctx
        )
        delta = chunk["choices"][0]["delta"]
        assert "content" not in delta
        assert "tool_calls" not in delta


# ----------------------------------------------------------------------
# Google access-token provider edges
# ----------------------------------------------------------------------
class TestGoogleAuthEdges:
    def test_malformed_skew_env_falls_back(self, monkeypatch):
        import importlib  # noqa: PLC0415

        import llm_router_api.core.api_types.auth.google as ga  # noqa: PLC0415

        monkeypatch.setenv("LLM_ROUTER_GOOGLE_TOKEN_REFRESH_SKEW", "soon")
        importlib.reload(ga)
        try:
            assert ga.TOKEN_REFRESH_SKEW_SECONDS == 120
        finally:
            importlib.reload(ga)

    def test_credentials_file_uses_the_service_account_factory(self, monkeypatch):
        import sys  # noqa: PLC0415

        service_account = mock.Mock()
        oauth2 = mock.Mock(service_account=service_account)
        monkeypatch.setitem(sys.modules, "google.oauth2", oauth2)
        monkeypatch.setitem(
            sys.modules, "google.oauth2.service_account", service_account
        )
        result = GoogleAccessTokenProvider._build_credentials(["s"], "/f.json")
        assert (
            result
            == service_account.Credentials.from_service_account_file.return_value
        )
        service_account.Credentials.from_service_account_file.assert_called_once_with(
            "/f.json", scopes=["s"]
        )

    def test_default_credentials_when_no_file(self, monkeypatch):
        import llm_router_api.core.api_types.auth.google as ga  # noqa: PLC0415

        fake_auth = mock.Mock()
        fake_auth.default.return_value = ("creds", "proj")
        monkeypatch.setattr(ga, "google_auth", fake_auth)
        assert GoogleAccessTokenProvider._build_credentials(["s"], "") == "creds"
        fake_auth.default.assert_called_once_with(scopes=["s"])

    def _fake_provider(self, monkeypatch, creds):
        import llm_router_api.core.api_types.auth.google as ga  # noqa: PLC0415

        monkeypatch.setattr(ga, "Request", lambda: None)
        monkeypatch.setattr(
            GoogleAccessTokenProvider,
            "_build_credentials",
            staticmethod(lambda scopes, credentials_file: creds),
        )

    def test_resolve_token_wraps_refresh_failures(self, monkeypatch):
        class _Creds:
            token = "tok"
            expiry = None

            def refresh(self, request):
                raise ValueError("metadata down")

        self._fake_provider(monkeypatch, _Creds())
        with pytest.raises(
            RuntimeError, match="Failed to obtain a Google access token"
        ):
            GoogleAccessTokenProvider._resolve_token(["s"], "")

    def test_resolve_token_lets_runtime_errors_through(self, monkeypatch):
        class _Creds:
            token = "tok"
            expiry = None

            def refresh(self, request):
                raise RuntimeError("direct")

        self._fake_provider(monkeypatch, _Creds())
        with pytest.raises(RuntimeError, match="direct"):
            GoogleAccessTokenProvider._resolve_token(["s"], "")

    def test_resolve_token_without_a_token(self, monkeypatch):
        class _Creds:
            token = None
            expiry = None

            def refresh(self, request):
                return None

        self._fake_provider(monkeypatch, _Creds())
        with pytest.raises(RuntimeError, match="did not yield a token"):
            GoogleAccessTokenProvider._resolve_token(["s"], "")

    def test_resolve_token_without_expiry_gets_the_fallback_ttl(self, monkeypatch):
        import time  # noqa: PLC0415

        class _Creds:
            token = "tok"
            expiry = None

            def refresh(self, request):
                return None

        self._fake_provider(monkeypatch, _Creds())
        before = time.time()
        token, expires_at = GoogleAccessTokenProvider._resolve_token(["s"], "")
        assert token == "tok"
        assert expires_at >= before + 2990
