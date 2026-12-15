"""
Unit tests for ``llm_router_api.core.stream_handler.StreamHandler``.

Covers the error-message/status helpers, the forced-text generators, the
Ollama NDJSON chunk builder and stream parser, the stream-type resolver,
and the request-based conversion generators (OpenAI↔Ollama, Anthropic→
OpenAI) with ``requests`` mocked.  No network access is performed.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

import pytest  # noqa: E402
import requests  # noqa: E402

import llm_router_api.core.stream_handler as sh  # noqa: E402
from llm_router_api.core.errors import ProviderStreamError  # noqa: E402
from llm_router_api.core.stream_handler import (  # noqa: E402
    StreamConversion,
    StreamHandler,
    _raise_for_status,
    _request_error_message,
)
from llm_router_api.tests.test_bedrock_api_type import (  # noqa: E402
    _frame_with_crc,
)


def _model(model_path: str = "", name: str = "m-1"):
    return SimpleNamespace(model_path=model_path, name=name)


def _endpoint(timeout=5):
    ep = mock.Mock()
    ep.timeout = timeout
    ep.unset_model = mock.Mock()
    ep.logger = None
    return ep


class _FakeResp:
    """Minimal stand-in for a (streaming) requests.Response."""

    def __init__(self, lines=None, content=None, status_code=200, text=""):
        self._lines = list(lines or [])
        self._content = list(content or [])
        self.status_code = status_code
        self.text = text
        self.reason = "OK"
        self.url = "http://test.local/api"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_lines(self, decode_unicode=False):
        return iter(self._lines)

    def iter_content(self, chunk_size=None):
        return iter(self._content)


def _consume(gen):
    return list(gen)


class TestRequestErrorMessage:
    def test_no_body_returns_base(self):
        exc = ValueError("boom")
        assert _request_error_message(exc) == "boom"

    def test_provider_body_attribute_used(self):
        exc = ValueError("base")
        exc.provider_body = "provider detail"
        assert "provider: provider detail" in _request_error_message(exc)

    def test_body_from_response_text(self):
        exc = requests.RequestException("base")
        exc.response = SimpleNamespace(text="  from-response  ")
        msg = _request_error_message(exc)
        assert "provider: from-response" in msg

    def test_body_truncated_to_500(self):
        exc = ValueError("base")
        exc.provider_body = "x" * 900
        msg = _request_error_message(exc)
        # base + " — provider: " + 500 chars
        assert msg.endswith("x" * 500)
        assert "x" * 501 not in msg


class TestRaiseForStatus:
    def test_none_response_ok(self):
        _raise_for_status(None)  # no raise

    def test_2xx_and_3xx_ok(self):
        for code in (200, 201, 301, 302):
            _raise_for_status(_FakeResp(status_code=code))

    def test_4xx_raises_with_provider_body(self):
        resp = _FakeResp(status_code=400, text="bad request detail")
        with pytest.raises(ProviderStreamError) as ei:
            _raise_for_status(resp)
        assert ei.value.provider_body == "bad request detail"
        assert ei.value.status_code == 400
        assert "400" in ei.value.message
        assert "provider: bad request detail" in ei.value.message

    def test_5xx_raises(self):
        resp = _FakeResp(status_code=503, text="unavailable")
        with pytest.raises(ProviderStreamError) as ei:
            _raise_for_status(resp)
        assert ei.value.status_code == 503

    def test_provider_body_truncated_to_1000(self):
        resp = _FakeResp(status_code=500, text="y" * 1500)
        with pytest.raises(ProviderStreamError) as ei:
            _raise_for_status(resp)
        assert len(ei.value.provider_body) == 1000

    def test_error_is_not_a_requests_exception(self):
        """
        The failover signal must survive the generators, which catch
        ``requests.RequestException`` to emit their final error chunk.
        """
        assert not issubclass(ProviderStreamError, requests.RequestException)


class TestForceIterOpenAI:
    def test_two_chunks_and_done(self):
        gen = StreamHandler._force_iter_openai("hello", _model("mp", "nm"))
        out = _consume(gen)
        assert len(out) == 2
        assert out[1] == b"data: [DONE]\n\n"
        first = json.loads(out[0][5:].decode())
        assert first["model"] == "mp"
        assert first["choices"][0]["delta"]["content"] == "hello"
        assert first["object"] == "chat.completion.chunk"

    def test_model_falls_back_to_name(self):
        gen = StreamHandler._force_iter_openai("x", _model("", "nm"))
        first = json.loads(_consume(gen)[0][5:].decode())
        assert first["model"] == "nm"


class TestForceIterLMStudio:
    def test_three_chunks(self):
        gen = StreamHandler._force_iter_lmstudio("hi", _model("mp", "nm"))
        out = _consume(gen)
        assert len(out) == 3
        assert out[2] == b"data: [DONE]\n\n"
        c1 = json.loads(out[0][5:].decode())
        c2 = json.loads(out[1][5:].decode())
        assert c1["choices"][0]["delta"]["role"] == "assistant"
        assert c1["choices"][0]["delta"]["content"] == "hi"
        assert c2["choices"][0]["finish_reason"] == "stop"


class TestForceIterOllama:
    def test_ndjson_chunks(self):
        handler = StreamHandler()
        gen = handler._force_iter_ollama("txt", _model("mp", "nm"))
        out = _consume(gen)
        assert len(out) == 2
        c1 = json.loads(out[0].decode())
        c2 = json.loads(out[1].decode())
        assert c1["done"] is False
        assert c1["message"]["content"] == "txt"
        assert c2["done"] is True


class TestOllamaChunk:
    def test_not_done(self):
        obj = json.loads(
            StreamHandler._ollama_chunk(
                "abc", done=False, api_model_provider=_model("mp", "nm")
            ).decode()
        )
        assert obj["done"] is False
        assert obj["message"] == {"role": "assistant", "content": "abc"}
        assert obj["model"] == "mp"

    def test_done_with_usage(self):
        obj = json.loads(
            StreamHandler._ollama_chunk(
                "",
                done=True,
                usage={"prompt_tokens": 7, "completion_tokens": 3},
                api_model_provider=_model("", "nm"),
            ).decode()
        )
        assert obj["done"] is True
        assert obj["prompt_eval_count"] == 7
        assert obj["eval_count"] == 3
        assert obj["message"]["content"] == ""


class TestParseOllamaStream:
    def _handler(self):
        return StreamHandler()

    def test_sse_data_lines(self):
        lines = [
            b"data: "
            + json.dumps({"choices": [{"delta": {"content": "foo"}}]}).encode(),
            b"data: [DONE]",
        ]
        out = _consume(
            self._handler()._parse_ollama_stream(
                _FakeResp(lines=lines), _model("mp", "nm")
            )
        )
        parsed = [json.loads(x.decode()) for x in out]
        assert parsed[0]["message"]["content"] == "foo"
        assert parsed[0]["done"] is False
        assert parsed[-1]["done"] is True

    def test_finish_reason_emits_done(self):
        lines = [
            (
                b"data: "
                + json.dumps(
                    {"choices": [{"delta": {"content": "a"}, "finish_reason": None}]}
                ).encode()
            ),
            (
                b"data: "
                + json.dumps(
                    {
                        "choices": [
                            {
                                "delta": {},
                                "finish_reason": "stop",
                                "usage": {
                                    "prompt_tokens": 2,
                                    "completion_tokens": 1,
                                },
                            }
                        ]
                    }
                ).encode()
            ),
        ]
        out = _consume(
            self._handler()._parse_ollama_stream(
                _FakeResp(lines=lines), _model("mp", "nm")
            )
        )
        parsed = [json.loads(x.decode()) for x in out]
        assert any(p["done"] for p in parsed)
        done = [p for p in parsed if p["done"]][-1]
        # no duplicate done chunk beyond the single one emitted
        assert sum(1 for p in parsed if p["done"]) == 1

    def test_non_json_sse_line_passthrough(self):
        lines = [b"data: not-json", b"data: [DONE]"]
        out = _consume(
            self._handler()._parse_ollama_stream(
                _FakeResp(lines=lines), _model("mp", "nm")
            )
        )
        assert b"not-json" in out[0]

    def test_ndjson_done_line(self):
        lines = [
            json.dumps({"message": {"content": "x"}, "done": False}).encode(),
            json.dumps({"done": True}).encode(),
        ]
        out = _consume(
            self._handler()._parse_ollama_stream(
                _FakeResp(lines=lines), _model("mp", "nm")
            )
        )
        parsed = [json.loads(x.decode()) for x in out]
        assert parsed[0]["message"]["content"] == "x"
        assert parsed[-1]["done"] is True

    def test_stream_end_emits_final_done(self):
        lines = [
            (
                b"data: "
                + json.dumps({"choices": [{"delta": {"content": "only"}}]}).encode()
            )
        ]
        out = _consume(
            self._handler()._parse_ollama_stream(
                _FakeResp(lines=lines), _model("mp", "nm")
            )
        )
        parsed = [json.loads(x.decode()) for x in out]
        assert parsed[-1]["done"] is True


class TestResolveStreamType:
    @pytest.mark.parametrize(
        "ep,prov,expected",
        [
            (["ollama"], "ollama", StreamConversion.OLLAMA),
            (["openai"], "openai", StreamConversion.OPENAI),
            (["openai"], "vllm", StreamConversion.OPENAI),
            (["lmstudio"], "lmstudio", StreamConversion.LMSTUDIO_PASSTHROUGH),
            (["anthropic"], "anthropic", StreamConversion.ANTHROPIC),
            (["ollama"], "openai", StreamConversion.OPENAI_TO_OLLAMA),
            (["ollama"], "lmstudio", StreamConversion.OPENAI_TO_OLLAMA),
            (["ollama"], "anthropic", None),
            (["openai"], "ollama", StreamConversion.OLLAMA_TO_OPENAI),
            (["openai"], "anthropic", StreamConversion.ANTHROPIC_TO_OPENAI),
            (["lmstudio"], "openai", StreamConversion.OPENAI_TO_LMSTUDIO),
            (["lmstudio"], "ollama", StreamConversion.OLLAMA_TO_LMSTUDIO),
            (["lmstudio"], "anthropic", None),
            (["openai"], "vertex_ai", StreamConversion.VERTEX_TO_OPENAI),
            (["vertex_ai"], "vertex_ai", StreamConversion.VERTEX),
            (["ollama"], "vertex_ai", None),
            (["lmstudio"], "vertex_ai", None),
        ],
    )
    def test_matrix(self, ep, prov, expected):
        assert (
            StreamHandler.resolve_stream_type(ep, SimpleNamespace(api_type=prov))
            is expected
        )


class _ReqPatch:
    """Helper to patch the pooled session used by the handler module.

    Outbound streaming goes through
    :func:`llm_router_api.core.http_session.get_http_session`, so the helper
    installs a stand-in session whose ``post``/``get``/``request`` are mocks
    rather than patching the ``requests`` module functions.
    """

    def __init__(self, monkeypatch, response=None, side_effect=None):
        self.response = response
        self.side_effect = side_effect
        self.post = mock.Mock()
        self.get = mock.Mock()
        self.request = mock.Mock()
        for fn in (self.post, self.get, self.request):
            if side_effect is not None:
                fn.side_effect = side_effect
            else:
                fn.return_value = response
        session = mock.Mock()
        session.post = self.post
        session.get = self.get
        session.request = self.request
        monkeypatch.setattr(sh, "get_http_session", mock.Mock(return_value=session))


class TestStreamOpenAItoOllama:
    def test_post_uses_json_and_unset_model_once(self, monkeypatch):
        resp = _FakeResp(
            lines=[
                (
                    b"data: "
                    + json.dumps({"choices": [{"delta": {"content": "z"}}]}).encode()
                ),
                b"data: [DONE]",
            ]
        )
        patch = _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        handler = StreamHandler()

        out = _consume(
            handler.stream_openai_to_ollama(
                "http://u", {"a": 1}, "POST", {}, None, ep, _model("mp", "nm")
            )
        )
        assert out
        patch.post.assert_called_once()
        assert patch.post.call_args.kwargs["json"] == {"a": 1}
        ep.unset_model.assert_called_once()

    def test_get_uses_params(self, monkeypatch):
        resp = _FakeResp(lines=[b"data: [DONE]"])
        patch = _ReqPatch(monkeypatch, response=resp)
        handler = StreamHandler()
        _consume(
            handler.stream_openai_to_ollama(
                "http://u", {"q": 2}, "GET", {}, None, _endpoint(), _model()
            )
        )
        assert patch.get.call_args.kwargs["params"] == {"q": 2}

    def test_force_text_branch(self, monkeypatch):
        ep = _endpoint()
        handler = StreamHandler()
        out = _consume(
            handler.stream_openai_to_ollama(
                "http://u",
                {},
                "POST",
                {},
                None,
                ep,
                _model("mp", "nm"),
                force_text="forced",
            )
        )
        parsed = [json.loads(x.decode()) for x in out]
        assert parsed[0]["message"]["content"] == "forced"
        ep.unset_model.assert_called_once()


class TestStreamOllamaToOpenAI:
    def test_converts_ndjson_to_sse(self, monkeypatch):
        resp = _FakeResp(
            lines=[
                json.dumps({"message": {"content": "h"}, "done": False}).encode(),
                json.dumps({"done": True}).encode(),
            ]
        )
        patch = _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        handler = StreamHandler()

        out = _consume(
            handler.stream_ollama_to_openai(
                "http://u", {"m": 1}, "POST", {}, None, ep, _model("mp", "nm")
            )
        )
        # content chunk + finish chunk + [DONE]
        assert b"data: [DONE]\n\n" in out
        first = json.loads(out[0][5:].decode())
        assert first["choices"][0]["delta"]["content"] == "h"
        patch.post.assert_called_once()
        ep.unset_model.assert_called_once()

    def test_non_json_line_forwarded(self, monkeypatch):
        resp = _FakeResp(
            lines=[b"garbage-line", json.dumps({"done": True}).encode()]
        )
        _ReqPatch(monkeypatch, response=resp)
        handler = StreamHandler()
        out = _consume(
            handler.stream_ollama_to_openai(
                "http://u", {}, "POST", {}, None, _endpoint(), _model()
            )
        )
        assert any(b"garbage-line" in x for x in out)


class TestStreamAnthropicToOpenAI:
    def test_headers_and_conversion(self, monkeypatch):
        lines = [
            b"event: content_block_delta",
            (
                b"data: "
                + json.dumps(
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "hi"},
                    }
                ).encode()
            ),
            b"data: [DONE]",
        ]
        resp = _FakeResp(lines=lines)
        patch = _ReqPatch(monkeypatch, response=resp)
        handler = StreamHandler()
        headers = {}
        out = _consume(
            handler.stream_anthropic_to_openai(
                "http://u", {}, "POST", headers, None, _endpoint(), _model()
            )
        )
        assert headers["Accept"] == "text/event-stream"
        assert headers["anthropic-version"] == "2023-06-01"
        assert b"data: [DONE]\n\n" in out
        content = [
            json.loads(x[5:].decode()) for x in out if x.startswith(b"data: {")
        ]
        assert content[0]["choices"][0]["delta"]["content"] == "hi"
        patch.request.assert_called_once()


class TestStreamVertex:
    def test_passthrough_keeps_raw_sse(self, monkeypatch):
        resp = _FakeResp(content=[b'data: {"candidates": []}', b"data: [DONE]"])
        patch = _ReqPatch(monkeypatch, response=resp)
        handler = StreamHandler()
        headers = {}
        out = _consume(
            handler.stream_vertex(
                "http://u", {}, "POST", headers, None, _endpoint(), _model()
            )
        )
        assert headers["Accept"] == "text/event-stream"
        assert b'data: {"candidates": []}' in out
        assert b"data: [DONE]" in out
        patch.post.assert_called_once()

    def test_force_text_branch(self, monkeypatch):
        ep = _endpoint()
        handler = StreamHandler()
        out = _consume(
            handler.stream_vertex(
                "http://u",
                {},
                "POST",
                {},
                None,
                ep,
                _model(),
                force_text="forced",
            )
        )
        parsed = [
            json.loads(x[5:].decode()) for x in out if x.startswith(b"data: {")
        ]
        assert parsed[0]["choices"][0]["delta"]["content"] == "forced"
        assert out[-1] == b"data: [DONE]\n\n"
        ep.unset_model.assert_called_once()


class TestStreamVertexToOpenAI:
    def _lines(self):
        return [
            (
                b"data: "
                + json.dumps(
                    {"candidates": [{"content": {"parts": [{"text": "he"}]}}]}
                ).encode()
            ),
            (
                b"data: "
                + json.dumps(
                    {
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "llo"}]},
                                "finishReason": "STOP",
                            }
                        ],
                        "usageMetadata": {
                            "promptTokenCount": 1,
                            "candidatesTokenCount": 1,
                            "totalTokenCount": 2,
                        },
                    }
                ).encode()
            ),
            b"data: [DONE]",
        ]

    def test_converts_sse_to_openai(self, monkeypatch):
        resp = _FakeResp(lines=self._lines())
        patch = _ReqPatch(monkeypatch, response=resp)
        handler = StreamHandler()
        headers = {}
        out = _consume(
            handler.stream_vertex_to_openai(
                "http://u",
                {"a": 1},
                "POST",
                headers,
                None,
                _endpoint(),
                _model("mp", "nm"),
            )
        )
        assert headers["Accept"] == "text/event-stream"
        assert patch.request.call_args.kwargs["json"] == {"a": 1}
        assert out[-1] == b"data: [DONE]\n\n"
        chunks = [
            json.loads(x[5:].decode()) for x in out if x.startswith(b"data: {")
        ]
        assert len(chunks) == 2
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        assert chunks[0]["choices"][0]["delta"]["content"] == "he"
        assert chunks[1]["choices"][0]["finish_reason"] == "stop"
        assert chunks[1]["usage"]["total_tokens"] == 2

    def test_pre_content_failure_raises_failover_signal(self, monkeypatch):
        patch = _ReqPatch(monkeypatch, side_effect=requests.ConnectionError("boom"))
        handler = StreamHandler()
        with pytest.raises(ProviderStreamError):
            _consume(
                handler.stream_vertex_to_openai(
                    "http://u", {}, "POST", {}, None, _endpoint(), _model()
                )
            )
        patch.request.assert_called_once()

    def test_http_error_before_content_raises_failover_signal(self, monkeypatch):
        resp = _FakeResp(status_code=404, text="not found")
        _ReqPatch(monkeypatch, response=resp)
        handler = StreamHandler()
        with pytest.raises(ProviderStreamError):
            _consume(
                handler.stream_vertex_to_openai(
                    "http://u", {}, "POST", {}, None, _endpoint(), _model()
                )
            )

    def test_mid_stream_failure_emits_error_chunk(self, monkeypatch):
        class _BrokenLines:
            def __init__(self):
                self._lines = [
                    b"data: " + json.dumps({"candidates": []}).encode(),
                    b"__broken__",
                ]
                self._i = 0

            def __iter__(self):
                return self

            def __next__(self):
                if self._i >= len(self._lines):
                    raise StopIteration
                line = self._lines[self._i]
                self._i += 1
                if line == b"__broken__":
                    raise requests.exceptions.ChunkedEncodingError("mid-stream drop")
                return line

        class _BrokenResp(_FakeResp):
            def iter_lines(self, decode_unicode=False):
                return _BrokenLines()

        _ReqPatch(monkeypatch, response=_BrokenResp())
        handler = StreamHandler()
        out = _consume(
            handler.stream_vertex_to_openai(
                "http://u", {}, "POST", {}, None, _endpoint(), _model()
            )
        )
        assert any(b"error" in x for x in out)

    # -- stream termination ------------------------------------------------

    @staticmethod
    def _data(payload):
        return b"data: " + json.dumps(payload).encode()

    def _run(self, monkeypatch, lines, endpoint=None):
        ep = endpoint or _endpoint()
        _ReqPatch(monkeypatch, response=_FakeResp(lines=lines))
        out = _consume(
            StreamHandler().stream_vertex_to_openai(
                "http://u", {}, "POST", {}, None, ep, _model("mp", "nm")
            )
        )
        chunks = [
            json.loads(x[5:].decode()) for x in out if x.startswith(b"data: {")
        ]
        return out, chunks

    def test_synthetic_done_when_upstream_omits_it(self, monkeypatch):
        # Gemini's native SSE ends by closing the stream, with no [DONE].
        out, chunks = self._run(
            monkeypatch,
            [
                self._data(
                    {
                        "candidates": [
                            {
                                "content": {"parts": [{"text": "hi"}]},
                                "finishReason": "STOP",
                            }
                        ]
                    }
                )
            ],
        )
        assert out[-1] == b"data: [DONE]\n\n"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

    def test_terminal_chunk_synthesized_without_finish_reason(self, monkeypatch):
        out, chunks = self._run(
            monkeypatch,
            [self._data({"candidates": [{"content": {"parts": [{"text": "hi"}]}}]})],
        )
        assert out[-1] == b"data: [DONE]\n\n"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        # The synthesized terminator belongs to the same completion.
        assert chunks[-1]["id"] == chunks[0]["id"]
        assert chunks[-1]["created"] == chunks[0]["created"]
        assert chunks[-1]["model"] == chunks[0]["model"]

    def test_upstream_done_is_not_duplicated(self, monkeypatch):
        out, _ = self._run(monkeypatch, self._lines())
        assert out.count(b"data: [DONE]\n\n") == 1
        assert len([x for x in out if x.startswith(b"data: {")]) == 2

    def test_empty_stream_still_terminates(self, monkeypatch):
        ep = _endpoint()
        out, chunks = self._run(monkeypatch, [], endpoint=ep)
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert out[-1] == b"data: [DONE]\n\n"
        ep.unset_model.assert_called_once()

    def test_no_terminator_after_a_mid_stream_error(self, monkeypatch):
        class _BrokenLines:
            def __init__(self):
                self._lines = [
                    b"data: " + json.dumps({"candidates": []}).encode(),
                    b"__broken__",
                ]
                self._i = 0

            def __iter__(self):
                return self

            def __next__(self):
                if self._i >= len(self._lines):
                    raise StopIteration
                line = self._lines[self._i]
                self._i += 1
                if line == b"__broken__":
                    raise requests.exceptions.ChunkedEncodingError("mid-stream drop")
                return line

        class _BrokenResp(_FakeResp):
            def iter_lines(self, decode_unicode=False):
                return _BrokenLines()

        _ReqPatch(monkeypatch, response=_BrokenResp())
        out = _consume(
            StreamHandler().stream_vertex_to_openai(
                "http://u", {}, "POST", {}, None, _endpoint(), _model()
            )
        )
        # Matches the other *_to_openai helpers: the error chunk ends the
        # stream; no finish reason and no [DONE] follow a failed generation.
        assert any(b"error" in x for x in out)
        assert b"data: [DONE]\n\n" not in out


class TestPassthroughGenerator:
    def test_stream_openai_passthrough(self, monkeypatch):
        resp = _FakeResp(content=[b"chunk-1", b"chunk-2"])
        patch = _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        handler = StreamHandler()
        out = _consume(
            handler.stream_openai(
                "http://u", {"s": 1}, "POST", {}, None, ep, _model()
            )
        )
        assert out == [b"chunk-1", b"chunk-2"]
        ep.unset_model.assert_called_once()

    def test_stream_anthropic_sets_headers(self, monkeypatch):
        resp = _FakeResp(content=[b"x"])
        _ReqPatch(monkeypatch, response=resp)
        handler = StreamHandler()
        headers = {}
        _consume(
            handler.stream_anthropic(
                "http://u", {}, "POST", headers, None, _endpoint(), _model()
            )
        )
        assert headers["anthropic-version"] == "2023-06-01"
        assert headers["Accept"] == "text/event-stream"


class TestStreamOpenAitoLMStudio:
    def test_normalizes_sse_to_lmstudio_shape(self, monkeypatch):
        first = {
            "id": "abc-1",
            "created": 123,
            "model": "gpt-x",
            "object": "chat.completion.chunk",
            "choices": [
                {"index": 0, "delta": {"content": "he"}, "finish_reason": None}
            ],
        }
        second = {
            "id": "abc-1",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        resp = _FakeResp(
            lines=[
                b"data: " + json.dumps(first).encode(),
                b"data: " + json.dumps(second).encode(),
                b"data: [DONE]",
            ]
        )
        _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        headers = {}
        out = _consume(
            StreamHandler().stream_openai_to_lmstudio(
                "http://u", {"p": 1}, "POST", headers, None, ep, _model("mp", "nm")
            )
        )
        # request headers are normalised for SSE
        assert headers["Accept"] == "text/event-stream"
        assert headers["Cache-Control"] == "no-cache"
        assert headers["Connection"] == "keep-alive"

        def _sse_obj(chunk: bytes):
            text = chunk.decode()
            assert text.startswith("data: ")
            return json.loads(text[6:].strip())

        first_obj = _sse_obj(out[0])
        second_obj = _sse_obj(out[1])
        # stable metadata is captured from the first parsable chunk
        assert first_obj["id"] == "abc-1"
        assert first_obj["created"] == 123
        assert first_obj["model"] == "gpt-x"
        assert first_obj["system_fingerprint"] == "mp"
        # LM Studio expects a role on the first emitted delta
        assert first_obj["choices"][0]["delta"] == {
            "role": "assistant",
            "content": "he",
        }
        # role is not re-sent afterwards
        assert second_obj["choices"][0]["delta"] == {}
        assert second_obj["choices"][0]["finish_reason"] == "stop"
        assert out[2] == b"data: [DONE]\n\n"
        ep.unset_model.assert_called_once()

    def test_delta_restricted_to_role_and_content(self, monkeypatch):
        event = {
            "id": "i-1",
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [1], "role": "assistant"},
                    "finish_reason": None,
                }
            ],
        }
        resp = _FakeResp(lines=[b"data: " + json.dumps(event).encode()])
        _ReqPatch(monkeypatch, response=resp)
        out = _consume(
            StreamHandler().stream_openai_to_lmstudio(
                "http://u", {}, "POST", {}, None, _endpoint(), _model("", "nm")
            )
        )
        obj = json.loads(out[0].decode()[6:].strip())
        # tool_calls are stripped; only role/content survive
        assert obj["choices"][0]["delta"] == {"role": "assistant"}
        # model_path empty -> name is used
        assert obj["model"] == "nm"

    def test_non_data_line_and_bad_json_passthrough(self, monkeypatch):
        resp = _FakeResp(
            lines=[
                b"event: something",
                b"data: {not-json",
                b"data: [DONE]",
            ]
        )
        _ReqPatch(monkeypatch, response=resp)
        out = _consume(
            StreamHandler().stream_openai_to_lmstudio(
                "http://u", {}, "GET", {}, None, _endpoint(), _model()
            )
        )
        assert out[0] == b"data: event: something\n\n"
        assert out[1] == b"data: {not-json\n\n"
        assert out[2] == b"data: [DONE]\n\n"

    def test_empty_and_non_dict_choices_get_default_chunk(self, monkeypatch):
        resp = _FakeResp(
            lines=[
                b"data: " + json.dumps({"id": "i-1", "choices": []}).encode(),
                b"data: " + json.dumps({"choices": [42]}).encode(),
            ]
        )
        _ReqPatch(monkeypatch, response=resp)
        out = _consume(
            StreamHandler().stream_openai_to_lmstudio(
                "http://u", {}, "POST", {}, None, _endpoint(), _model()
            )
        )
        first = json.loads(out[0].decode()[6:].strip())
        second = json.loads(out[1].decode()[6:].strip())
        # the empty-choices fallback keeps an empty delta
        assert first["choices"][0]["delta"] == {}
        # the invalid-choices fallback injects the role (not sent yet)
        assert second["choices"][0]["delta"] == {"role": "assistant"}

    def test_get_uses_params(self, monkeypatch):
        resp = _FakeResp(lines=[b"data: [DONE]"])
        patch = _ReqPatch(monkeypatch, response=resp)
        _consume(
            StreamHandler().stream_openai_to_lmstudio(
                "http://u", {"q": 1}, "GET", {}, None, _endpoint(), _model()
            )
        )
        assert patch.get.call_args.kwargs["params"] == {"q": 1}

    def test_force_text_branch(self, monkeypatch):
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_openai_to_lmstudio(
                "http://u",
                {},
                "POST",
                {},
                None,
                ep,
                _model("mp", "nm"),
                force_text="forced",
            )
        )
        # force-text reuses the OpenAI-shaped generator
        assert any(b"forced" in x for x in out)
        ep.unset_model.assert_called_once()


class TestStreamOllamaToLMStudio:
    def test_converts_ndjson_to_lmstudio_sse(self, monkeypatch):
        resp = _FakeResp(
            lines=[
                json.dumps({"message": {"content": "He"}, "done": False}).encode(),
                json.dumps({"message": {"content": "llo"}, "done": False}).encode(),
                json.dumps({"done": True}).encode(),
            ]
        )
        _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_ollama_to_lmstudio(
                "http://u", {"m": 1}, "POST", {}, None, ep, _model("mp", "nm")
            )
        )
        # two content events + finish event + [DONE]
        assert len(out) == 4
        first = json.loads(out[0][5:].decode())
        assert first["id"].startswith("chatcmpl-")
        assert first["object"] == "chat.completion.chunk"
        assert first["system_fingerprint"] == "mp"
        assert first["choices"][0]["delta"] == {"role": "assistant", "content": "He"}
        second = json.loads(out[1][5:].decode())
        # role is not repeated on subsequent chunks
        assert second["choices"][0]["delta"] == {"content": "llo"}
        finish = json.loads(out[2][5:].decode())
        assert finish["choices"][0]["finish_reason"] == "stop"
        assert out[3] == b"data: [DONE]\n\n"
        ep.unset_model.assert_called_once()

    def test_empty_content_is_skipped(self, monkeypatch):
        resp = _FakeResp(
            lines=[
                json.dumps({"message": {"content": ""}, "done": False}).encode(),
                json.dumps({"done": True}).encode(),
            ]
        )
        _ReqPatch(monkeypatch, response=resp)
        out = _consume(
            StreamHandler().stream_ollama_to_lmstudio(
                "http://u", {}, "POST", {}, None, _endpoint(), _model()
            )
        )
        # only the finish event and [DONE] are emitted
        assert len(out) == 2
        assert out[1] == b"data: [DONE]\n\n"

    def test_non_json_line_forwarded(self, monkeypatch):
        resp = _FakeResp(
            lines=[b"garbage-line", json.dumps({"done": True}).encode()]
        )
        _ReqPatch(monkeypatch, response=resp)
        out = _consume(
            StreamHandler().stream_ollama_to_lmstudio(
                "http://u", {}, "POST", {}, None, _endpoint(), _model()
            )
        )
        assert any(b"garbage-line" in x for x in out)

    def test_get_uses_params(self, monkeypatch):
        resp = _FakeResp(lines=[json.dumps({"done": True}).encode()])
        patch = _ReqPatch(monkeypatch, response=resp)
        _consume(
            StreamHandler().stream_ollama_to_lmstudio(
                "http://u", {"q": 2}, "GET", {}, None, _endpoint(), _model()
            )
        )
        assert patch.get.call_args.kwargs["params"] == {"q": 2}

    def test_force_text_branch(self, monkeypatch):
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_ollama_to_lmstudio(
                "http://u",
                {},
                "POST",
                {},
                None,
                ep,
                _model("mp", "nm"),
                force_text="forced",
            )
        )
        assert any(b"forced" in x for x in out)
        ep.unset_model.assert_called_once()


# Every generator that opens a provider stream.  A transport failure there
# happens before a single chunk exists, so it must become a failover signal.
_STREAM_ENTRY_POINTS = [
    "stream_openai",
    "stream_ollama",
    "stream_lmstudio",
    "stream_anthropic",
    "stream_openai_to_anthropic",
    "stream_openai_to_ollama",
    "stream_ollama_to_openai",
    "stream_openai_to_lmstudio",
    "stream_ollama_to_lmstudio",
]


def _open(entry_point, ep, monkeypatch, side_effect, response=None):
    """Call one streaming entry point with ``requests`` patched."""
    _ReqPatch(monkeypatch, response=response, side_effect=side_effect)
    return _consume(
        getattr(StreamHandler(), entry_point)(
            "http://u", {"a": 1}, "POST", {}, None, ep, _model("mp", "nm")
        )
    )


class TestPreContentConnectionFailure:
    """An unreachable provider is rotated, not reported to the client."""

    @pytest.mark.parametrize("entry_point", _STREAM_ENTRY_POINTS)
    def test_connection_error_is_a_failover_signal(self, entry_point, monkeypatch):
        ep = _endpoint()
        with pytest.raises(ProviderStreamError) as ei:
            _open(
                entry_point,
                ep,
                monkeypatch,
                side_effect=requests.ConnectionError("conn refused"),
            )
        assert ei.value.status_code == 0
        assert ei.value.error_code == "connection_error"
        assert ei.value.reason == "connection_error"
        assert "conn refused" in ei.value.message
        # the provider lock is released while the generator unwinds
        ep.unset_model.assert_called_once()

    @pytest.mark.parametrize("entry_point", _STREAM_ENTRY_POINTS)
    def test_timeout_is_labelled_as_timeout(self, entry_point, monkeypatch):
        with pytest.raises(ProviderStreamError) as ei:
            _open(
                entry_point,
                _endpoint(),
                monkeypatch,
                side_effect=requests.ConnectTimeout("Connection timed out"),
            )
        assert ei.value.error_code == "timeout"
        assert ei.value.reason == "timeout"

    def test_mid_stream_failure_still_yields_an_error_chunk(self, monkeypatch):
        """
        Once bytes were produced the response cannot be replayed: the client
        keeps getting the final error chunk instead of a failover signal.
        """

        class _HalfStreamResp(_FakeResp):
            def iter_content(self, chunk_size=None):
                yield b"first"
                raise requests.ConnectionError("dropped mid stream")

        out = _open(
            "stream_openai",
            _endpoint(),
            monkeypatch,
            side_effect=None,
            response=_HalfStreamResp(),
        )
        assert out[0] == b"first"
        assert b'"error"' in out[-1]
        assert "dropped mid stream" in out[-1].decode()


class _BodyThenFailure:
    """Body iterator: yields *items*, then dies like a dropped connection."""

    def __init__(self, items=None, error=None):
        self._items = list(items or [])
        self.error = error or requests.ConnectionError("connection dropped")

    def __iter__(self):
        return self

    def __next__(self):
        if self._items:
            return self._items.pop(0)
        raise self.error


class _StreamBodyResp(_FakeResp):
    """``200 OK`` response whose body dies after *items* were delivered."""

    def __init__(self, items=None, error=None, **kwargs):
        super().__init__(**kwargs)
        self._items = list(items or [])
        self.error = error or requests.ConnectionError("connection dropped")

    def iter_lines(self, decode_unicode=False):
        return _BodyThenFailure(self._items, self.error)

    def iter_content(self, chunk_size=None):
        return _BodyThenFailure(self._items, self.error)


class TestStreamDroppedBeforeFirstChunk:
    """``200 OK`` with a body that never starts is still a failover signal."""

    @pytest.mark.parametrize("entry_point", _STREAM_ENTRY_POINTS)
    def test_dropped_body_is_a_failover_signal(self, entry_point, monkeypatch):
        ep = _endpoint()
        with pytest.raises(ProviderStreamError) as ei:
            _open(
                entry_point,
                ep,
                monkeypatch,
                side_effect=None,
                response=_StreamBodyResp(),
            )
        assert ei.value.status_code == 0
        assert ei.value.error_code == "connection_error"
        assert "connection dropped" in ei.value.message
        ep.unset_model.assert_called_once()

    @pytest.mark.parametrize("entry_point", _STREAM_ENTRY_POINTS)
    def test_body_timeout_keeps_its_label(self, entry_point, monkeypatch):
        with pytest.raises(ProviderStreamError) as ei:
            _open(
                entry_point,
                _endpoint(),
                monkeypatch,
                side_effect=None,
                response=_StreamBodyResp(
                    error=requests.ReadTimeout("Read timed out. (read timeout=5)")
                ),
            )
        assert ei.value.error_code == "timeout"

    def test_empty_body_is_not_a_failure(self, monkeypatch):
        out = _open(
            "stream_openai",
            _endpoint(),
            monkeypatch,
            side_effect=None,
            response=_FakeResp(),
        )
        assert not out

    def test_failure_after_the_first_chunk_stays_an_error_chunk(self, monkeypatch):
        """The stream was already delivered - replaying it is not possible."""
        resp = _StreamBodyResp(items=[b'data: {"x": 1}\n\n'])
        out = _open(
            "stream_openai",
            _endpoint(),
            monkeypatch,
            side_effect=None,
            response=resp,
        )
        assert out[0] == b'data: {"x": 1}\n\n'
        assert b'"error"' in out[1]


class TestLogRequestError:
    def test_no_logger_is_noop(self):
        ep = _endpoint()
        ep.logger = None
        # must not raise
        StreamHandler._log_request_error(ep, ValueError("boom"))

    def test_logs_status_when_available(self):
        ep = _endpoint()
        ep.logger = mock.Mock()
        exc = requests.RequestException("bad")
        exc.response = mock.Mock(status_code=503, text="upstream says no")
        StreamHandler._log_request_error(ep, exc)
        ep.logger.error.assert_called_once()
        args = ep.logger.error.call_args[0]
        assert "HTTP %s" in args[0]
        assert 503 in args[1:]

    def test_logs_message_without_status(self):
        ep = _endpoint()
        ep.logger = mock.Mock()
        StreamHandler._log_request_error(ep, ValueError("boom"))
        ep.logger.error.assert_called_once()
        args = ep.logger.error.call_args[0]
        assert "boom" in args[1:]


class TestForceTextEntryPoints:
    def test_stream_openai_force_text(self, monkeypatch):
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_openai(
                "http://u",
                {},
                "POST",
                {},
                None,
                ep,
                _model("mp", "nm"),
                force_text="hi there",
            )
        )
        assert any(b"hi there" in x for x in out)
        ep.unset_model.assert_called_once()

    def test_stream_ollama_force_text(self, monkeypatch):
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_ollama(
                "http://u",
                {},
                "POST",
                {},
                None,
                ep,
                _model("mp", "nm"),
                force_text="hi there",
            )
        )
        # Ollama-shaped NDJSON force-text chunk
        first = json.loads(out[0].decode())
        assert first["message"]["content"] == "hi there"
        ep.unset_model.assert_called_once()


class TestStreamOpenAitoAnthropic:
    def test_sets_accept_and_passthrough(self, monkeypatch):
        resp = _FakeResp(content=[b"pass-1"])
        patch = _ReqPatch(monkeypatch, response=resp)
        headers = {}
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_openai_to_anthropic(
                "http://u", {"s": 1}, "POST", headers, None, ep, _model()
            )
        )
        assert headers["Accept"] == "text/event-stream"
        assert out == [b"pass-1"]
        assert patch.post.call_args.kwargs["json"] == {"s": 1}
        ep.unset_model.assert_called_once()


# ---------------------------------------------------------------------------
# The remaining edges: the error helpers' own failure paths, the tap-less
# relay, every conversion generator's mid-stream cut, the whole Bedrock
# event-stream path and the Ollama parser's branch soup.
# ---------------------------------------------------------------------------
class _DyingStreamResp:
    """A streaming response whose body dies after the first read."""

    status_code = 200
    reason = "OK"
    url = "http://test.local/api"
    text = ""

    def __init__(self, lines=None, chunks=None):
        self._lines = list(lines or [])
        self._chunks = list(chunks or [])

    def iter_lines(self, decode_unicode=False):
        yield from self._lines
        raise requests.ConnectionError("connection lost mid-stream")

    def iter_content(self, chunk_size=None):
        yield from self._chunks
        raise requests.ConnectionError("connection lost mid-stream")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _bedrock_provider(**overrides):
    fields = {
        "id": "bedrock-1",
        "name": "aws/claude",
        "api_host": "https://bedrock-runtime.local",
        "api_type": "bedrock",
        "api_token": "bk",
        "input_size": 200000,
        "model_path": "anthropic.claude-3-5-sonnet",
        "provider_options": {"region": "eu-central-1"},
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _data_chunks(out):
    return [json.loads(x[5:].decode()) for x in out if x.startswith(b"data: {")]


class TestErrorHelperEdges:
    def test_request_error_message_exploding_text(self):
        class _Exploding:
            @property
            def text(self):
                raise ValueError("text exploded")

        exc = ValueError("base")
        exc.response = _Exploding()
        assert _request_error_message(exc) == "base"

    def test_raise_for_status_exploding_text(self):
        class _Exploding:
            status_code = 400
            reason = "Bad"
            url = "http://test.local/api"

            @property
            def text(self):
                raise ValueError("text exploded")

        with pytest.raises(ProviderStreamError) as ei:
            _raise_for_status(_Exploding())
        assert ei.value.status_code == 400
        assert ei.value.provider_body == ""

    def test_log_request_error_exploding_status(self):
        logged = []

        class _Logger:
            def error(self, fmt, *args):
                logged.append((fmt, args))

        class _ExplodingResponse:
            @property
            def status_code(self):
                raise ValueError("status exploded")

        exc = ValueError("base")
        exc.response = _ExplodingResponse()
        ep = _endpoint()
        ep.logger = _Logger()
        StreamHandler._log_request_error(ep, exc)
        # the status probe blew up: the plain (non-HTTP) message is used
        assert logged and logged[0][0] == "Provider request failed: %s"


class TestStreamAnthropicToOpenAIEdges:
    def test_no_provider_relays_tapless_lines(self, monkeypatch):
        lines = [
            b"event: content_block_delta",
            b"",
            (
                b'data: {"type": "content_block_delta",'
                b' "delta": {"type": "text_delta", "text": "hi"}}'
            ),
            b"data: [DONE]",
        ]
        _ReqPatch(monkeypatch, response=_FakeResp(lines=lines))
        headers = {}
        out = _consume(
            StreamHandler().stream_anthropic_to_openai(
                "http://u", {}, "POST", headers, None, _endpoint(), None
            )
        )
        assert headers["Accept"] == "text/event-stream"
        assert b"data: [DONE]\n\n" in out
        content = _data_chunks(out)
        assert content[0]["choices"][0]["delta"]["content"] == "hi"

    def test_request_failure_is_pre_content(self, monkeypatch):
        _ReqPatch(monkeypatch, side_effect=requests.ConnectionError("down"))
        with pytest.raises(ProviderStreamError):
            _consume(
                StreamHandler().stream_anthropic_to_openai(
                    "http://u", {}, "POST", {}, None, _endpoint(), _model()
                )
            )

    def test_blank_and_broken_lines_are_skipped(self, monkeypatch):
        lines = [
            b"",
            b"data: not-json",
            (
                b'data: {"type": "content_block_delta",'
                b' "delta": {"type": "text_delta", "text": "x"}}'
            ),
        ]
        _ReqPatch(monkeypatch, response=_FakeResp(lines=lines))
        out = _consume(
            StreamHandler().stream_anthropic_to_openai(
                "http://u", {}, "POST", {}, None, _endpoint(), _model()
            )
        )
        content = _data_chunks(out)
        assert content[0]["choices"][0]["delta"]["content"] == "x"

    def test_midstream_failure_becomes_error_chunk(self, monkeypatch):
        resp = _DyingStreamResp(
            lines=[
                (
                    b'data: {"type": "content_block_delta",'
                    b' "delta": {"type": "text_delta", "text": "x"}}'
                )
            ]
        )
        _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_anthropic_to_openai(
                "http://u", {}, "POST", {}, None, ep, _model()
            )
        )
        assert len(out) == 2
        assert json.loads(out[-1][5:].decode())["error"]
        ep.unset_model.assert_called_once()


class TestStreamVertexToOpenAIEdges:
    def test_force_text_branch(self, monkeypatch):
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_vertex_to_openai(
                "http://u",
                {},
                "POST",
                {},
                None,
                ep,
                _model("mp", "nm"),
                force_text="forced",
            )
        )
        parsed = json.loads(out[0][5:].decode())
        assert parsed["choices"][0]["delta"]["content"] == "forced"
        assert out[-1] == b"data: [DONE]\n\n"
        ep.unset_model.assert_called_once()

    def test_blank_non_data_and_broken_lines(self, monkeypatch):
        lines = [
            b"",
            b"event: message",
            b"data: not-json",
            b'data: {"candidates": [{"content": {"parts": [{"text": "he"}]}}]}',
            b"data: [DONE]",
        ]
        _ReqPatch(monkeypatch, response=_FakeResp(lines=lines))
        out = _consume(
            StreamHandler().stream_vertex_to_openai(
                "http://u", {}, "POST", {}, None, _endpoint(), _model("mp", "nm")
            )
        )
        chunks = _data_chunks(out)
        assert chunks[0]["choices"][0]["delta"]["content"] == "he"
        # no finishReason in the stream: the native [DONE] is relayed in
        # the loop, then the post-loop flush closes the stream
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert out[-2] == b"data: [DONE]\n\n"


class TestStreamBedrockToOpenAI:
    def test_full_stream_conversion(self, monkeypatch):
        frames = b"".join(
            [
                _frame_with_crc(
                    "contentBlockDelta",
                    {"contentBlockIndex": 0, "delta": {"text": "Hel"}},
                ),
                _frame_with_crc(
                    "contentBlockDelta",
                    {"contentBlockIndex": 0, "delta": {"text": "lo"}},
                ),
                _frame_with_crc("messageStop", {"stopReason": "end_turn"}),
                _frame_with_crc(
                    "metadata",
                    {
                        "usage": {
                            "inputTokens": 3,
                            "outputTokens": 4,
                            "totalTokens": 7,
                        }
                    },
                ),
            ]
        )
        patch = _ReqPatch(monkeypatch, response=_FakeResp(content=[frames]))
        ep = _endpoint()
        headers = {"Authorization": "Bearer bk"}
        out = _consume(
            StreamHandler().stream_bedrock_to_openai(
                "http://u",
                {"m": 1},
                "POST",
                headers,
                None,
                ep,
                _bedrock_provider(),
            )
        )
        kwargs = patch.request.call_args.kwargs
        # the body is serialised once and signed as data, never json=
        assert (
            kwargs["data"]
            == json.dumps({"m": 1}, sort_keys=True, separators=(",", ":")).encode()
        )
        assert kwargs["stream"] is True
        assert kwargs["headers"]["Content-Type"] == "application/json"
        assert kwargs["headers"]["Accept"] == "application/vnd.amazon.eventstream"
        chunks = _data_chunks(out)
        assert chunks[0]["choices"][0]["delta"] == {
            "role": "assistant",
            "content": "Hel",
        }
        assert chunks[1]["choices"][0]["delta"] == {"content": "lo"}
        final = chunks[2]
        assert final["choices"][0]["finish_reason"] == "stop"
        assert final["usage"]["prompt_tokens"] == 3
        assert final["usage"]["completion_tokens"] == 4
        assert len(chunks) == 3
        assert out[-1] == b"data: [DONE]\n\n"
        ep.unset_model.assert_called_once()

    def test_force_text_branch(self, monkeypatch):
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_bedrock_to_openai(
                "http://u",
                {},
                "POST",
                {},
                None,
                ep,
                _bedrock_provider(),
                force_text="f",
            )
        )
        assert (
            json.loads(out[0][5:].decode())["choices"][0]["delta"]["content"] == "f"
        )
        assert out[-1] == b"data: [DONE]\n\n"
        ep.unset_model.assert_called_once()

    def test_provider_none_defaults_to_bedrock(self, monkeypatch):
        frames = _frame_with_crc("contentBlockDelta", {"delta": {"text": "x"}})
        _ReqPatch(monkeypatch, response=_FakeResp(content=[frames]))
        sign = mock.Mock(return_value={})
        monkeypatch.setattr(
            sh.ApiTypesDispatcher,
            "sign_request",
            classmethod(lambda cls, *a, **k: sign(*a, **k)),
        )
        out = _consume(
            StreamHandler().stream_bedrock_to_openai(
                "http://u", {}, "POST", {}, None, _endpoint(), None
            )
        )
        assert sign.call_args.args[0] == "bedrock"
        chunks = _data_chunks(out)
        assert chunks[0]["model"] == ""

    def test_bad_crc_becomes_stream_error(self, monkeypatch):
        bad = _frame_with_crc(
            "contentBlockDelta",
            {"delta": {"text": "x"}},
            crc_of=lambda rest, end: 0xABCDEF01,
        )
        _ReqPatch(monkeypatch, response=_FakeResp(content=[bad]))
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_bedrock_to_openai(
                "http://u", {}, "POST", {}, None, ep, _bedrock_provider()
            )
        )
        # the client already got the frame read attempt: an error chunk,
        # no flush and no [DONE]
        assert len(out) == 1
        assert json.loads(out[0][5:].decode())["error"]
        ep.unset_model.assert_called_once()

    def test_request_failure_is_pre_content(self, monkeypatch):
        _ReqPatch(monkeypatch, side_effect=requests.ConnectionError("down"))
        with pytest.raises(ProviderStreamError):
            _consume(
                StreamHandler().stream_bedrock_to_openai(
                    "http://u",
                    {},
                    "POST",
                    {},
                    None,
                    _endpoint(),
                    _bedrock_provider(),
                )
            )

    def test_5xx_is_pre_content(self, monkeypatch):
        _ReqPatch(monkeypatch, response=_FakeResp(status_code=500, text="boom"))
        with pytest.raises(ProviderStreamError):
            _consume(
                StreamHandler().stream_bedrock_to_openai(
                    "http://u",
                    {},
                    "POST",
                    {},
                    None,
                    _endpoint(),
                    _bedrock_provider(),
                )
            )

    def test_midstream_cut_becomes_error_chunk(self, monkeypatch):
        frames = _frame_with_crc("contentBlockDelta", {"delta": {"text": "x"}})
        resp = _DyingStreamResp(chunks=[frames])
        _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_bedrock_to_openai(
                "http://u", {}, "POST", {}, None, ep, _bedrock_provider()
            )
        )
        assert len(out) == 2
        assert json.loads(out[-1][5:].decode())["error"]
        ep.unset_model.assert_called_once()


class TestStreamOpenAItoOllamaError:
    def test_midstream_failure_becomes_error_line(self, monkeypatch):
        resp = _DyingStreamResp(
            lines=[b'data: {"choices": [{"delta": {"content": "h"}}]}']
        )
        _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_openai_to_ollama(
                "http://u", {}, "POST", {}, None, ep, _model()
            )
        )
        first = json.loads(out[0].decode())
        assert first["message"]["content"] == "h"
        # the NDJSON error line carries no SSE framing
        assert not out[-1].startswith(b"data:")
        assert json.loads(out[-1].decode())["error"]
        ep.unset_model.assert_called_once()


class TestStreamOllamatoOpenAIEdges:
    def test_force_text_is_eager(self, monkeypatch):
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_ollama_to_openai(
                "http://u",
                {},
                "POST",
                {},
                None,
                ep,
                _model("mp", "nm"),
                force_text="forced",
            )
        )
        parsed = json.loads(out[0][5:].decode())
        assert parsed["choices"][0]["delta"]["content"] == "forced"
        assert out[-1] == b"data: [DONE]\n\n"
        ep.unset_model.assert_called_once()

    def test_blank_line_skipped(self, monkeypatch):
        resp = _FakeResp(
            lines=[b"", json.dumps({"message": {"content": "h"}}).encode()]
        )
        _ReqPatch(monkeypatch, response=resp)
        out = _consume(
            StreamHandler().stream_ollama_to_openai(
                "http://u", {}, "POST", {}, None, _endpoint(), _model()
            )
        )
        first = json.loads(out[0][5:].decode())
        assert first["choices"][0]["delta"]["content"] == "h"

    def test_midstream_failure_becomes_error_chunk(self, monkeypatch):
        resp = _DyingStreamResp(
            lines=[json.dumps({"message": {"content": "h"}}).encode()]
        )
        _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_ollama_to_openai(
                "http://u", {}, "POST", {}, None, ep, _model()
            )
        )
        assert len(out) == 2
        assert json.loads(out[-1][5:].decode())["error"]
        ep.unset_model.assert_called_once()


class TestStreamOpenAItoLMStudioEdges:
    def test_string_delta_normalised(self, monkeypatch):
        resp = _FakeResp(lines=[b'data: {"choices": [{"delta": "oops"}]}'])
        _ReqPatch(monkeypatch, response=resp)
        out = _consume(
            StreamHandler().stream_openai_to_lmstudio(
                "http://u", {}, "POST", {}, None, _endpoint(), _model("mp", "nm")
            )
        )
        chunk = json.loads(out[0][5:].decode())
        # a non-dict delta collapses to {} and then earns the role
        assert chunk["choices"][0]["delta"] == {"role": "assistant"}

    def test_blank_line_skipped(self, monkeypatch):
        resp = _FakeResp(
            lines=[
                b"",
                b'data: {"choices": [{"delta": {"content": "x"}}]}',
            ]
        )
        _ReqPatch(monkeypatch, response=resp)
        out = _consume(
            StreamHandler().stream_openai_to_lmstudio(
                "http://u", {}, "POST", {}, None, _endpoint(), _model()
            )
        )
        chunk = json.loads(out[0][5:].decode())
        assert chunk["choices"][0]["delta"]["content"] == "x"

    def test_midstream_failure_becomes_error_chunk(self, monkeypatch):
        resp = _DyingStreamResp(
            lines=[b'data: {"choices": [{"delta": {"content": "x"}}]}']
        )
        _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_openai_to_lmstudio(
                "http://u", {}, "POST", {}, None, ep, _model()
            )
        )
        assert len(out) == 2
        assert json.loads(out[-1][5:].decode())["error"]
        ep.unset_model.assert_called_once()


class TestStreamOllamaToLMStudioEdges:
    def test_blank_line_skipped(self, monkeypatch):
        resp = _FakeResp(
            lines=[b"", json.dumps({"message": {"content": "x"}}).encode()]
        )
        _ReqPatch(monkeypatch, response=resp)
        out = _consume(
            StreamHandler().stream_ollama_to_lmstudio(
                "http://u", {}, "POST", {}, None, _endpoint(), _model()
            )
        )
        chunk = json.loads(out[0][5:].decode())
        assert chunk["choices"][0]["delta"]["content"] == "x"

    def test_midstream_failure_becomes_error_chunk(self, monkeypatch):
        resp = _DyingStreamResp(
            lines=[json.dumps({"message": {"content": "x"}}).encode()]
        )
        _ReqPatch(monkeypatch, response=resp)
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_ollama_to_lmstudio(
                "http://u", {}, "POST", {}, None, ep, _model()
            )
        )
        assert len(out) == 2
        assert json.loads(out[-1][5:].decode())["error"]
        ep.unset_model.assert_called_once()


class TestParseOllamaStreamEdges:
    def test_every_branch(self):
        lines = [
            b"",  # blank: skipped
            b"\xff\xfe",  # undecodable: skipped
            b'data: {"usage": {"prompt_tokens": 5, "completion_tokens": 2}}',
            b'data: {"choices": [{"delta": "strdelta"}]}',
            b"garbage",
            b'{"usage": {"prompt_tokens": 1}}',
            b'{"choices": [{"delta": {"content": "nd"}}]}',
            b'{"choices": [{"delta": "ndstr"}]}',
            b'{"choices": [{"delta": {"content": "fin"},'
            b' "finish_reason": "stop"}]}',
            b"data: [DONE]",  # already done: skipped
        ]
        out = list(
            StreamHandler()._parse_ollama_stream(
                _FakeResp(lines=lines), _model("mp", "nm")
            )
        )
        assert json.loads(out[0].decode())["message"]["content"] == "strdelta"
        assert out[1] == b"garbage\n"
        # the bare usage event has no choices and no done: echoed verbatim
        assert json.loads(out[2].decode()) == {"usage": {"prompt_tokens": 1}}
        assert json.loads(out[3].decode())["message"]["content"] == "nd"
        assert json.loads(out[4].decode())["message"]["content"] == "ndstr"
        assert json.loads(out[5].decode())["message"]["content"] == "fin"
        done = json.loads(out[6].decode())
        assert done["done"] is True
        assert done["prompt_eval_count"] == 1
        assert len(out) == 7


class TestStreamLMStudioForceText:
    def test_force_text_branch(self, monkeypatch):
        ep = _endpoint()
        out = _consume(
            StreamHandler().stream_lmstudio(
                "http://u",
                {},
                "POST",
                {},
                None,
                ep,
                _model("mp", "nm"),
                force_text="forced",
            )
        )
        chunks = _data_chunks(out)
        assert chunks[0]["choices"][0]["delta"] == {
            "role": "assistant",
            "content": "forced",
        }
        assert chunks[1]["choices"][0]["finish_reason"] == "stop"
        assert out[-1] == b"data: [DONE]\n\n"
        ep.unset_model.assert_called_once()


class TestStreamBedrockInbandFinish:
    def test_inband_finish_reason_skips_the_flush(self, monkeypatch):
        frames = _frame_with_crc("contentBlockDelta", {"delta": {"text": "x"}})
        _ReqPatch(monkeypatch, response=_FakeResp(content=[frames]))

        class _FinishyFromBedrock:
            @staticmethod
            def new_stream_ctx(model=""):
                return {}

            @staticmethod
            def convert_event(event_type, event, ctx):
                # a converter that ends the stream in-band
                return {
                    "id": "chatcmpl-x",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "x"},
                            "finish_reason": "stop",
                        }
                    ],
                }

            @staticmethod
            def flush(ctx):
                raise AssertionError(
                    "flush must not run when finish went out in-band"
                )

        monkeypatch.setattr(sh.BedrockConverters, "FromBedrock", _FinishyFromBedrock)
        out = _consume(
            StreamHandler().stream_bedrock_to_openai(
                "http://u",
                {},
                "POST",
                {},
                None,
                _endpoint(),
                _bedrock_provider(),
            )
        )
        assert len(out) == 2
        assert out[-1] == b"data: [DONE]\n\n"


class TestResolveStreamTypeEdges:
    def test_lmstudio_provider_to_openai_endpoint(self):
        result = StreamHandler.resolve_stream_type(
            ["openai"], SimpleNamespace(api_type="lmstudio")
        )
        assert result == StreamConversion.OPENAI

    def test_anthropic_endpoint_with_openai_provider_passthroughs(self):
        # "anthropic" is itself OpenAI-compatible, so the passthrough arm
        # wins and the stream is relayed untouched
        result = StreamHandler.resolve_stream_type(
            ["anthropic"], SimpleNamespace(api_type="openai")
        )
        assert result == StreamConversion.OPENAI

    def test_anthropic_conversion_when_not_compatible(self, monkeypatch):
        # with anthropic out of the compatibility list the dedicated
        # conversion arm is the only one left standing
        monkeypatch.setattr(sh, "OPENAI_COMPATIBLE_PROVIDERS", ["openai"])
        result = StreamHandler.resolve_stream_type(
            ["anthropic"], SimpleNamespace(api_type="openai")
        )
        assert result == StreamConversion.OPENAI_TO_ANTHROPIC

    def test_bedrock_provider_to_openai_endpoint(self):
        result = StreamHandler.resolve_stream_type(
            ["openai"], SimpleNamespace(api_type="bedrock")
        )
        assert result == StreamConversion.BEDROCK_TO_OPENAI
