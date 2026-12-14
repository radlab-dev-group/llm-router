"""
Tests for :mod:`llm_router_api.core.usage_tap` — the sniffing side of token
accounting for streams.

Three things have to hold, and each one is a way to lose the numbers: the tap
has to understand every provider's shape of ``usage``, it has to survive bytes
that arrive in arbitrary pieces (a chunk boundary can land inside the JSON),
and it has to report **exactly once** per stream — a tap closed twice, or one
that never closes, either double‑bills the key or loses the month.
"""

from __future__ import annotations

import os

os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from typing import Any, Iterator, List, Optional  # noqa: E402

from llm_router_api.core.usage import ANONYMOUS_KEY_ID  # noqa: E402
from llm_router_api.core.usage_tap import (  # noqa: E402
    MAX_BUFFER_BYTES,
    UsageTap,
    extract_usage,
)


class _Reporter:
    """Stands in for :class:`~llm_router_api.core.usage.UsageReporter`."""

    def __init__(self, broken: bool = False) -> None:
        self.calls: List[tuple] = []
        self.broken = broken

    def record(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
    ) -> None:
        if self.broken:
            raise RuntimeError("ledger blew up")
        self.calls.append((prompt_tokens, completion_tokens, cached_tokens))


class _Provider:
    """The attributes :meth:`UsageTap.build` reads off an ``ApiModel``."""

    def __init__(
        self, api_type: str = "openai", provider_options: Any = None
    ) -> None:
        self.api_type = api_type
        self.name = "gpt-4o"
        self.id = "provider-1"
        self.provider_options = (
            provider_options if provider_options is not None else {}
        )


class _Endpoint:
    """Exposes metrics like the real endpoints do."""

    def _get_router_metrics(self) -> Any:
        return None


class _BrokenEndpoint:
    def _get_router_metrics(self) -> Any:
        raise RuntimeError("no metrics here")


class _Response:
    """Minimal stand‑in for ``requests.Response``."""

    def __init__(self, *lines: bytes) -> None:
        self._lines: List[bytes] = list(lines)
        self.status_code = 200
        self.entered = 0
        self.exited = 0
        self.closed = 0

    def __enter__(self) -> "_Response":
        self.entered += 1
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.exited += 1
        self.closed += 1

    def close(self) -> None:
        self.closed += 1

    def __iter__(self) -> Iterator[bytes]:
        return iter(self._lines)

    def iter_lines(self, **kwargs: Any) -> Iterator[bytes]:
        return iter(self._lines)

    def iter_content(
        self, chunk_size: Optional[int] = 1, **kwargs: Any
    ) -> Iterator[bytes]:
        if chunk_size is None:
            return iter(self._lines)
        return iter(_chunks(b"".join(self._lines), chunk_size))


def _chunks(payload: bytes, size: int) -> Iterator[bytes]:
    """Split *payload* into *size*‑byte pieces."""
    for start in range(0, len(payload), size):
        yield payload[start : start + size]


def _tap(
    reporter: Optional[_Reporter] = None,
    api_type: str = "openai",
    inject_usage: bool = False,
) -> UsageTap:
    """Build a bare tap (no ``build()``, no constants involved)."""
    return UsageTap(
        reporter=reporter if reporter is not None else _Reporter(),
        api_type=api_type,
        inject_usage=inject_usage,
    )


# ---------------------------------------------------------------------------
# extract_usage — one provider dialect at a time.
# ---------------------------------------------------------------------------
class TestExtractUsage:
    """``extract_usage`` reads the five provider shapes."""

    def test_openai(self):
        obj = {"usage": {"prompt_tokens": 11, "completion_tokens": 7}}
        assert extract_usage(obj) == (11, 7, None, None)

    def test_openai_with_total(self):
        obj = {"usage": {"prompt_tokens": 11, "completion_tokens": 7, "total": 0}}
        obj["usage"]["total_tokens"] = 18
        assert extract_usage(obj) == (11, 7, 18, None)

    def test_anthropic_input_tokens(self):
        obj = {"usage": {"input_tokens": 20, "output_tokens": 5}}
        assert extract_usage(obj) == (20, 5, None, None)

    def test_bedrock_camel_case(self):
        obj = {"usage": {"inputTokens": 30, "outputTokens": 12, "totalTokens": 42}}
        assert extract_usage(obj) == (30, 12, 42, None)

    def test_vertex_usage_metadata(self):
        obj = {
            "usageMetadata": {
                "promptTokenCount": 4,
                "candidatesTokenCount": 9,
                "totalTokenCount": 13,
            }
        }
        assert extract_usage(obj) == (4, 9, 13, None)

    def test_ollama_counters(self):
        obj = {"response": "hi", "prompt_eval_count": 8, "eval_count": 3}
        assert extract_usage(obj) == (8, 3, None, None)

    def test_ollama_partial(self):
        assert extract_usage({"prompt_eval_count": 8}) == (8, None, None, None)

    def test_no_usage_at_all(self):
        assert extract_usage({"id": "chatcmpl-1", "choices": []}) == (
            None,
            None,
            None,
            None,
        )

    def test_non_dict_is_ignored(self):
        for obj in (None, "usage", 7, [1, 2]):
            assert extract_usage(obj) == (None, None, None, None)

    def test_usage_that_is_not_an_object(self):
        assert extract_usage({"usage": None}) == (None, None, None, None)

    def test_strings_are_coerced(self):
        obj = {"usage": {"prompt_tokens": "11", "completion_tokens": "7"}}
        assert extract_usage(obj) == (11, 7, None, None)

    def test_garbage_values_are_dropped(self):
        obj = {"usage": {"prompt_tokens": "many", "completion_tokens": {}}}
        assert extract_usage(obj) == (None, None, None, None)

    def test_negative_is_dropped(self):
        obj = {"usage": {"prompt_tokens": -1, "completion_tokens": 0}}
        assert extract_usage(obj) == (None, 0, None, None)

    def test_bool_is_not_a_count(self):
        obj = {"usage": {"prompt_tokens": True}}
        assert extract_usage(obj) == (None, None, None, None)

    def test_openai_wins_over_ollama(self):
        obj = {"usage": {"prompt_tokens": 11}, "prompt_eval_count": 999}
        assert extract_usage(obj) == (11, None, None, None)

    def test_responses_api_completed_nested_usage(self):
        obj = {
            "type": "response.completed",
            "sequence_number": 7,
            "response": {
                "id": "resp_1",
                "object": "response",
                "status": "completed",
                "usage": {
                    "input_tokens": 120,
                    "output_tokens": 45,
                    "total_tokens": 165,
                },
            },
        }
        assert extract_usage(obj) == (120, 45, 165, None)

    def test_responses_api_incomplete_nested_usage(self):
        obj = {
            "type": "response.incomplete",
            "response": {"usage": {"input_tokens": 80, "output_tokens": 10}},
        }
        assert extract_usage(obj) == (80, 10, None, None)

    def test_responses_api_null_nested_usage(self):
        obj = {"type": "response.created", "response": {"usage": None}}
        assert extract_usage(obj) == (None, None, None, None)


# ---------------------------------------------------------------------------
# extract_usage — the cached part of the prompt, one vendor at a time.
# ---------------------------------------------------------------------------
class TestExtractCachedUsage:
    """``extract_usage`` reads the cache counts out of every shape."""

    def test_openai_cached_tokens(self):
        obj = {
            "usage": {
                "prompt_tokens": 36,
                "completion_tokens": 7,
                "prompt_tokens_details": {"cached_tokens": 32},
            }
        }
        assert extract_usage(obj) == (36, 7, None, 32)

    def test_responses_cached_tokens_are_nested(self):
        obj = {
            "type": "response.completed",
            "response": {
                "usage": {
                    "input_tokens": 120,
                    "output_tokens": 45,
                    "input_tokens_details": {"cached_tokens": 64},
                }
            },
        }
        assert extract_usage(obj) == (120, 45, None, 64)

    def test_anthropic_cache_sits_beside_the_input(self):
        """Anthropic's cached tokens are not part of ``input_tokens``."""
        obj = {
            "usage": {
                "input_tokens": 4,
                "cache_read_input_tokens": 300,
                "cache_creation_input_tokens": 20,
                "output_tokens": 9,
            }
        }
        assert extract_usage(obj) == (324, 9, None, 300)

    def test_anthropic_cache_read_alone(self):
        obj = {"usage": {"input_tokens": 4, "cache_read_input_tokens": 300}}
        assert extract_usage(obj) == (304, None, None, 300)

    def test_gemini_cached_tokens_count(self):
        obj = {
            "usageMetadata": {
                "promptTokenCount": 40,
                "candidatesTokenCount": 9,
                "cachedTokensCount": 32,
            }
        }
        assert extract_usage(obj) == (40, 9, None, 32)

    def test_bedrock_cache_read_is_camel_case(self):
        obj = {
            "usage": {
                "inputTokens": 30,
                "outputTokens": 12,
                "cacheReadInputTokens": 16,
            }
        }
        assert extract_usage(obj) == (30, 12, None, 16)

    def test_cached_garbage_is_dropped(self):
        obj = {
            "usage": {
                "prompt_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": "many"},
            }
        }
        assert extract_usage(obj) == (5, None, None, None)


# ---------------------------------------------------------------------------
# feed — raw bytes, in whatever pieces they arrive.
# ---------------------------------------------------------------------------
class TestFeed:
    """``feed`` reassembles lines and ignores everything that cannot carry usage."""

    def test_sse_data_line(self):
        tap = _tap()
        tap.feed(
            b'data: {"choices":[{"delta":{}}],'
            b'"usage":{"prompt_tokens":11,"completion_tokens":7}}\n\n'
        )
        assert tap.totals == (11, 7, None, None)

    def test_ndjson_trailing_comma(self):
        tap = _tap()
        tap.feed(b'{"response":"hi","prompt_eval_count":8,"eval_count":3},\n')
        assert tap.totals == (8, 3, None, None)

    def test_line_split_across_chunks(self):
        tap = _tap()
        payload = b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n\n'
        for index in range(len(payload)):
            tap.feed(payload[index : index + 1])
        assert tap.totals == (11, 7, None, None)

    def test_two_lines_in_one_chunk(self):
        tap = _tap()
        tap.feed(
            b'data: {"usage":{"prompt_tokens":1}}\n'
            b'data: {"usage":{"completion_tokens":2}}\n'
        )
        assert tap.totals == (1, 2, None, None)

    def test_str_chunks_are_accepted(self):
        tap = _tap()
        tap.feed('data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n')
        assert tap.totals == (11, 7, None, None)

    def test_lines_without_a_marker_are_not_parsed(self):
        tap = _tap()
        tap.feed(b'data: {"choices":[{"delta":{"content":"a usage note"}}]}\n\n')
        tap.feed(b"data: [DONE]\n\n")
        tap.feed(b"")
        assert tap.totals == (None, None, None, None)

    def test_broken_json_is_survivable(self):
        tap = _tap()
        tap.feed(b'data: {"usage":{"prompt_tk\n')
        tap.feed(b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n')
        assert tap.totals == (11, 7, None, None)

    def test_a_huge_line_is_dropped_not_buffered(self):
        tap = _tap()
        tap.feed(b'{"usage":' + b"1" * (MAX_BUFFER_BYTES + 1))
        assert tap._buffer == b""
        assert tap._overflow is True
        tap.feed(b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n')
        assert tap.totals == (11, 7, None, None)

    def test_cumulative_values_keep_the_largest(self):
        tap = _tap()
        tap.feed(
            b'data: {"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":9}}\n'
        )
        tap.feed(
            b'data: {"usageMetadata":{"promptTokenCount":4,"candidatesTokenCount":3}}\n'
        )
        assert tap.totals == (4, 9, None, None)

    def test_cached_tokens_ride_along(self):
        tap = _tap()
        tap.feed(
            b'data: {"usage":{"prompt_tokens":36,"completion_tokens":7,'
            b'"prompt_tokens_details":{"cached_tokens":32}}}\n'
        )
        assert tap.totals == (36, 7, None, 32)

    def test_cached_keeps_the_largest(self):
        tap = _tap()
        tap.feed(
            b'data: {"usage":{"prompt_tokens":10,'
            b'"prompt_tokens_details":{"cached_tokens":8}}}\n'
        )
        tap.feed(
            b'data: {"usage":{"prompt_tokens":10,'
            b'"prompt_tokens_details":{"cached_tokens":3}}}\n'
        )
        assert tap.totals == (10, None, None, 8)

    def test_feed_after_close_is_ignored(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.feed(b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n')
        tap.close()
        tap.feed(b'data: {"usage":{"prompt_tokens":99,"completion_tokens":99}}\n')
        assert tap.totals == (11, 7, None, None)
        assert reporter.calls == [(11, 7, 0)]


# ---------------------------------------------------------------------------
# feed_event — Bedrock's binary frames.
# ---------------------------------------------------------------------------
class TestFeedEvent:
    """Only the ``metadata`` frame of a Bedrock event stream carries usage."""

    def test_metadata_frame(self):
        tap = _tap()
        tap.feed_event(
            "metadata", {"usage": {"inputTokens": 30, "outputTokens": 12}}
        )
        assert tap.totals == (30, 12, None, None)

    def test_other_events_are_ignored(self):
        tap = _tap()
        tap.feed_event("chunkBytes", b"some bytes")
        tap.feed_event("messageStop", {"stopReason": "end_turn"})
        assert tap.totals == (None, None, None, None)

    def test_frame_after_close_is_ignored(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.feed_event("metadata", {"usage": {"inputTokens": 30}})
        tap.close()
        tap.feed_event("metadata", {"usage": {"inputTokens": 999}})
        assert tap.totals == (30, None, None, None)


# ---------------------------------------------------------------------------
# close — the reporting side.
# ---------------------------------------------------------------------------
class TestClose:
    """One stream, one report — whatever happened on the way out."""

    def test_reports_the_accumulated_counts(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.feed(b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n')
        tap.close()
        assert reporter.calls == [(11, 7, 0)]

    def test_reports_exactly_once(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.feed(b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n')
        tap.close()
        tap.close()
        assert len(reporter.calls) == 1

    def test_an_empty_stream_reports_nothing(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.close()
        assert reporter.calls == []

    def test_a_failover_attempt_reports_nothing(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.feed(b'data: {"choices":[]}\n')
        tap.close()
        assert reporter.calls == []

    def test_total_only_is_attributed_to_the_completion(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.feed(b'{"usage":{"totalTokens":42}}\n')
        tap.close()
        assert reporter.calls == [(0, 42, 0)]

    def test_prompt_only(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.feed(b'{"usage":{"inputTokens":30}}\n')
        tap.close()
        assert reporter.calls == [(30, 0, 0)]

    def test_a_broken_reporter_does_not_break_the_stream(self):
        tap = _tap(_Reporter(broken=True))
        tap.feed(b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n')
        tap.close()

    def test_responses_api_sse_stream_reports_nested_usage(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.feed(
            b"event: response.created\n"
            b'data: {"type":"response.created","response":{"id":"resp_1"}}\n\n'
            b"event: response.output_text.delta\n"
            b'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
            b"event: response.completed\n"
            b'data: {"type":"response.completed","response":{"id":"resp_1",'
            b'"status":"completed","usage":{"input_tokens":250,'
            b'"output_tokens":50,"total_tokens":300}}}\n\n'
        )
        tap.close()
        assert reporter.calls == [(250, 50, 0)]

    def test_close_flushes_trailing_line_without_newline(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.feed(
            b'data: {"type":"response.completed",'
            b'"response":{"usage":{"input_tokens":15,"output_tokens":5}}}'
        )
        tap.close()
        assert reporter.calls == [(15, 5, 0)]

    def test_reports_the_cached_count(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        tap.feed(
            b'data: {"usage":{"prompt_tokens":36,"completion_tokens":7,'
            b'"prompt_tokens_details":{"cached_tokens":32}}}\n'
        )
        tap.close()
        assert reporter.calls == [(36, 7, 32)]

    def test_an_anthropic_stream_sums_the_cache_into_the_prompt(self):
        reporter = _Reporter()
        tap = _tap(reporter, api_type="anthropic")
        tap.feed(
            b"event: message_start\n"
            b'data: {"type":"message_start","message":{"usage":'
            b'{"input_tokens":4,"cache_read_input_tokens":300,'
            b'"cache_creation_input_tokens":20}}}\n\n'
            b"event: message_delta\n"
            b'data: {"type":"message_delta","usage":{"output_tokens":9}}\n\n'
        )
        tap.close()
        assert reporter.calls == [(324, 9, 300)]


# ---------------------------------------------------------------------------
# prepare_payload — asking the provider for the numbers.
# ---------------------------------------------------------------------------
class TestPreparePayload:
    """``stream_options.include_usage`` goes in, and only where it is understood."""

    def test_injected_for_an_openai_stream(self):
        payload = {"model": "gpt-4o", "messages": [], "stream": True}
        prepared = _tap(api_type="openai", inject_usage=True).prepare_payload(
            payload
        )
        assert prepared["stream_options"] == {"include_usage": True}

    def test_the_caller_dict_is_not_mutated(self):
        payload = {"model": "gpt-4o", "messages": [], "stream": True}
        prepared = _tap(api_type="openai", inject_usage=True).prepare_payload(
            payload
        )
        assert "stream_options" not in payload
        assert prepared is not payload

    def test_a_vllm_stream_gets_it_too(self):
        payload = {"model": "m", "stream": True}
        prepared = _tap(api_type="vllm", inject_usage=True).prepare_payload(payload)
        assert prepared["stream_options"]["include_usage"] is True

    def test_azure_openai_stream_gets_it_too(self):
        payload = {"model": "m", "stream": True}
        prepared = _tap(api_type="azure_openai", inject_usage=True).prepare_payload(
            payload
        )
        assert prepared["stream_options"]["include_usage"] is True

    def test_an_anthropic_stream_is_left_alone(self):
        payload = {"model": "claude", "stream": True}
        prepared = _tap(api_type="anthropic", inject_usage=False).prepare_payload(
            payload
        )
        assert prepared is payload

    def test_a_non_streaming_request_is_left_alone(self):
        payload = {"model": "gpt-4o", "stream": False}
        prepared = _tap(api_type="openai", inject_usage=True).prepare_payload(
            payload
        )
        assert prepared is payload

    def test_a_missing_stream_flag_is_left_alone(self):
        payload = {"model": "gpt-4o"}
        prepared = _tap(api_type="openai", inject_usage=True).prepare_payload(
            payload
        )
        assert prepared is payload

    def test_an_explicit_stream_options_wins(self):
        payload = {
            "model": "gpt-4o",
            "stream": True,
            "stream_options": {"include_usage": False, "x": 1},
        }
        prepared = _tap(api_type="openai", inject_usage=True).prepare_payload(
            payload
        )
        assert prepared is payload
        assert prepared["stream_options"]["include_usage"] is False

    def test_responses_payload_with_input_is_left_alone(self):
        payload = {"model": "gpt-4o", "input": "hello", "stream": True}
        prepared = _tap(api_type="openai", inject_usage=True).prepare_payload(
            payload
        )
        assert prepared is payload
        assert "stream_options" not in prepared


# ---------------------------------------------------------------------------
# _TappedResponse — the proxy on the wire.
# ---------------------------------------------------------------------------
class TestTappedResponse:
    """The proxy relays bytes to the tap and every other attribute through."""

    def test_attributes_pass_through(self):
        response = _Response()
        wrapped = _tap().wrap(response)
        assert wrapped.status_code == 200

    def test_wrapping_nothing_returns_nothing(self):
        assert _tap().wrap(None) is None

    def test_iter_lines_feeds_the_tap(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        response = _Response(
            b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n'
        )
        wrapped = tap.wrap(response)
        assert len(list(wrapped.iter_lines())) == 1
        wrapped.__exit__(None, None, None)
        assert reporter.calls == [(11, 7, 0)]

    def test_iter_content_feeds_the_tap(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        line = b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n\n'
        response = _Response(line)
        wrapped = tap.wrap(response)
        collected = list(wrapped.iter_content(chunk_size=7))
        assert b"".join(collected) == line
        assert len(collected) > 1, "the chunk really has to be split"
        wrapped.__exit__(None, None, None)
        assert reporter.calls == [(11, 7, 0)]

    def test_raw_iteration_feeds_the_tap(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        response = _Response(b'{"usage":{"prompt_tokens":11}}\n')
        assert [chunk for chunk in tap.wrap(response)] == [
            b'{"usage":{"prompt_tokens":11}}\n'
        ]
        tap.close()
        assert reporter.calls == [(11, 0, 0)]

    def test_context_manager_closes_both(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        response = _Response(
            b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n'
        )
        with tap.wrap(response) as wrapped:
            list(wrapped.iter_lines())
        assert (response.entered, response.exited) == (1, 1)
        assert reporter.calls == [(11, 7, 0)]

    def test_a_failure_mid_stream_still_reports(self):
        reporter = _Reporter()
        tap = _tap(reporter)
        response = _Response(
            b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n',
            b"data: not json\n",
        )
        wrapped = tap.wrap(response)
        wrapped.__enter__()
        next(iter(wrapped.iter_lines()))
        wrapped.__exit__(
            RuntimeError("client hung up"), RuntimeError("client hung up"), None
        )
        assert reporter.calls == [(11, 7, 0)]


# ---------------------------------------------------------------------------
# build — wiring, and the switch that turns it off.
# ---------------------------------------------------------------------------
class TestBuild:
    """``UsageTap.build`` decides whether there is a tap for this attempt."""

    def test_no_provider_means_no_tap(self):
        assert UsageTap.build(_Endpoint(), None) is None

    def test_an_openai_provider_gets_an_injecting_tap(self):
        tap = UsageTap.build(_Endpoint(), _Provider("openai"))
        assert tap is not None
        assert tap._inject is True

    def test_ollama_reports_on_its_own(self):
        tap = UsageTap.build(_Endpoint(), _Provider("ollama"))
        assert tap is not None
        assert tap._inject is False

    def test_an_endpoint_without_metrics_is_fine(self):
        tap = UsageTap.build(_BrokenEndpoint(), _Provider("openai"))
        assert tap is not None

    def test_a_provider_can_opt_out(self):
        """``provider_options.stream_options: false`` leaves the payload alone."""
        tap = UsageTap.build(
            _Endpoint(), _Provider("openai", {"stream_options": False})
        )
        assert tap is not None
        payload = {"model": "gpt-4o", "stream": True}
        assert tap.prepare_payload(payload) is payload

    def test_a_provider_can_opt_in(self):
        """An explicit ``true`` changes nothing — it is the default."""
        tap = UsageTap.build(
            _Endpoint(), _Provider("openai", {"stream_options": True})
        )
        assert tap is not None
        assert tap._inject is True

    def test_the_key_id_is_captured_at_build_time(self, monkeypatch):
        """``close()`` runs after the view returned, when ``flask.g`` may be gone."""
        from flask import Flask, g

        import llm_router_api.core.usage as usage_module
        from llm_router_api.core.usage import TokenUsageLedger

        ledger = TokenUsageLedger(redis_client=None)
        monkeypatch.setattr(usage_module, "_LEDGER", ledger)

        app = Flask("tap-build-test")
        with app.test_request_context("/v1/chat/completions", method="POST"):
            g.api_key_id = "k1"
            tap = UsageTap.build(_Endpoint(), _Provider("openai"))
        assert tap is not None
        tap.feed(b'data: {"usage":{"prompt_tokens":11,"completion_tokens":7}}\n')
        tap.close()
        assert ledger.used_tokens("k1") == 18
        assert ledger.used_tokens(ANONYMOUS_KEY_ID) == 0

    def test_tracking_disabled_builds_nothing(self, monkeypatch):
        import llm_router_api.base.constants as constants

        monkeypatch.setattr(constants, "USAGE_TRACKING", False)
        assert UsageTap.build(_Endpoint(), _Provider("openai")) is None

    def test_include_usage_disabled_leaves_the_payload_alone(self, monkeypatch):
        import llm_router_api.base.constants as constants

        monkeypatch.setattr(constants, "STREAM_INCLUDE_USAGE", False)
        tap = UsageTap.build(_Endpoint(), _Provider("openai"))
        assert tap is not None
        payload = {"model": "gpt-4o", "stream": True}
        assert tap.prepare_payload(payload) is payload

    def test_llamacpp_chat_gets_injecting_tap(self):
        tap = UsageTap.build(_Endpoint(), _Provider("llama.cpp"))
        assert tap is not None
        assert tap._inject is True

    def test_responses_endpoint_does_not_inject_stream_options(self):
        class _ResponsesEndpoint(_Endpoint):
            name = "v1/responses"

        tap = UsageTap.build(_ResponsesEndpoint(), _Provider("openai"))
        assert tap is not None
        assert tap._inject is False
        payload = {"model": "gpt-4o", "input": "hi", "stream": True}
        assert tap.prepare_payload(payload) is payload

    def test_routed_auto_codex_responses_stream_records_cost_and_model(
        self, monkeypatch
    ):
        """End-to-end: ``auto_codex`` routed on ``/v1/responses`` is accounted."""
        import llm_router_api.core.usage as usage_module
        from llm_router_api.core.model_handler import ApiModel
        from llm_router_api.core.pricing import ProviderPricing
        from llm_router_api.core.usage import TokenUsageLedger
        from llm_router_api.endpoints.builtin.openai import (
            OpenAIResponsesV1Handler,
        )

        ledger = TokenUsageLedger(redis_client=None)
        monkeypatch.setattr(usage_module, "_LEDGER", ledger)

        routed_provider = ApiModel(
            id="qwen-70",
            name="qwen/Qwen4-35B-A3B-Uncensored",
            api_host="http://127.0.0.1:7000",
            api_type="llama.cpp",
            api_token="",
            input_size=256000,
            model_path="qwen/Qwen4-35B-A3B-Uncensored",
            pricing=ProviderPricing(input_per_mtok=0.06, output_per_mtok=0.39),
        )

        class _ModelHandler:
            api_model_config = None

            def get_model_provider(self, model_name, options=None, fake=False):
                assert model_name == "qwen/Qwen4-35B-A3B-Uncensored"
                return routed_provider

            def put_model_provider(self, model_name, provider, options=None):
                return None

        class _RoutingPipeline:
            def apply(self, payload, model_config=None):
                out = dict(payload)
                if out.get("model") == "auto_codex":
                    out["model"] = "qwen/Qwen4-35B-A3B-Uncensored"
                    out["routing"] = {"plugin": "agentic_routing_codex"}
                return out

        sse_stream = _Response(
            b"event: response.created\n"
            b'data: {"type":"response.created","response":{"id":"resp_1"}}\n\n',
            b"event: response.completed\n"
            b'data: {"type":"response.completed","response":{"id":"resp_1",'
            b'"status":"completed","usage":{"input_tokens":1000,'
            b'"output_tokens":500,"total_tokens":1500}}}\n\n',
        )

        class _Session:
            def __init__(self):
                self.captured_json = None

            def post(self, url, json=None, timeout=None, stream=None, headers=None):
                self.captured_json = json
                return sse_stream

        session = _Session()
        monkeypatch.setattr(
            "llm_router_api.core.stream_handler.get_http_session",
            lambda: session,
        )

        ep = OpenAIResponsesV1Handler(model_handler=_ModelHandler())
        ep._utils_pipeline = _RoutingPipeline()

        chunks = list(
            ep.run_ep({"model": "auto_codex", "input": "fix bug", "stream": True})
        )
        assert b"response.completed" in b"".join(chunks)
        assert "stream_options" not in session.captured_json
        assert session.captured_json["model"] == "qwen/Qwen4-35B-A3B-Uncensored"

        snap = ledger.snapshot(with_models=True)
        assert snap["requests"] == 1
        assert snap["input_tokens"] == 1000
        assert snap["output_tokens"] == 500
        assert snap["total_tokens"] == 1500
        assert snap["cost_usd"] > 0
        assert [row["model"] for row in snap["by_model"]] == [
            "qwen/Qwen4-35B-A3B-Uncensored"
        ]

    def test_utils_pipeline_syncs_model_name_after_routing(self):
        from llm_router_api.endpoints.builtin.openai import (
            OpenAIResponsesV1Handler,
        )

        class _RoutingPipeline:
            def apply(self, payload, model_config=None):
                out = dict(payload)
                if out.get("model") == "auto_codex":
                    out["model"] = "qwen/Qwen4-35B-A3B-Uncensored"
                    out["routing"] = {"plugin": "agentic_routing_codex"}
                return out

        ep = OpenAIResponsesV1Handler()
        ep._utils_pipeline = _RoutingPipeline()

        routed = ep._run_utils_plugins(
            {"model_name": "auto_codex", "input": "hello"}
        )
        assert routed["model"] == "qwen/Qwen4-35B-A3B-Uncensored"
        assert routed["model_name"] == "qwen/Qwen4-35B-A3B-Uncensored"
        assert ep._model_name_from_params_or_model(routed) == (
            "qwen/Qwen4-35B-A3B-Uncensored"
        )

        unrouted = ep._run_utils_plugins({"model_name": "plain-model"})
        assert unrouted == {"model_name": "plain-model"}
