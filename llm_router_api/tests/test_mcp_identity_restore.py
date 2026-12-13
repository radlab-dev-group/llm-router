"""
Tests for the router's half of the Codex MCP compatibility layer.

The utils plugin (``codex_mcp_compat`` in llm-router-plugins) flattens the
namespaced MCP tools on the way in and stashes the mapping under the internal
``_mcp_tool_mapping`` key; these tests cover what the router does with it:

* :mod:`~llm_router_api.core.request_context` carries the mapping for one
  request — set from the payload, cleared by ``start_request``, sticky across
  a failover replay;
* ``_capture_mcp_tool_mapping`` pops the key right after the utils pipeline;
* ``_restore_mcp_tool_identities`` hands a non-streaming body to the utils
  pipeline's ``restore_response`` hook — and returns it untouched when there
  is no mapping, no pipeline, no hook, or the hook raises;
* ``StreamHandler._resolve_mcp_sse_rewriter`` builds the per-request event
  rewriter at dispatch time, and ``_passthrough_stream`` relays the provider
  bytes through it — frames rewritten, everything else byte for byte.

The plugin itself is covered by llm-router-plugins' own suite
(``tests/test_codex_mcp_compat.py``); the stubs here are plain fakes, so the
seam is proven without the package being installed.

Run with:
    pytest llm_router_api/tests/test_mcp_identity_restore.py -v
"""

import json
import logging
import os
from types import SimpleNamespace
from typing import Any, Dict, Optional

# The constants module verifies the run mode at import time, the same way
# the other endpoint-level suites set it before importing the API.
os.environ.setdefault("LLM_ROUTER_MINIMUM", "1")
os.environ.setdefault("LLM_ROUTER_AUTH_ENABLED", "0")

from llm_router_api.core import request_context, stream_handler as stream_module
from llm_router_api.core.request_context import (
    clear_mcp_tool_mapping,
    get_mcp_tool_mapping,
    set_mcp_tool_mapping,
    start_request,
)
from llm_router_api.core.stream_handler import StreamHandler
from llm_router_api.endpoints.endpoint_i import EndpointWithHttpRequestI
from llm_router_lib.data_models.constants import (
    CLEAR_PREDEFINED_PARAMS,
    MCP_TOOL_MAPPING_PAYLOAD_KEY,
)

MAPPING = {"docs__search": ["docs", "search"]}


def _function_call(name: str) -> Dict[str, Any]:
    return {
        "type": "function_call",
        "call_id": "call_1",
        "name": name,
        "arguments": "{}",
    }


def _item_event(name: str) -> Dict[str, Any]:
    return {
        "type": "response.output_item.added",
        "item": _function_call(name),
    }


def _frame(event: Dict[str, Any]) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode("utf-8")


class _StubPipeline:
    """
    The two hooks of the response phase, recorded for the assertions.
    """

    def __init__(self, restore_raises: bool = False):
        self.restore_calls = []
        self.rewrite_calls = []
        self._restore_raises = restore_raises

    def restore_response(self, response: Dict, mapping: Dict) -> Dict:
        self.restore_calls.append((response, mapping))
        if self._restore_raises:
            raise RuntimeError("pipeline broke")
        restored = dict(response)
        restored["output"] = [{**_function_call("search"), "namespace": "docs"}]
        return restored

    def rewrite_stream_event(self, event: Dict, mapping: Dict) -> Optional[Dict]:
        self.rewrite_calls.append((event, mapping))
        item = event.get("item")
        if isinstance(item, dict) and item.get("name") in MAPPING:
            new_event = dict(event)
            new_item = dict(item)
            new_item["name"] = "search"
            new_item["namespace"] = "docs"
            new_event["item"] = new_item
            return new_event
        return None


class _OldPipeline:
    """A pipeline installed before the response hooks existed."""


class _FakeStreamResponse:
    def __init__(self, chunks):
        self._chunks = chunks
        self.status_code = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def iter_content(self, chunk_size=None):
        return iter(self._chunks)


def _endpoint(pipeline: Any = None) -> SimpleNamespace:
    return SimpleNamespace(
        _utils_pipeline=pipeline,
        logger=logging.getLogger("test.mcp"),
    )


# ------------------------------------------------------------ constants ----


def test_mapping_key_is_a_cleared_payload_param():
    assert MCP_TOOL_MAPPING_PAYLOAD_KEY == "_mcp_tool_mapping"
    assert MCP_TOOL_MAPPING_PAYLOAD_KEY in CLEAR_PREDEFINED_PARAMS


# ------------------------------------------------------- request context ---


def test_mapping_defaults_to_none():
    clear_mcp_tool_mapping()
    assert get_mcp_tool_mapping() is None


def test_set_get_roundtrip():
    set_mcp_tool_mapping(MAPPING)
    assert get_mcp_tool_mapping() == MAPPING
    clear_mcp_tool_mapping()


def test_start_request_clears_the_mapping():
    set_mcp_tool_mapping(MAPPING)
    start_request()
    assert get_mcp_tool_mapping() is None


# -------------------------------------------------------------- capture ----


def test_capture_pops_the_key_into_the_scope():
    clear_mcp_tool_mapping()
    payload = {"tools": [], MCP_TOOL_MAPPING_PAYLOAD_KEY: MAPPING}

    result = EndpointWithHttpRequestI._capture_mcp_tool_mapping(_endpoint(), payload)

    assert MCP_TOOL_MAPPING_PAYLOAD_KEY not in result
    assert get_mcp_tool_mapping() == MAPPING


def test_capture_without_a_mapping_leaves_the_scope_empty():
    clear_mcp_tool_mapping()
    payload = {"tools": []}

    result = EndpointWithHttpRequestI._capture_mcp_tool_mapping(_endpoint(), payload)

    assert result is payload
    assert get_mcp_tool_mapping() is None


def test_capture_is_sticky_across_a_failover_replay():
    clear_mcp_tool_mapping()
    set_mcp_tool_mapping(MAPPING)
    # The replay re-enters the pipeline; its payload carries no key until
    # the plugin flattens it again — until then the scope must not lose it.
    result = EndpointWithHttpRequestI._capture_mcp_tool_mapping(
        _endpoint(), {"tools": []}
    )
    assert result == {"tools": []}
    assert get_mcp_tool_mapping() == MAPPING


def test_capture_of_a_non_dict_is_a_no_op():
    clear_mcp_tool_mapping()
    assert (
        EndpointWithHttpRequestI._capture_mcp_tool_mapping(_endpoint(), "x") == "x"
    )
    assert get_mcp_tool_mapping() is None


# -------------------------------------------------------------- restore ----


def test_restore_hands_the_body_to_the_pipeline():
    set_mcp_tool_mapping(MAPPING)
    pipeline = _StubPipeline()
    body = {"output": [_function_call("docs__search")]}

    result = EndpointWithHttpRequestI._restore_mcp_tool_identities(
        _endpoint(pipeline), body
    )

    assert result["output"][0]["name"] == "search"
    assert result["output"][0]["namespace"] == "docs"
    assert pipeline.restore_calls == [(body, MAPPING)]


def test_restore_without_a_mapping_returns_the_same_body():
    clear_mcp_tool_mapping()
    pipeline = _StubPipeline()
    body = {"output": [_function_call("docs__search")]}

    result = EndpointWithHttpRequestI._restore_mcp_tool_identities(
        _endpoint(pipeline), body
    )

    assert result is body
    assert pipeline.restore_calls == []


def test_restore_without_a_pipeline_returns_the_same_body():
    set_mcp_tool_mapping(MAPPING)
    body = {"output": [_function_call("docs__search")]}

    result = EndpointWithHttpRequestI._restore_mcp_tool_identities(_endpoint(), body)

    assert result is body


def test_restore_with_a_pipeline_lacking_the_hook_returns_the_same_body():
    set_mcp_tool_mapping(MAPPING)
    body = {"output": [_function_call("docs__search")]}

    result = EndpointWithHttpRequestI._restore_mcp_tool_identities(
        _endpoint(_OldPipeline()), body
    )

    assert result is body


def test_restore_fails_open_when_the_hook_raises(caplog):
    set_mcp_tool_mapping(MAPPING)
    pipeline = _StubPipeline(restore_raises=True)
    body = {"output": [_function_call("docs__search")]}

    with caplog.at_level(logging.WARNING):
        result = EndpointWithHttpRequestI._restore_mcp_tool_identities(
            _endpoint(pipeline), body
        )

    assert result is body
    assert "MCP identity restore failed" in caplog.text


def test_restore_of_a_non_dict_is_a_no_op():
    set_mcp_tool_mapping(MAPPING)

    result = EndpointWithHttpRequestI._restore_mcp_tool_identities(
        _endpoint(_StubPipeline()), "x"
    )

    assert result == "x"


# --------------------------------------------------------------- stream ----


def test_rewriter_without_a_mapping_is_none():
    clear_mcp_tool_mapping()

    assert (
        StreamHandler._resolve_mcp_sse_rewriter(_endpoint(_StubPipeline())) is None
    )


def test_rewriter_with_a_mapping_closes_over_it():
    set_mcp_tool_mapping(MAPPING)
    pipeline = _StubPipeline()

    rewrite = StreamHandler._resolve_mcp_sse_rewriter(_endpoint(pipeline))

    assert rewrite is not None
    event = rewrite(_item_event("docs__search"))
    assert event["item"]["name"] == "search"
    assert event["item"]["namespace"] == "docs"
    assert pipeline.rewrite_calls == [(_item_event("docs__search"), MAPPING)]


def test_rewriter_without_a_pipeline_is_none():
    set_mcp_tool_mapping(MAPPING)

    assert StreamHandler._resolve_mcp_sse_rewriter(_endpoint()) is None


def test_rewriter_with_a_pipeline_lacking_the_hook_is_none():
    set_mcp_tool_mapping(MAPPING)

    assert StreamHandler._resolve_mcp_sse_rewriter(_endpoint(_OldPipeline())) is None


def test_passthrough_stream_relays_through_the_rewriter(monkeypatch):
    added = _frame(_item_event("docs__search"))
    delta = _frame(
        {
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_1",
            "delta": "{}",
        }
    )
    unknown = _frame(_item_event("shell"))
    chunks = [added + delta + unknown]
    fake = _FakeStreamResponse(chunks)
    monkeypatch.setattr(
        stream_module,
        "_open_stream",
        lambda *args, **kwargs: fake,
    )
    pipeline = _StubPipeline()

    out = b"".join(
        StreamHandler._passthrough_stream(
            method="POST",
            url="",
            endpoint=_endpoint(pipeline),
            payload={},
            headers={},
            api_model_provider=None,
            sse_rewriter=lambda event: pipeline.rewrite_stream_event(
                event=event, mapping=MAPPING
            ),
        )
    )

    frames = out.split(b"\n\n")
    assert len(frames) == 4
    first = json.loads(frames[0].split(b"data: ", 1)[1])
    second = json.loads(frames[1].split(b"data: ", 1)[1])
    third = json.loads(frames[2].split(b"data: ", 1)[1])
    assert first["item"]["name"] == "search"
    assert first["item"]["namespace"] == "docs"
    assert second["type"] == "response.function_call_arguments.delta"
    assert third["item"]["name"] == "shell"


def test_passthrough_stream_without_a_rewriter_is_untouched(monkeypatch):
    frame = _frame(_item_event("docs__search"))
    fake = _FakeStreamResponse([frame])
    monkeypatch.setattr(
        stream_module,
        "_open_stream",
        lambda *args, **kwargs: fake,
    )

    out = b"".join(
        StreamHandler._passthrough_stream(
            method="POST",
            url="",
            endpoint=_endpoint(_StubPipeline()),
            payload={},
            headers={},
            api_model_provider=None,
        )
    )

    assert out == frame
