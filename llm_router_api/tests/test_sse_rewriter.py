"""
Tests for the SSE frame rewriter (``llm_router_api.core.sse_rewriter``).

The rewriter is the return leg of the Codex MCP compatibility layer on the
streaming path: the provider's byte chunks are buffered into SSE frames,
every ``data:`` payload is decoded, the rewrite callable is asked about it,
and a frame is re-serialised only when the callable rewrote its event.  The
assertions are exact: a frame nothing rewrote comes back byte for byte, a
frame that straddles chunk boundaries still arrives as one frame, and
``[DONE]``, keep-alives and undecodable payloads pass through untouched.

Run with:
    pytest llm_router_api/tests/test_sse_rewriter.py -v
"""

import json
from typing import Any, Dict, Optional

from llm_router_api.core.sse_rewriter import (
    MAX_BUFFERED_FRAME_BYTES,
    rewrite_sse_stream,
)


def _frame(event: Dict[str, Any], event_line: Optional[str] = None) -> bytes:
    """One SSE frame: the optional ``event:`` line plus the ``data:`` line."""
    lines = []
    if event_line is not None:
        lines.append(f"event: {event_line}")
    lines.append(f"data: {json.dumps(event)}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


def _item_event(name: str) -> Dict[str, Any]:
    return {
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {
            "type": "function_call",
            "call_id": "call_1",
            "name": name,
            "arguments": "{}",
        },
    }


def _rename_flat_name(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rewrite contract: rename one known flat name, else ``None``."""
    item = event.get("item")
    if isinstance(item, dict) and item.get("name") == "docs__search":
        new_event = dict(event)
        new_item = dict(item)
        new_item["name"] = "search"
        new_item["namespace"] = "docs"
        new_event["item"] = new_item
        return new_event
    return None


def test_single_frame_rewritten():
    chunks = [_frame(_item_event("docs__search"), "response.output_item.added")]

    out = b"".join(rewrite_sse_stream(iter(chunks), _rename_flat_name))

    assert out.count(b"data: ") == 1
    event = json.loads(out.split(b"data: ", 1)[1].strip())
    assert event["item"]["name"] == "search"
    assert event["item"]["namespace"] == "docs"
    assert event["item"]["call_id"] == "call_1"
    assert out.startswith(b"event: response.output_item.added\n")
    assert out.endswith(b"\n\n")


def test_unchanged_frame_passes_byte_for_byte():
    frame = _frame(_item_event("shell"), "response.output_item.added")

    out = b"".join(rewrite_sse_stream(iter([frame]), _rename_flat_name))

    assert out == frame


def test_frame_split_across_chunks():
    frame = _frame(_item_event("docs__search"), "response.output_item.added")
    cut = len(frame) // 2
    chunks = [frame[:cut], frame[cut:]]

    out = b"".join(rewrite_sse_stream(iter(chunks), _rename_flat_name))

    assert out.count(b"data: ") == 1
    event = json.loads(out.split(b"data: ", 1)[1].strip())
    assert event["item"]["name"] == "search"


def test_multiple_frames_in_one_chunk():
    chunk = (
        _frame(_item_event("docs__search"))
        + _frame(_item_event("shell"))
        + _frame(_item_event("docs__search"))
    )

    out = b"".join(rewrite_sse_stream(iter([chunk]), _rename_flat_name))

    frames = out.split(b"\n\n")
    assert len(frames) == 4  # three frames + the trailing empty remainder
    first = json.loads(frames[0].split(b"data: ", 1)[1])
    second = json.loads(frames[1].split(b"data: ", 1)[1])
    third = json.loads(frames[2].split(b"data: ", 1)[1])
    assert first["item"]["name"] == "search"
    assert second["item"]["name"] == "shell"
    assert third["item"]["name"] == "search"


def test_done_sentinel_passes_through():
    chunks = [
        _frame(_item_event("docs__search")),
        b"data: [DONE]\n\n",
    ]

    out = b"".join(rewrite_sse_stream(iter(chunks), _rename_flat_name))

    assert out.endswith(b"data: [DONE]\n\n")


def test_non_json_and_comment_lines_pass_through():
    chunks = [b"data: hello\n\n", b": keep-alive\n\n", b"\n\n"]

    out = b"".join(rewrite_sse_stream(iter(chunks), _rename_flat_name))

    assert out == b"data: hello\n\n: keep-alive\n\n\n\n"


def test_crlf_framing():
    frame = (
        b"event: response.output_item.added\r\n"
        b'data: {"type":"response.output_item.added","item":{"type":'
        b'"function_call","name":"docs__search","call_id":"c","arguments":"{}"}}\r\n'
        b"\r\n"
    )

    out = b"".join(rewrite_sse_stream(iter([frame]), _rename_flat_name))

    assert out.startswith(b"event: response.output_item.added\r\n")
    assert out.endswith(b"\r\n\r\n")
    payload = out.split(b"data: ", 1)[1].rsplit(b"\r\n", 1)[0]
    event = json.loads(payload)
    assert event["item"]["name"] == "search"


def test_trailing_buffer_without_separator_is_flushed():
    frame = _frame(_item_event("docs__search"))[:-2]

    out = b"".join(rewrite_sse_stream(iter([frame]), _rename_flat_name))

    assert out == frame


def test_rewriter_raising_leaves_the_frame():
    def _boom(event: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError("pipeline broke")

    frame = _frame(_item_event("docs__search"))

    out = b"".join(rewrite_sse_stream(iter([frame]), _boom))

    assert out == frame


def test_rewriter_returning_the_same_event_leaves_the_frame():
    def _same(event: Dict[str, Any]) -> Dict[str, Any]:
        return event

    frame = _frame(_item_event("docs__search"))

    out = b"".join(rewrite_sse_stream(iter([frame]), _same))

    assert out == frame


def test_empty_chunks_are_skipped():
    frame = _frame(_item_event("docs__search"))
    chunks = [b"", frame, b"", frame]

    out = b"".join(rewrite_sse_stream(iter(chunks), _rename_flat_name))

    assert out.count(b"data: ") == 2


def test_oversized_buffer_without_separator_is_flushed_raw():
    huge = b"x" * (MAX_BUFFERED_FRAME_BYTES + 1)

    out = b"".join(rewrite_sse_stream(iter([huge]), _rename_flat_name))

    assert out == huge
