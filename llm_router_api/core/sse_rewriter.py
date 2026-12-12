"""
SSE frame rewriting for the OpenAI-compatible passthrough path.

A Codex CLI session with MCP servers talks the Responses API on both sides of
the router, and the one part a local backend does not share with OpenAI is
the tool format: the CLI declares its MCP tools as ``type: "namespace"``
groups, the backend understands flat ``type: "function"`` definitions, and the
function call that comes back has to carry the identity the CLI declared.  The
request side of that translation is the ``codex_mcp_compat`` utils plugin;
this module is the return leg for the streams — the flat names are restored
event by event before the CLI sees them.

What belongs here is the **framing**: buffering the provider's byte chunks
into SSE frames (a frame can straddle chunk boundaries), decoding each
``data:`` payload, and re-encoding the frame when a payload was rewritten.
What belongs to the rewrite callable — the request's MCP tool mapping and the
pipeline that reads it — is the **semantics**: which fields of an event name
a function call.  The callable receives one decoded event dict and returns
the rewritten one, or ``None`` when nothing needed restoring.

Everything fails open, the way the passthrough it wraps does: a frame that
does not decode, a ``data:`` line that is not JSON (``[DONE]``, a keep-alive
comment), an event the callable leaves alone, or a callable that raises all
re-emit the frame exactly as it came.  Frames are only re-serialised when a
rewrite happened, so a stream without MCP tool calls is never touched — the
caller attaches this filter only when the request carried namespace tools.
"""

import json
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

#: The separators that end one SSE frame.  OpenAI and llama.cpp emit ``\n\n``;
#: ``\r\n\r\n`` is accepted so a proxy that normalises line endings does not
#: turn every frame into one giant buffer.
FRAME_SEPARATORS: Tuple[bytes, ...] = (b"\n\n", b"\r\n\r\n")

#: The line prefix an SSE event payload is carried on.
DATA_LINE_PREFIX = "data:"

#: The most bytes one frame may buffer while waiting for its separator.  A
#: frame ends at its separator, so reaching this without one means a stream
#: that never terminates a frame — the buffer is emitted as it is rather than
#: grown without bound.
MAX_BUFFERED_FRAME_BYTES = 16 * 1024 * 1024


def rewrite_sse_stream(
    chunks: Iterator[bytes],
    rewrite_event: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]],
) -> Iterator[bytes]:
    """
    Relay SSE chunks through *rewrite_event*, frame by frame.

    Parameters
    ----------
    chunks : Iterator[bytes]
        The provider's body chunks, as ``iter_content`` yields them.
    rewrite_event : Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]
        Receives one decoded ``data:`` payload and returns the rewritten
        event, or ``None`` when nothing in it needed restoring.

    Yields
    ------
    Iterator[bytes]
        The chunks' bytes, with every frame whose event was rewritten
        re-serialised; every other frame passes through byte for byte.  A
        trailing buffer with no separator is flushed as it is.
    """
    buffer = b""

    for chunk in chunks:
        if not chunk:
            continue

        buffer += chunk

        while True:
            frame, separator = _split_frame(buffer)

            if frame is None:
                if len(buffer) > MAX_BUFFERED_FRAME_BYTES:
                    yield buffer
                    buffer = b""
                break

            buffer = buffer[len(frame) + len(separator) :]

            yield _rewrite_frame(frame, rewrite_event) + separator

    if buffer:
        yield buffer


def _split_frame(buffer: bytes) -> Tuple[Optional[bytes], bytes]:
    """
    Cut the first complete frame off *buffer*.

    Parameters
    ----------
    buffer : bytes
        Everything received so far, separator included.

    Returns
    -------
    Tuple[Optional[bytes], bytes]
        The frame's bytes and the separator that ended it — the separator is
        returned whole because the rewritten frame is re-emitted with it — or
        ``(None, b"")`` when the buffer holds no complete frame yet.
    """
    best_index = -1
    best_separator = b""

    for separator in FRAME_SEPARATORS:
        index = buffer.find(separator)
        if index != -1 and (best_index == -1 or index < best_index):
            best_index = index
            best_separator = separator

    if best_index == -1:
        return None, b""

    return buffer[:best_index], best_separator


def _data_payload(line: str) -> Optional[str]:
    """
    Return the JSON payload text of one ``data:`` line.

    Parameters
    ----------
    line : str
        One line of a frame, without its newline.

    Returns
    -------
    Optional[str]
        The payload after the prefix (and one optional space), or ``None``
        for any other line and for an empty payload.
    """
    if not line.startswith(DATA_LINE_PREFIX):
        return None

    payload = line[len(DATA_LINE_PREFIX) :]

    if payload.startswith(" "):
        payload = payload[1:]

    return payload or None


def _rewrite_frame(
    frame: bytes,
    rewrite_event: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]],
) -> bytes:
    """
    Rewrite the ``data:`` payloads of one frame.

    Parameters
    ----------
    frame : bytes
        One frame, without its separator.
    rewrite_event : Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]
        The per-event rewrite of :func:`rewrite_sse_stream`.

    Returns
    -------
    bytes
        The frame with every rewritten payload re-serialised — or the frame
        itself when no payload was rewritten, nothing decoded, or the
        callable raised.
    """
    try:
        text = frame.decode("utf-8")
    except UnicodeDecodeError:
        return frame

    changed = False
    lines: List[str] = []

    for line in text.split("\n"):
        body = line[:-1] if line.endswith("\r") else line
        payload = _data_payload(body)

        if payload is None:
            lines.append(line)
            continue

        try:
            event = json.loads(payload)
        except ValueError:
            lines.append(line)
            continue

        if not isinstance(event, dict):
            lines.append(line)
            continue

        try:
            rewritten = rewrite_event(event)
        except Exception:
            rewritten = None

        if not isinstance(rewritten, dict) or rewritten is event:
            lines.append(line)
            continue

        line_end = "\r" if line.endswith("\r") else ""
        lines.append(
            f"{DATA_LINE_PREFIX} "
            f"{json.dumps(rewritten, separators=(',', ':'), ensure_ascii=False)}"
            f"{line_end}"
        )
        changed = True

    if not changed:
        return frame

    return "\n".join(lines).encode("utf-8")
