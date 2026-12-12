"""Read opt-in DS4 timing comments without consuming the model's SSE events."""

import re
from collections.abc import Iterator
from typing import cast

from httpx2 import BaseTransport, Request, Response, SyncByteStream
from openai import DefaultHttpxClient

from exmekh_agent.exmekh_bridge.models.inference_timing import (
    InferencePhase,
    InferenceTiming,
    TimingObserver,
)

_TIMING_HEADER = "X-DS4-Stream-Timing"
_MAX_TIMING_LINE = 128
_TIMING_LINE = re.compile(
    rb": ds4-timing (prefill|decode|reasoning|tool) (\d{1,10}) (\d{1,12})(?: (\d{1,10}))?\r?"
)
_RESPONSES_COMPLETED = b'data: {"type":"response.completed",'
_TERMINAL_LINES = (b"data: [DONE]", b"event: response.completed")


class _TimingStream(SyncByteStream):
    def __init__(self, stream: SyncByteStream, observe: TimingObserver) -> None:
        self._stream = stream
        self._observe = observe
        self._line = b""
        self._line_truncated = False
        self._last: InferenceTiming | None = None
        self._terminal_event = False
        self._completed = False

    @staticmethod
    def _read_timing(line: bytes) -> InferenceTiming | None:
        match = _TIMING_LINE.fullmatch(line)
        if not match:
            return None
        phase, tokens, milliseconds, total_tokens = match.groups()
        count, elapsed = int(tokens), int(milliseconds)
        rate = count * 1000 / elapsed if count and elapsed else None
        total = int(total_tokens or b"0")
        if phase == b"prefill" and not count:
            return InferenceTiming("preparing", None)
        percent = (
            count * 100 // total if phase == b"prefill" and 0 < total >= count else None
        )
        return InferenceTiming(cast(InferencePhase, phase.decode()), rate, percent)

    def _buffer_line(self, chunk: bytes, start: int, end: int) -> None:
        # A Responses completion includes the full reply on the same line.
        # Keep only the head used for framing and forward the original bytes.
        room = _MAX_TIMING_LINE - len(self._line)
        self._line += chunk[start : min(end, start + room)]
        self._line_truncated |= end - start > room

    def _finish_line(self) -> InferenceTiming | None:
        line, truncated = self._line, self._line_truncated
        self._line = b""
        self._line_truncated = False
        line = line.rstrip(b"\r")
        if not line:
            self._completed |= self._terminal_event
            self._terminal_event = False
        if line.startswith(_RESPONSES_COMPLETED) or (
            not truncated and line in _TERMINAL_LINES
        ):
            self._terminal_event = True
        return None if truncated else self._read_timing(line)

    def _consume(self, chunk: bytes) -> Iterator[bytes]:
        forwarded = start = 0
        while (end := chunk.find(b"\n", start)) != -1:
            self._buffer_line(chunk, start, end)
            timing = self._finish_line()
            start = end + 1
            if timing is not None:
                # Let the SSE consumer process earlier events before changing phase.
                yield chunk[forwarded:start]
                forwarded = start
                self._last = timing
                self._observe(timing)
        self._buffer_line(chunk, start, len(chunk))
        if forwarded < len(chunk):
            yield chunk[forwarded:]

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._stream:
            yield from self._consume(chunk)

    def close(self) -> None:
        try:
            self._stream.close()
        finally:
            if self._last is not None:
                waiting = self._completed and self._last.preparing_tool
                self._last = None
                self._observe(
                    InferenceTiming("tool", None, awaiting_tool=True)
                    if waiting
                    else None
                )


def timing_client(
    observe: TimingObserver | None, *, transport: BaseTransport | None = None
) -> DefaultHttpxClient:
    """Keep the SDK defaults and observe only streaming inference responses."""

    if observe is None:
        return DefaultHttpxClient(transport=transport)

    on_timing = observe

    def request_timing(request: Request) -> None:
        if request.method == "POST" and request.url.path.endswith(
            ("/responses", "/chat/completions")
        ):
            request.headers[_TIMING_HEADER] = "1"

    def observe_timing(response: Response) -> None:
        if (
            _TIMING_HEADER in response.request.headers
            and response.headers.get("content-type", "").startswith("text/event-stream")
            and response.headers.get("content-encoding", "identity") == "identity"
            and isinstance(response.stream, SyncByteStream)
        ):
            response.stream = _TimingStream(response.stream, on_timing)

    return DefaultHttpxClient(
        transport=transport,
        event_hooks={"request": [request_timing], "response": [observe_timing]},
    )
