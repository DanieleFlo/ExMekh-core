"""Run the synchronous SDK's HTTP operations on the caller's asyncio loop."""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial

from httpx2 import BaseTransport, Request, Response, SyncByteStream
from openai import DefaultAsyncHttpxClient

from exmekh_agent.exmekh_bridge.agents.cancellation import TurnCancellation


class TurnTransport(BaseTransport):
    """Keep the request lock until cancelled network I/O has unwound."""

    def __init__(
        self,
        cancellation: TurnCancellation,
        client: DefaultAsyncHttpxClient | None = None,
    ) -> None:
        self._cancellation = cancellation
        self._client = (
            client
            if client is not None
            else DefaultAsyncHttpxClient(follow_redirects=False)
        )

    def handle_request(self, request: Request) -> Response:
        async_request = Request(
            request.method,
            request.url,
            headers=request.headers,
            content=request.read(),
            extensions=request.extensions,
        )
        response = self._cancellation.run_sync(
            partial(self._client.send, async_request, stream=True)
        )
        if response.is_stream_consumed:
            headers = response.headers.copy()
            headers.pop("content-encoding", None)
            headers.pop("content-length", None)
            return Response(
                response.status_code,
                headers=headers,
                extensions=response.extensions,
                content=response.content,
            )
        return Response(
            response.status_code,
            headers=response.headers,
            extensions=response.extensions,
            stream=_TurnStream(response, self._cancellation),
        )

    def close(self) -> None:
        self._cancellation.run_sync(self._client.aclose, interruptible=False)


class _TurnStream(SyncByteStream):
    def __init__(self, response: Response, cancellation: TurnCancellation) -> None:
        self._response = response
        self._cancellation = cancellation

    def __iter__(self) -> Iterator[bytes]:
        chunks = self._response.aiter_raw()
        while True:
            try:
                yield self._cancellation.run_sync(chunks.__anext__)
            except StopAsyncIteration:
                return

    def close(self) -> None:
        self._cancellation.run_sync(self._response.aclose, interruptible=False)
