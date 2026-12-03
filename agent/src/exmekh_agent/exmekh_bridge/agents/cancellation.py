"""Propagate turn cancellation across the UI, tool workers, and provider."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import CancelledError
from threading import Event
from uuid import uuid4

from exmekh_lib.core.models.native_suite import NativeSuiteClient
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.provider_stream_event import ProviderStreamEvent
from exmekh_lib.core.models.structured_provider_request import StructuredProviderRequest
from exmekh_lib.core.models.structured_provider_response import (
    StructuredProviderResponse,
)
from exmekh_lib.core.models.tools import Tools
from exmekh_lib.interfaces.event_handler import ProviderEventHandler
from exmekh_lib.interfaces.provider import Provider
from pydantic import BaseModel


def raise_if_cancelled(cancellation: Event) -> None:
    if cancellation.is_set():
        raise asyncio.CancelledError


class TurnCancellation(Event):
    """Cancel HTTP operations on their owning loop and wake the turn worker."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self._loop = loop
        self._pending: set[asyncio.Task] = set()

    def set(self) -> None:
        super().set()
        self._loop.call_soon_threadsafe(self._cancel_pending)

    def _cancel_pending(self) -> None:
        for task in self._pending:
            task.cancel()

    def run_sync[Result](
        self, operation: Callable[[], Awaitable[Result]], *, interruptible: bool = True
    ) -> Result:
        """Wait for I/O on the owning loop, including cleanup after cancellation."""
        future = asyncio.run_coroutine_threadsafe(
            self._run(operation, interruptible=interruptible), self._loop
        )
        try:
            return future.result()
        except CancelledError as error:
            # BaseException bypasses the synchronous SDK's network retry loop.
            raise asyncio.CancelledError from error

    async def _run[Result](
        self, operation: Callable[[], Awaitable[Result]], *, interruptible: bool
    ) -> Result:
        if not interruptible:
            return await operation()
        raise_if_cancelled(self)
        task = asyncio.current_task()
        assert task is not None
        self._pending.add(task)
        try:
            return await operation()
        finally:
            self._pending.remove(task)


class CancellationEventHandler(ProviderEventHandler):
    """Stop consuming a cancelled stream before forwarding more events."""

    def __init__(
        self, cancellation: Event, forward: Callable[[ProviderStreamEvent], None]
    ) -> None:
        self._cancellation = cancellation
        self._forward = forward

    def handle(self, event: ProviderStreamEvent) -> None:
        raise_if_cancelled(self._cancellation)
        self._forward(event)


class CancellableProvider(Provider):
    """Prevent a cancelled agent from starting or continuing inference."""

    def __init__(self, provider: Provider, cancellation: Event) -> None:
        super().__init__(provider.get_tokenizer())
        self._provider = provider
        self._cancellation = cancellation

    def generate_id(self) -> str:
        # A restarted provider can reuse its short tokenizer IDs while the
        # client's execution archive still contains the original results.
        return uuid4().hex

    def get_tools_text(self, tools: Tools | None) -> str:
        return self._provider.get_tools_text(tools)

    def native_suite(self) -> NativeSuiteClient:
        raise_if_cancelled(self._cancellation)
        return self._provider.native_suite()

    def call(self, request: ProviderRequest) -> ProviderResponse:
        raise_if_cancelled(self._cancellation)
        guarded_request = request.with_event_handler(
            CancellationEventHandler(
                self._cancellation, request.execute_on_stream_event
            )
        )
        response = self._provider.call(guarded_request)
        raise_if_cancelled(self._cancellation)
        return response

    def call_structured[ResponseModel: BaseModel](
        self, request: StructuredProviderRequest[ResponseModel]
    ) -> StructuredProviderResponse[ResponseModel]:
        raise_if_cancelled(self._cancellation)
        guarded_request = request.with_event_handler(
            CancellationEventHandler(
                self._cancellation, request.execute_on_stream_event
            )
        )
        response = self._provider.call_structured(guarded_request)
        raise_if_cancelled(self._cancellation)
        return response
