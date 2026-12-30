"""Invocation-scoped UI feedback, independent of model attachment delivery."""

from __future__ import annotations

import base64
import logging
import threading
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

from exmekh_lib.core.agents.node import Node
from exmekh_lib.interfaces.operation_progress import OperationProgress
from exmekh_lib.interfaces.tool_hook import (
    AfterTool,
    BeforeTool,
    ToolArguments,
    ToolContext,
)
from exmekh_lib.utils.tool_errors import ToolInputError

from exmekh_agent.config.agents import DEFAULTS as AGENT_DEFAULTS
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.exmekh_bridge.agents.cancellation import raise_if_cancelled
from exmekh_agent.exmekh_bridge.models import ToolEvent
from exmekh_agent.exmekh_bridge.models.execution import ImageState

logger = logging.getLogger(__name__)


ApprovalState = Literal["pending", "approved", "denied"]
ToolCallback = Callable[[ToolEvent], None]


@dataclass
class _InvocationFeedback:
    approval_state: ApprovalState | None = None
    image_state: ImageState | None = None
    image_urls: list[str] | None = None
    images_in_context: bool | None = None
    image_progress: OperationProgress | None = None

    @classmethod
    def from_event(cls, event: ToolEvent) -> _InvocationFeedback:
        return cls(
            approval_state=event.approval_state,
            image_state=event.image_state,
            images_in_context=event.images_in_context,
            image_progress=event.image_progress,
        )

    def observe(self, event: ToolEvent) -> None:
        if event.tool_name == AGENT_DEFAULTS["image_tool"] and event.is_running:
            self.image_state = self.image_state or "running"
        if event.execution_status == "error":
            self.settle_image("failed")
            if self.approval_state == "pending":
                self.approval_state = None

    def settle_image(self, status: str) -> bool:
        """A terminal worker must preserve an original already delivered by the hook."""
        if self.image_state != "running" or status not in {
            "completed",
            "failed",
            "cancelled",
        }:
            return False
        self.image_state = "unavailable" if status == "completed" else "error"
        return True

    def advance_progress(self, progress: OperationProgress) -> bool:
        if not progress.follows(self.image_progress):
            return False
        self.image_progress = progress
        return True

    def apply_to(self, event: ToolEvent) -> ToolEvent:
        updated = event.model_copy(deep=True)
        updated.approval_state = self.approval_state
        updated.image_state = self.image_state
        updated.images_in_context = self.images_in_context
        updated.image_progress = self.image_progress
        if self.image_urls is not None:
            updated.image_urls = list(self.image_urls)
        return updated


class ToolFeedback:
    """Serialize invocation updates without calling observers under the state lock."""

    def __init__(self) -> None:
        self._lock = threading.Condition(threading.RLock())
        self._calls: dict[str, tuple[ToolEvent, ToolCallback]] = {}
        self._updates: dict[str, _InvocationFeedback] = {}
        self._notifications: deque[tuple[ToolEvent, ToolCallback]] = deque()
        self._notifying = False

    def publish(self, event: ToolEvent, callback: ToolCallback) -> None:
        with self._lock:
            if event.tool_call_id:
                state = self._updates.setdefault(
                    event.tool_call_id, _InvocationFeedback.from_event(event)
                )
                state.observe(event)
                event = state.apply_to(event)
                self._calls[event.tool_call_id] = (event, callback)
            self._notifications.append((event.model_copy(deep=True), callback))
            self._lock.notify_all()
        self._notify_observers()

    def update(
        self,
        call_id: str,
        *,
        approval_state: ApprovalState | None = None,
        image_state: ImageState | None = None,
        image_urls: list[str] | None = None,
        images_in_context: bool | None = None,
    ) -> None:
        with self._lock:
            state = self._updates.setdefault(call_id, _InvocationFeedback())
            if approval_state is not None:
                state.approval_state = approval_state
            if image_state is not None:
                state.image_state = image_state
            if images_in_context is not None:
                state.images_in_context = images_in_context
            if image_urls is not None:
                state.image_urls = list(image_urls)
            self._queue_update(call_id, state)
        self._notify_observers()

    def _queue_update(self, call_id: str, state: _InvocationFeedback) -> None:
        """Queue feedback and wake waiters while holding the condition lock."""
        if call_id in self._calls:
            event, callback = self._calls[call_id]
            event = state.apply_to(event)
            self._calls[call_id] = (event, callback)
            self._notifications.append((event.model_copy(deep=True), callback))
        self._lock.notify_all()

    def _notify_observers(self) -> None:
        with self._lock:
            if self._notifying:
                return
            self._notifying = True
        failure: Exception | None = None
        try:
            while True:
                with self._lock:
                    if not self._notifications:
                        self._notifying = False
                        self._lock.notify_all()
                        break
                    event, callback = self._notifications.popleft()
                try:
                    callback(event)
                except Exception as error:
                    # Another publisher can have queued updates during the callback.
                    if failure is None:
                        failure = error
                    else:
                        failure.add_note(str(error))
        except BaseException:
            with self._lock:
                self._notifying = False
                self._lock.notify_all()
            raise
        if failure is not None:
            raise failure

    def wait_for_images(
        self, cancellation: threading.Event | None, nodes: Iterable[Node] = ()
    ) -> None:
        # A background launch may outlive the LLM turn. Keep its collector alive;
        # failures skip AfterTool, so also observe the public execution status.
        nodes = tuple(nodes)
        while True:
            with self._lock:
                pending = [
                    call_id
                    for call_id, update in self._updates.items()
                    if update.image_state == "running"
                ]
                if not pending and not self._notifications and not self._notifying:
                    return
            if cancellation is not None:
                raise_if_cancelled(cancellation)
            for call_id in pending:
                self._poll_image(call_id, nodes)
            with self._lock:
                self._lock.wait(timeout=0.1)

    def _poll_image(self, call_id: str, nodes: Iterable[Node]) -> None:
        for node in nodes:
            try:
                state = node.control_tool_execution(call_id, wait_seconds=0.1)
            except ToolInputError as error:
                if error.code != "unknown_tool_call_id":
                    raise
                continue
            with self._lock:
                feedback = self._updates[call_id]
                if not feedback.settle_image(state["status"]):
                    return
                self._queue_update(call_id, feedback)
            self._notify_observers()
            return

    def approval(self, call_id: str, state: ApprovalState) -> None:
        self.update(call_id, approval_state=state)

    def progress(self, call_id: str, event: OperationProgress) -> None:
        with self._lock:
            state = self._updates.setdefault(call_id, _InvocationFeedback())
            if not state.advance_progress(event):
                return
            self._queue_update(call_id, state)
        self._notify_observers()


class ImageArguments(BeforeTool):
    def __init__(
        self,
        include_in_context: bool,
        feedback: ToolFeedback,
        *,
        image_routes: Callable[[], dict[str, bool]] | None = None,
        supports_image_edit: Callable[[], bool] | None = None,
    ) -> None:
        self.feedback = feedback
        self.include_in_context = include_in_context
        self.image_routes = image_routes
        self.supports_image_edit = supports_image_edit

    def handle(self, context: ToolContext) -> ToolArguments:
        arguments = {
            **context.arguments,
            "include_image_in_result": self.include_in_context,
        }
        # Some models serialize an omitted key as the literal "None". Using
        # that shared value makes a later edit conflict with the generation.
        key = arguments.get("idempotency_key")
        if isinstance(key, str) and key.strip().casefold() in {"", "none", "null"}:
            arguments.pop("idempotency_key")
        self._apply_attachment_routes(context.work_root, arguments)
        self.feedback.update(
            context.call_id,
            image_state="running",
            images_in_context=self.include_in_context,
        )
        return ToolArguments(
            arguments,
            on_progress=partial(self.feedback.progress, context.call_id),
        )

    def _apply_attachment_routes(
        self, work_root: Path, arguments: dict[str, Any]
    ) -> None:
        routes = self.image_routes() if self.image_routes else {}
        if not routes:
            return
        requested = arguments.get("images")
        if requested is None:
            requested = []
        if not isinstance(requested, list) or any(
            not isinstance(path, str) for path in requested
        ):
            return  # Leave malformed arguments to the tool's existing validation.

        excluded = {
            (work_root / path).resolve()
            for path, allowed in routes.items()
            if not allowed
        }
        if any((work_root / path).resolve() in excluded for path in requested):
            raise ToolInputError(
                app_text("errors_tools.tool_feedback.image_sent_to_llm_only")
            )

        selected = [path for path, allowed in routes.items() if allowed]
        if not selected:
            return
        if self.supports_image_edit is not None and not self.supports_image_edit():
            raise ToolInputError(
                app_text("errors_tools.tool_feedback.image_edit_unavailable")
            )

        unique_paths: dict[Path, str] = {}
        for path in [*selected, *requested]:
            unique_paths.setdefault((work_root / path).resolve(), path)
        arguments["images"] = list(unique_paths.values())


class ImagePreviews(AfterTool):
    def __init__(self, feedback: ToolFeedback) -> None:
        self.feedback = feedback

    def handle(self, context: ToolContext, result: Any) -> Any:
        urls = []
        images = result.get("images") if isinstance(result, dict) else None
        if isinstance(images, list):
            root = context.work_root.resolve()
            for item in images:
                if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                    continue
                try:
                    path = (root / item["path"]).resolve()
                    if path.is_relative_to(root):
                        urls.append(
                            "data:image/png;base64,"
                            + base64.b64encode(path.read_bytes()).decode("ascii")
                        )
                except (OSError, ValueError) as error:
                    # Preserve the tool result and other originals in this batch.
                    logger.warning(
                        app_text("errors_tools.tool_feedback.preview_unavailable"),
                        error,
                    )
        self.feedback.update(
            context.call_id,
            image_urls=urls,
            image_state="completed" if urls else "unavailable",
        )
        return result
