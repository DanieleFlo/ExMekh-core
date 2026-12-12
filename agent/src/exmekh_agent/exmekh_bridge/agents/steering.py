"""Thread-safe access to steering for one running ExMekh-Lib turn."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from threading import Lock
from typing import Any

from exmekh_lib.core.models.user_message import UserMessage, UserMessageContent

from exmekh_agent.exmekh_bridge.history.image_input import (
    serialize_user_content,
    user_content,
)
from exmekh_agent.exmekh_bridge.history.recorded_history import RecordedHistory
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    QueuedMessage,
    SteeringInsertion,
)
from exmekh_agent.utils.execution_clock import execution_timestamp


class TurnSteering:
    """Accept guidance for a single run and retain it after the run closes."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._handler: Callable[[UserMessageContent], None] | None = None
        self._history_start: int | None = None
        self._messages: list[QueuedMessage] = []
        self._insertions: list[SteeringInsertion] = []
        self._closed = False
        self._image_content: dict[str, list[dict[str, Any]]] = {}

    def seed(
        self,
        messages: Sequence[QueuedMessage],
        insertions: Sequence[SteeringInsertion],
        *,
        history_start: int | None = None,
        image_content: Mapping[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        """Seed confirmed guidance retained from a rewound turn prefix."""
        with self._lock:
            self._messages = [item.model_copy(deep=True) for item in messages]
            self._insertions = [item.model_copy(deep=True) for item in insertions]
            if history_start is not None:
                self._history_start = history_start
            if image_content:
                self._image_content.update(deepcopy(dict(image_content)))

    def bind(
        self, handler: Callable[[UserMessageContent], None], *, history_start: int
    ) -> None:
        with self._lock:
            if self._closed:
                return
            self._handler = handler
            self._history_start = history_start

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._handler = None

    @property
    def available(self) -> bool:
        with self._lock:
            return self._handler is not None

    @property
    def history_start(self) -> int | None:
        with self._lock:
            return self._history_start

    def send(self, message: QueuedMessage) -> bool:
        """Queue guidance in ExMekh-Lib; confirmation arrives separately through its events."""
        with self._lock:
            if self._handler is None:
                return False
            try:
                self._handler(user_content(message.text, message.image_urls))
            except RuntimeError:
                # ExMekh-Lib may close the run between the UI check and the click.
                return False
            self._messages.append(message.model_copy(deep=True))
            return True

    def record_added(
        self,
        message: UserMessage,
        *,
        after_tool_call_id: str | None,
        tool_name: str | None,
        skill_path: str,
    ) -> bool:
        """Confirm the next accepted message in FIFO order, including repeated text."""
        with self._lock:
            index = len(self._insertions)
            if index >= len(self._messages):
                return False
            queued = self._messages[index]
            expected = UserMessage(user_content(queued.text, queued.image_urls))
            if message.message_dump() != expected.message_dump():
                return False
            if queued.image_urls:
                self._image_content[message.message_dump()["content"]] = (
                    serialize_user_content(message)
                )
            self._insertions.append(
                SteeringInsertion(
                    message_id=queued.id,
                    after_tool_call_id=after_tool_call_id,
                    tool_name=tool_name,
                    skill_path=skill_path,
                    timestamp=execution_timestamp(),
                )
            )
            return True

    def apply_to(self, message: ChatMessage) -> None:
        with self._lock:
            message.steering_insertions = [
                item.model_copy(deep=True) for item in self._insertions
            ]
            if self._messages:
                message.steering_messages = [
                    item.model_copy(deep=True) for item in self._messages
                ]
                message.raw_history_start = self._history_start
            RecordedHistory(
                message.raw_history, message.skill_history_tree
            ).restore_user_content(self._image_content)

    def image_routes(self) -> dict[str, bool]:
        with self._lock:
            routes = {}
            for message in self._messages[: len(self._insertions)]:
                routes.update(message.image_tool_routes())
            return routes
