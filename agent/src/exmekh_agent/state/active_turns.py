"""In-memory state for model turns that outlive a browser page."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from weakref import WeakValueDictionary

from exmekh_agent.exmekh_bridge.agents.collector import TurnStreamCollector
from exmekh_agent.exmekh_bridge.models import ChatMessage, QueuedMessage
from exmekh_agent.exmekh_bridge.models.inference_timing import InferenceTiming
from exmekh_agent.exmekh_bridge.models.sessions import SteeredTurnCheckpoint


@dataclass(frozen=True)
class TurnSnapshot:
    started_at: float
    revision: int
    message: ChatMessage | None
    timing: InferenceTiming | None = None


@dataclass
class _ActiveTurn:
    task: asyncio.Task[None]
    collector: TurnStreamCollector
    started_at: float
    user_message_id: str | None = None
    revision: int = 0
    timing: InferenceTiming | None = None
    steering_ids: set[str] = field(default_factory=set)


class ActiveTurnRegistry:
    """Track running turns and pass queued work to a replacement page."""

    def __init__(self) -> None:
        self._turns: dict[str, _ActiveTurn] = {}
        self._queue_handoffs: set[str] = set()
        self._pending_responses: dict[str, ChatMessage] = {}
        self._update_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )

    @asynccontextmanager
    async def updating(self, session_id: str) -> AsyncIterator[None]:
        """Serialize submissions and history changes across pages of the same chat."""
        async with self._update_locks.setdefault(session_id, asyncio.Lock()):
            yield

    def is_updating(self, session_id: str) -> bool:
        lock = self._update_locks.get(session_id)
        return lock is not None and lock.locked()

    def start(
        self,
        session_id: str,
        task: asyncio.Task[None],
        collector: TurnStreamCollector,
        *,
        started_at: float,
        user_message_id: str | None = None,
    ) -> None:
        self._queue_handoffs.discard(session_id)
        self._turns[session_id] = _ActiveTurn(
            task, collector, started_at, user_message_id
        )
        task.add_done_callback(partial(self.finish, session_id))

    def is_running(self, session_id: str) -> bool:
        return session_id in self._turns

    def is_task(self, session_id: str, task: asyncio.Task[None]) -> bool:
        turn = self._turns.get(session_id)
        return turn is not None and turn.task is task

    def snapshot(self, session_id: str, *, after_revision: int) -> TurnSnapshot | None:
        turn = self._turns.get(session_id)
        if turn is None:
            return None
        message = (
            turn.collector.snapshot_message()
            if turn.revision != after_revision
            else None
        )
        return TurnSnapshot(turn.started_at, turn.revision, message, turn.timing)

    def set_timing(
        self, session_id: str, task: asyncio.Task[None], timing: InferenceTiming | None
    ) -> None:
        turn = self._turns.get(session_id)
        if turn is not None and turn.task is task and not task.cancelling():
            turn.timing = timing

    def steered_checkpoint(
        self, session_id: str, collector: TurnStreamCollector | None = None
    ) -> SteeredTurnCheckpoint | None:
        turn = self._turns.get(session_id)
        if (
            turn is None
            or turn.user_message_id is None
            or (collector is not None and turn.collector is not collector)
        ):
            return None
        revision = turn.revision
        response = turn.collector.snapshot_message()
        if not response.steering_messages:
            return None
        return SteeredTurnCheckpoint(
            user_message_id=turn.user_message_id,
            revision=revision,
            response=response,
        )

    def clear_tool_timing(self, session_id: str, task: asyncio.Task[None]) -> None:
        turn = self._turns.get(session_id)
        if (
            turn is not None
            and turn.task is task
            and turn.timing
            and turn.timing.preparing_tool
        ):
            turn.timing = None

    def mark_changed(self, session_id: str, collector: TurnStreamCollector) -> None:
        turn = self._turns.get(session_id)
        if turn is not None and turn.collector is collector:
            turn.revision += 1

    def finish(
        self,
        session_id: str,
        task: asyncio.Task[None],
        *,
        handoff_queue: bool = False,
    ) -> None:
        if not self.is_task(session_id, task):
            return
        del self._turns[session_id]
        if handoff_queue:
            self._queue_handoffs.add(session_id)

    def stop(self, session_id: str) -> bool:
        turn = self._turns.get(session_id)
        if turn is None or turn.task.done():
            return False
        turn.task.cancel()
        return True

    async def stop_and_wait(self, session_id: str) -> None:
        """Wait for final persistence before replacing a turn's history."""
        turn = self._turns.get(session_id)
        if turn is None:
            return
        if not turn.task.done():
            turn.task.cancel()
        await asyncio.gather(turn.task, return_exceptions=True)
        # Also covers cancellation before the task entered its own finally block.
        self.finish(session_id, turn.task)
        self._queue_handoffs.discard(session_id)

    def can_steer(self, session_id: str) -> bool:
        turn = self._turns.get(session_id)
        return bool(
            turn is not None
            and not turn.task.done()
            and not turn.task.cancelling()
            and turn.collector.can_steer
        )

    def steer(self, session_id: str, message: QueuedMessage) -> bool:
        if not self.can_steer(session_id):
            return False
        turn = self._turns[session_id]
        if message.id in turn.steering_ids or not turn.collector.steer(message):
            return False
        turn.steering_ids.add(message.id)
        turn.revision += 1
        return True

    def retain_response(self, session_id: str, message: ChatMessage) -> None:
        self._pending_responses[session_id] = message

    def pending_response(self, session_id: str) -> ChatMessage | None:
        return self._pending_responses.get(session_id)

    def discard_pending_response(self, session_id: str) -> None:
        self._pending_responses.pop(session_id, None)

    def reserved_queue_ids(self, session_id: str) -> set[str]:
        """Hide delivered guidance until its answer can commit the queue removal."""
        turn = self._turns.get(session_id)
        pending = self._pending_responses.get(session_id)
        return (turn.steering_ids if turn else set()) | {
            message.id for message in (pending.steering_messages if pending else ())
        }

    def cancel_and_forget(self, session_id: str) -> None:
        self.discard_pending_response(session_id)
        turn = self._turns.pop(session_id, None)
        self._queue_handoffs.discard(session_id)
        if turn is not None and not turn.task.done():
            turn.task.cancel()

    def cancel_all(self) -> None:
        """Cancel all tracked turns and clear pending queue handoffs."""
        for session_id in list(self._turns):
            self.cancel_and_forget(session_id)
        self._queue_handoffs.clear()
        self._pending_responses.clear()

    def claim_queue_handoff(self, session_id: str) -> bool:
        if self.is_updating(session_id) or session_id not in self._queue_handoffs:
            return False
        self._queue_handoffs.remove(session_id)
        return True


active_turns = ActiveTurnRegistry()
