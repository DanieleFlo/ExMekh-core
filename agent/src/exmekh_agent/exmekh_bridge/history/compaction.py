"""Keep inspectable execution history independent of the model's working context."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from exmekh_lib.core.agents.deep_agent import (
    DeepAgentCompactionProgressEvent,
    DeepAgentHistoryCompactionEvent,
)
from pydantic import BaseModel, Field

from exmekh_agent.exmekh_bridge.history.recorded_history import RecordedHistory
from exmekh_agent.exmekh_bridge.history.tool_calls import parse_tool_calls
from exmekh_agent.utils.execution_clock import execution_timestamp


@dataclass(frozen=True, slots=True)
class CompactionActivity:
    id: str
    timestamp: float
    source: RecordedCompaction | DeepAgentCompactionProgressEvent

    @property
    def skill_path(self) -> str:
        return self.source.skill_path


def update_compaction_activity(
    active: list[CompactionActivity],
    event: DeepAgentCompactionProgressEvent,
    *,
    timestamp: float | None = None,
) -> bool:
    """Update a running operation, returning whether a new one started."""
    operation_id = event.progress.operation_id
    for index, activity in enumerate(active):
        if activity.id == operation_id:
            if event.progress.finished:
                active.pop(index)
            else:
                active[index] = replace(activity, source=event)
            return False
    if event.progress.finished:
        return False
    # Timeline entries use receipt time. The progress timer uses the provider's
    # monotonic start independently, so it cannot reorder a preceding tool.
    observed_at = execution_timestamp() if timestamp is None else timestamp
    active.append(CompactionActivity(operation_id, observed_at, event))
    return True


class RecordedCompaction(BaseModel):
    """One applied operation, independent of the number of replaced blocks."""

    id: str
    replacement_call_ids: list[str]
    after_tool_call_id: str | None = None
    following_user_count: int = 0
    skill_path: str = "/"
    depth: int = 0
    timestamp: float | None = None
    duration_seconds: float | None = None
    completed_summaries: int | None = None
    classification_batches: tuple[dict[str, Any], ...] = ()


class ModelContextCheckpoint(BaseModel):
    format_version: int = 1
    history: list[dict[str, Any]] = Field(default_factory=list)
    replacements: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    turn_start: int | None = None
    compactions: list[RecordedCompaction] = Field(default_factory=list)

    def expand(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Restore originals before their compaction marker, retaining both for inspection."""
        return [deepcopy(message) for message in self.iter_messages(messages)]

    def iter_messages(
        self, messages: Iterable[dict[str, Any]], active: frozenset[str] = frozenset()
    ) -> Iterator[dict[str, Any]]:
        """Yield borrowed messages in branch order, following active markers only."""
        for message in messages:
            calls = parse_tool_calls(message.get("tool_calls")) or []
            if message.get("role") == "assistant" and len(calls) == 1:
                call_id = calls[0].get_id()
                if call_id in self.replacements and call_id not in active:
                    yield from self.iter_messages(
                        self.replacements[call_id], active | {call_id}
                    )
            yield message

    def _recorded_history(self) -> RecordedHistory:
        return RecordedHistory(self.expand(self.history))

    def output_for_call(self, call_id: str) -> str | None:
        return self._recorded_history().output_for_call(call_id)

    def arguments_for_call(self, call_id: str) -> dict[str, Any]:
        return self._recorded_history().arguments_for_call(call_id)

    def retained_output_ids(self) -> Iterator[str]:
        yield from RecordedHistory(self.history).output_ids()
        for original in self.replacements.values():
            yield from RecordedHistory(original).output_ids()

    def expand_tree(self, tree: list[dict[str, Any]]) -> list[dict[str, Any]]:
        expanded = deepcopy(tree)
        pending = list(expanded)
        for skill in pending:
            if isinstance(skill.get("history"), list):
                skill["history"] = self.expand(skill["history"])
            pending.extend(skill.get("children") or [])
        return expanded


def latest_model_context(messages: Any) -> ModelContextCheckpoint | None:
    if not isinstance(messages, (list, tuple)):
        return None
    for message in reversed(messages):
        context = getattr(message, "model_context", None)
        if context is not None:
            return context.model_copy(deep=True)
    return None


def replay_model_context(messages: Sequence[Any]) -> list[Any] | None:
    """Replace the archived prefix, preserving every message after its checkpoint."""
    for index in range(len(messages) - 1, -1, -1):
        context = getattr(messages[index], "model_context", None)
        if context is not None:
            return deepcopy([*context.history, *messages[index + 1 :]])
    return None


class HistoryArchive:
    """Own replacement records, visible history and the current turn boundary."""

    def __init__(self, checkpoint: ModelContextCheckpoint | None = None) -> None:
        self._checkpoint = (
            checkpoint.model_copy(deep=True) if checkpoint else ModelContextCheckpoint()
        )
        self._prior_user_count = 0
        self._progress: dict[str, tuple[float, DeepAgentCompactionProgressEvent]] = {}

    def begin_turn(
        self,
        history: list[dict[str, Any]] | None = None,
        *,
        prior_user_count: int | None = None,
    ) -> None:
        self._checkpoint.compactions = []
        self._progress.clear()
        if history is not None:
            self._checkpoint.history = deepcopy(history)
        self._prior_user_count = (
            sum(message.get("role") == "user" for message in self._checkpoint.history)
            if prior_user_count is None
            else prior_user_count
        )
        self._checkpoint.turn_start = None

    def observe_compaction_progress(
        self, event: DeepAgentCompactionProgressEvent
    ) -> None:
        scope = event.skill_path
        previous = self._progress.get(scope)
        same_operation = previous is not None and (
            previous[1].progress.operation_id == event.progress.operation_id
        )
        if event.progress.phase == "failed":
            if same_operation:
                del self._progress[scope]
            return
        started = previous[0] if same_operation else execution_timestamp()
        self._progress[scope] = (started, event)

    def record_applied(self, event: DeepAgentHistoryCompactionEvent) -> None:
        self.record_compaction(
            event.replaced_history,
            history=event.history,
            skill_path=event.skill_path,
            depth=event.depth,
            classification_batches=event.classification_batches,
        )

    def record_compaction(
        self,
        replacements: dict[str, list[dict[str, Any]]],
        *,
        history: list[dict[str, Any]] | None = None,
        skill_path: str = "/",
        depth: int = 0,
        classification_batches: tuple[dict[str, Any], ...] = (),
    ) -> None:
        self._checkpoint.replacements.update(deepcopy(replacements))
        if not replacements:
            return
        operation_id = next(iter(replacements))
        if any(event.id == operation_id for event in self._checkpoint.compactions):
            return
        anchor = next(reversed(replacements))
        following_users = 0
        for item in reversed(history or []):
            if item.get("role") in {"tool", "function"} and item.get("tool_call_id"):
                anchor = item["tool_call_id"]
                break
            following_users += item.get("role") == "user"
        observed = self._progress.pop(skill_path, None)
        if observed and observed[1].progress.phase == "completed":
            timestamp, completed = observed
            progress = completed.progress
        else:
            timestamp, progress = execution_timestamp(), None
        self._checkpoint.compactions.append(
            RecordedCompaction(
                id=operation_id,
                replacement_call_ids=list(replacements),
                after_tool_call_id=anchor,
                following_user_count=following_users,
                skill_path=skill_path,
                depth=depth,
                timestamp=timestamp,
                duration_seconds=progress.elapsed_seconds()
                if progress is not None
                else None,
                completed_summaries=progress.completed_summaries
                if progress is not None
                else None,
                classification_batches=deepcopy(classification_batches),
            )
        )

    def update(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self._checkpoint.history = deepcopy(history)
        self._checkpoint.format_version = 2
        expanded = self.expand(history)
        user_indices = [
            index
            for index, message in enumerate(expanded)
            if message.get("role") == "user"
        ]
        if len(user_indices) > self._prior_user_count:
            self._checkpoint.turn_start = user_indices[self._prior_user_count] + 1
        return expanded

    def checkpoint(self) -> ModelContextCheckpoint | None:
        if not self._checkpoint.replacements:
            return None
        return self._checkpoint.model_copy(deep=True)

    def iter_messages(
        self, history: Iterable[dict[str, Any]]
    ) -> Iterator[dict[str, Any]]:
        """Stream read-only history without materializing the rest of the branch."""
        return self._checkpoint.iter_messages(history)

    def expand(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._checkpoint.expand(history)

    def expand_tree(self, tree: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._checkpoint.expand_tree(tree)
