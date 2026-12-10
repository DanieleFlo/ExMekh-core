"""Restore execution state through public ExMekh-Lib history and cache interfaces."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.core.cache.node_cache import NodeCache
from exmekh_lib.core.cache.tool_call_record import ToolCallRecord
from exmekh_lib.core.cache.user_message_codec import serialize_user_message
from exmekh_lib.core.models.assistant_message import ToolCall
from exmekh_lib.core.models.external_tool_output import ExternalToolOutput
from exmekh_lib.core.models.user_message import UserMessage
from exmekh_lib.core.tool_calls.execution_history import (
    ExecutionHistory,
    ExecutionHistoryEntry,
)

from exmekh_agent.exmekh_bridge.history.image_input import (
    deserialize_tool_attachments,
    deserialize_user_content,
)
from exmekh_agent.exmekh_bridge.history.recorded_output import RecordedToolOutput
from exmekh_agent.exmekh_bridge.history.skill_history import (
    inner_skill_history_messages,
    take_skill_for_call,
)
from exmekh_agent.exmekh_bridge.history.steering_history import (
    direct_steering_output_ids,
)
from exmekh_agent.exmekh_bridge.history.tool_calls import (
    parse_tool_calls,
    tool_result_for_call,
)
from exmekh_agent.exmekh_bridge.models import ChatMessage


@dataclass(frozen=True, slots=True)
class RecordedInvocation:
    call: ToolCall
    result: dict[str, Any] | None
    skill: dict[str, Any] | None

    @property
    def cancelled_before_execution(self) -> bool:
        return (
            self.result is not None
            and RecordedToolOutput.cancelled_before_execution(
                str(self.result.get("content") or "")
            )
        )

    def attachment_record(self) -> dict[str, Any] | None:
        payload = self.result.get("attachments") if self.result else None
        if isinstance(payload, dict):
            return payload
        if payload:
            attachment = deserialize_tool_attachments(payload)
            if attachment is not None:
                return serialize_user_message(attachment)
        return None

    @property
    def output(self) -> RecordedToolOutput | None:
        text = self.skill.get("output") if self.skill is not None else None
        if not text and self.result is not None:
            text = self.result.get("content")
        return RecordedToolOutput.parse(text)


def scope_events(
    history: list[dict[str, Any]],
    children: list[dict[str, Any]],
) -> Iterator[RecordedInvocation | dict[str, Any]]:
    """Pair each invocation once, with identical matching for all output types."""
    children_queue = list(children)
    for index, item in enumerate(history):
        if item.get("role") == "user":
            yield item
        if item.get("role") != "assistant":
            continue
        results = []
        for following_index in range(index + 1, len(history)):
            following = history[following_index]
            if following.get("role") != "tool":
                break
            results.append(following)
        for position, call in enumerate(parse_tool_calls(item.get("tool_calls")) or []):
            yield RecordedInvocation(
                call,
                tool_result_for_call(results, call.get_id(), position),
                take_skill_for_call(children_queue, call),
            )


class ExecutionHistoryRestorer:
    """Own chronological restoration; conversion never accesses ExMekh-Lib internals."""

    def __init__(
        self,
        history: ExecutionHistory,
        cache: NodeCache | None = None,
        restore_files: Callable[[ExternalToolOutput], ExternalToolOutput] | None = None,
    ) -> None:
        self._history = history
        self._cache = cache
        self._restore_files = restore_files
        self._entries_by_output_id: dict[str, list[ExecutionHistoryEntry]] = {}
        self._reference_owners: dict[tuple[str, str], set[str]] = {}
        self._open_skill_steering_ids: dict[str, list[str]] = {}

    def restore(self, messages: Sequence[ChatMessage]) -> None:
        previous_raw: list[dict[str, Any]] = []
        for message in messages:
            if message.role != "assistant":
                continue
            if message.raw_history:
                turn = message.turn_raw_history(previous_history=previous_raw)
                previous_raw = message.raw_history
                self._restore_scope(turn, message.skill_history_tree, "/")
            else:
                self._restore_legacy_events(message)

    def restore_turn_prefix(
        self,
        turn_history: list[dict[str, Any]],
        skill_tree: list[dict[str, Any]],
        *,
        open_skill_steering_ids: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        """Restore execution history and cache entries for an in-progress rewound turn."""
        self._open_skill_steering_ids = {
            call_id: list(ids)
            for call_id, ids in (open_skill_steering_ids or {}).items()
        }
        try:
            self._restore_scope(turn_history, skill_tree, "/")
        finally:
            self._open_skill_steering_ids = {}

    def _restore_scope(
        self,
        history: list[dict[str, Any]],
        children: list[dict[str, Any]],
        path: str,
        output: RecordedToolOutput | None = None,
        *,
        opening_call_id: str | None = None,
    ) -> None:
        events = list(scope_events(history, children))
        child_outputs = [
            event.output
            for event in events
            if isinstance(event, RecordedInvocation) and event.skill is not None
        ]
        direct_ids = direct_steering_output_ids(output, child_outputs)
        if not direct_ids and opening_call_id is not None:
            direct_ids = list(self._open_skill_steering_ids.get(opening_call_id, ()))
        steering_ids = iter(direct_ids)
        for event in events:
            if isinstance(event, RecordedInvocation):
                self._restore_invocation(event, path)
            elif path != "/":
                output_id = next(steering_ids, None)
                if output_id is not None:
                    self._restore_steering(event, output_id, path)

    def _restore_invocation(self, invocation: RecordedInvocation, path: str) -> None:
        if invocation.cancelled_before_execution:
            return
        call = invocation.call
        entry = self._history.record(call.get_name(), call.get_id())
        output = invocation.output
        if invocation.skill is not None:
            child_path = f"{path.rstrip('/')}/{call.get_name()}"
            self._restore_scope(
                inner_skill_history_messages(invocation.skill.get("history") or []),
                invocation.skill.get("children") or [],
                child_path,
                output,
                opening_call_id=call.get_id(),
            )
        if output is not None:
            self._restore_output(invocation, output, entry, path)

    def _restore_output(
        self,
        invocation: RecordedInvocation,
        output: RecordedToolOutput,
        entry: ExecutionHistoryEntry,
        path: str,
    ) -> None:
        if self._cache is None:
            return
        call = invocation.call
        is_reference = invocation.skill is None and (
            output.source == "UserMessage"
            or (bool(output.name) and output.name != call.get_name())
        )
        saved = self._cache.get(output.id)
        if is_reference and saved is not None and saved.name == output.name:
            self._attach_output(entry, output.id, self._cache)
            return
        # A transcript of a read cannot recreate missing attachment bytes.
        if output.source == "UserMessage":
            return
        source = (
            "DeepSkill"
            if invocation.skill is not None or output.source == "DeepSkill"
            else "Tool"
        )
        name = output.name if is_reference else call.get_name()
        attachment = invocation.attachment_record()
        if (
            attachment is None
            and saved is not None
            and saved.name == name
            and saved.tool_call_id == call.get_id()
        ):
            attachment = saved.user_message
        result: Any = {"text": output.body} if source == "DeepSkill" else output.body
        external = ExternalToolOutput.parse_manifest(output.body)
        if external is not None:
            if (
                saved is not None
                and saved.tool_call_id == call.get_id()
                and saved.external_output is not None
                and saved.external_output.files_available
            ):
                self._attach_output(entry, output.id, self._cache)
                return
            external = (
                self._restore_files(external)
                if self._restore_files is not None
                else replace(external, files_available=False)
            )
            result = None
        self._store_output(
            entry,
            ToolCallRecord(
                name=name,
                id=output.id,
                tool_call_id=None if is_reference else call.get_id(),
                args={} if is_reference else call.get_arguments(),
                result=result,
                skill_path=path,
                source=source,
                used_tools=output.used_tools,
                user_message=attachment,
                external_output=external,
            ),
            self._cache,
        )

    def _restore_steering(
        self, item: dict[str, Any], output_id: str, path: str
    ) -> None:
        entry = self._history.record(RUNTIME.steering_output_name, output_id)
        if self._cache is None:
            return
        message = UserMessage(deserialize_user_content(item.get("content")))
        self._store_output(
            entry,
            ToolCallRecord(
                name=RUNTIME.steering_output_name,
                id=output_id,
                args={},
                result=message.message_dump()["content"],
                skill_path=path,
                source="UserMessage",
                user_message=serialize_user_message(message),
            ),
            self._cache,
        )

    def _attach_output(
        self, entry: ExecutionHistoryEntry, output_id: str, cache: NodeCache
    ) -> None:
        entry.attach_output(output_id, cache.session_dir)
        self._entries_by_output_id.setdefault(output_id, []).append(entry)

    def _store_output(
        self, entry: ExecutionHistoryEntry, record: ToolCallRecord, cache: NodeCache
    ) -> None:
        existing_entries = self._entries_by_output_id.get(record.id)
        if (
            existing_entries
            and (previous := cache.get(record.id)) is not None
            and previous != record
        ):
            self._archive_previous_output(cache, previous, existing_entries)
        self._save_record(cache, record)
        self._attach_output(entry, record.id, cache)

    def _archive_previous_output(
        self,
        cache: NodeCache,
        previous: ToolCallRecord,
        entries: list[ExecutionHistoryEntry],
    ) -> None:
        """Keep old call links and skill references together when legacy IDs collide."""
        archived_id = f"restored-{entries[0].position}-{previous.id}"
        owners = self._reference_owners.pop((previous.name, previous.id), set())
        self._save_record(cache, replace(previous, id=archived_id))
        for owner_id in owners:
            owner = cache.get(archived_id if owner_id == previous.id else owner_id)
            if owner is None or owner.used_tools is None:
                continue
            references = tuple(
                replace(reference, id=archived_id)
                if (reference.name, reference.id) == (previous.name, previous.id)
                else reference
                for reference in owner.used_tools
            )
            if references != owner.used_tools:
                self._save_record(cache, replace(owner, used_tools=references))
        self._entries_by_output_id.pop(previous.id)
        for entry in entries:
            self._attach_output(entry, archived_id, cache)

    def _save_record(self, cache: NodeCache, record: ToolCallRecord) -> None:
        cache.store(record)
        for reference in record.used_tools or ():
            self._reference_owners.setdefault(
                (reference.name, reference.id), set()
            ).add(record.id)

    def _restore_legacy_events(self, message: ChatMessage) -> None:
        seen_call_ids: set[str] = set()
        for index, event in enumerate(message.tool_events):
            call_id = event.tool_call_id or f"call_{message.id[:8]}_{index}"
            if call_id not in seen_call_ids:
                self._history.record(event.tool_name, call_id)
                seen_call_ids.add(call_id)
