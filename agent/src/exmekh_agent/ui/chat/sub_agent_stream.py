"""Isolated live DOM slots for flicker-free sub-agent streaming updates."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from nicegui import ui

from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ContentBlock,
    ReasoningBlock,
    SkillNode,
    ToolEvent,
)
from exmekh_agent.ui.chat.compaction_progress import CompactionProgressView
from exmekh_agent.ui.chat.image_progress import ImageProgressBindings
from exmekh_agent.ui.chat.inference_timing import (
    TIMING_LABEL_CLASSES,
    format_inference_timing,
)
from exmekh_agent.ui.shared.markdown_parser import parse_markdown_to_html
from exmekh_agent.utils.execution_clock import execution_timestamp
from exmekh_agent.utils.formatting import format_duration


@dataclass
class LiveReasoningView:
    """Mutable DOM bindings for one active reasoning block."""

    block: ReasoningBlock
    html: ui.html
    timer: ui.label

    def update_content(self, block: ReasoningBlock) -> bool:
        if self.html.is_deleted:
            return False
        self.block = block
        self.html.content = parse_markdown_to_html(block.content)
        return True

    def tick(self, now: float) -> None:
        if not self.timer.is_deleted:
            self.timer.text = format_duration(self.block.elapsed_seconds(now))


@dataclass
class SubAgentStreamSlot:
    """Isolated live activity column for one streaming sub-agent message."""

    conversation_id: str
    message_id: str
    container: ui.column
    _reasoning: dict[str, LiveReasoningView] = field(default_factory=dict, init=False)
    _content: dict[str, ui.html] = field(default_factory=dict, init=False)
    _timers: list[tuple[SkillNode | ToolEvent, ui.label]] = field(
        default_factory=list, init=False
    )
    _compactions: dict[str, CompactionProgressView] = field(
        default_factory=dict, init=False
    )
    image_progress: ImageProgressBindings = field(
        default_factory=ImageProgressBindings, init=False
    )
    _last_execution_snapshot: ChatMessage | None = field(default=None, init=False)
    _timing_label: ui.label | None = field(default=None, init=False)
    _timing_message: ChatMessage | None = field(default=None, init=False)

    def is_alive(self) -> bool:
        return not self.container.is_deleted

    @contextmanager
    def rebuild(self, message: ChatMessage) -> Iterator[None]:
        """Replace the activity and reattach its incremental updates."""
        self.reset_views()
        self.container.clear()
        with self.container:
            yield
            self.bind_timing(message, ui.label().classes(TIMING_LABEL_CLASSES))
        self.record_snapshot(message)

    def reset_views(self) -> None:
        self._reasoning.clear()
        self._content.clear()
        self._timers.clear()
        self._compactions.clear()
        self.image_progress.clear()
        self._timing_label = None
        self._timing_message = None

    def bind_timing(self, message: ChatMessage, label: ui.label) -> None:
        self._timing_label = label
        self._timing_message = message
        self._refresh_timing(execution_timestamp())

    def _refresh_timing(self, now: float) -> None:
        label, message = self._timing_label, self._timing_message
        if label is None or label.is_deleted or message is None:
            return
        timing = message.inference_timing
        label.set_visibility(timing is not None)
        if timing is not None:
            label.set_text(
                format_inference_timing(message.elapsed_seconds(now), timing)
            )

    def record_snapshot(self, message: ChatMessage) -> None:
        self._last_execution_snapshot = message.model_copy(deep=True)

    def has_same_execution_details(self, message: ChatMessage) -> bool:
        previous = self._last_execution_snapshot
        return previous is not None and (
            message.has_same_execution_details(previous)
            and message.has_same_activity_blocks(previous)
        )

    def register_reasoning(
        self, block: ReasoningBlock, html: ui.html, timer: ui.label
    ) -> None:
        self._reasoning[block.id] = LiveReasoningView(
            block=block, html=html, timer=timer
        )

    def register_content(self, block_id: str, element: ui.html) -> None:
        self._content[block_id] = element

    def register_timer(self, activity: SkillNode | ToolEvent, label: ui.label) -> None:
        self._timers.append((activity, label))

    def register_compaction(
        self, activity_id: str, view: CompactionProgressView
    ) -> None:
        self._compactions[activity_id] = view

    def apply_event(self, action: str, message: ChatMessage) -> bool:
        """Apply a streaming update in place; return False when a slot rebuild is needed."""
        if action in {"timing", "tool"}:
            self._timing_message = message
            self._refresh_timing(execution_timestamp())
        if action == "timing":
            previous = self._last_execution_snapshot
            timing = message.inference_timing
            return (
                timing is None
                or not timing.preparing_tool
                or previous is None
                or message.has_same_activity_blocks(previous)
            )
        if action == "reasoning":
            return bool(message.reasoning_blocks) and self.update_reasoning(
                message.reasoning_blocks[-1]
            )
        if action == "token":
            return bool(message.content_blocks) and self.update_content(
                message.content_blocks[-1]
            )
        if action == "tool":
            if self.has_same_execution_details(message):
                self.image_progress.update(message.iter_tool_events())
                return True
            return False
        if action == "compaction":
            return False
        if action in {"skill", "history"}:
            return self.has_same_execution_details(message)
        return True

    def update_reasoning(self, block: ReasoningBlock) -> bool:
        view = self._reasoning.get(block.id)
        if view is None:
            return False
        return view.update_content(block)

    def update_content(self, block: ContentBlock) -> bool:
        element = self._content.get(block.id)
        if element is None or element.is_deleted:
            return False
        element.content = parse_markdown_to_html(block.content)
        return True

    def tick_timers(self, now: float) -> None:
        if not self.is_alive():
            return
        self._refresh_timing(now)
        for view in list(self._reasoning.values()):
            view.tick(now)
        for activity, label in list(self._timers):
            if not label.is_deleted:
                label.text = format_duration(activity.elapsed_seconds(now))
        self.image_progress.tick()
        for view in self._compactions.values():
            view.refresh()


@dataclass
class SubAgentCardSlot:
    """Isolated outer wrapper for one inline call_sub_agent invocation."""

    delegation_id: str
    event: ToolEvent
    parent_message: ChatMessage | None
    container: ui.column
    parent_live: bool = True

    def is_alive(self) -> bool:
        return not self.container.is_deleted


class SubAgentStreamRegistry:
    """Own lookup, deleted-element pruning, and timer ticks for sub-agent slots."""

    def __init__(self) -> None:
        self._stream_slots: dict[str, list[SubAgentStreamSlot]] = {}
        self._card_slots: dict[str, list[SubAgentCardSlot]] = {}

    def register_stream_slot(self, slot: SubAgentStreamSlot) -> None:
        alive = [
            existing
            for existing in self._stream_slots.get(slot.message_id, ())
            if existing.is_alive() and existing.container is not slot.container
        ]
        alive.append(slot)
        self._stream_slots[slot.message_id] = alive

    def register_card_slot(self, slot: SubAgentCardSlot) -> None:
        alive = [
            existing
            for existing in self._card_slots.get(slot.delegation_id, ())
            if existing.is_alive() and existing.container is not slot.container
        ]
        alive.append(slot)
        self._card_slots[slot.delegation_id] = alive

    def stream_slots_for(self, message_id: str) -> list[SubAgentStreamSlot]:
        alive = [
            slot for slot in self._stream_slots.get(message_id, ()) if slot.is_alive()
        ]
        if alive:
            self._stream_slots[message_id] = alive
        else:
            self._stream_slots.pop(message_id, None)
        return alive

    def card_slots_for(self, delegation_id: str) -> list[SubAgentCardSlot]:
        alive = [
            slot for slot in self._card_slots.get(delegation_id, ()) if slot.is_alive()
        ]
        if alive:
            self._card_slots[delegation_id] = alive
        else:
            self._card_slots.pop(delegation_id, None)
        return alive

    def tick_timers(self, now: float) -> None:
        for message_id in list(self._stream_slots):
            for slot in self.stream_slots_for(message_id):
                slot.tick_timers(now)

    def clear(self) -> None:
        self._stream_slots.clear()
        self._card_slots.clear()
