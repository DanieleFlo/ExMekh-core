"""Isolated live DOM slots for flicker-free sub-agent streaming updates."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from nicegui import ui

from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ContentBlock,
    ReasoningBlock,
    SkillNode,
    ToolEvent,
    ToolInvocationKey,
)
from exmekh_agent.ui.chat.compaction_progress import CompactionProgressView
from exmekh_agent.ui.chat.image_progress import ImageProgressView, image_status_text
from exmekh_agent.ui.shared.markdown_parser import parse_markdown_to_html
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
    _image_progress: dict[ToolInvocationKey, list[ImageProgressView]] = field(
        default_factory=dict, init=False
    )
    _image_status: dict[ToolInvocationKey, list[ui.label]] = field(
        default_factory=dict, init=False
    )
    _last_execution_snapshot: ChatMessage | None = field(default=None, init=False)

    def is_alive(self) -> bool:
        return not self.container.is_deleted

    def reset_views(self) -> None:
        self._reasoning.clear()
        self._content.clear()
        self._timers.clear()
        self._compactions.clear()
        self._image_progress.clear()
        self._image_status.clear()

    def record_snapshot(self, message: ChatMessage) -> None:
        self._last_execution_snapshot = message.model_copy(deep=True)

    def has_same_execution_details(self, message: ChatMessage) -> bool:
        previous = self._last_execution_snapshot
        return previous is not None and (
            message.has_same_execution_details(previous)
            and [(block.id, block.end_time) for block in message.reasoning_blocks]
            == [(block.id, block.end_time) for block in previous.reasoning_blocks]
            and [block.id for block in message.content_blocks]
            == [block.id for block in previous.content_blocks]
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

    def register_image_progress(
        self, key: ToolInvocationKey, view: ImageProgressView
    ) -> None:
        self._image_progress.setdefault(key, []).append(view)

    def register_image_status(self, key: ToolInvocationKey, label: ui.label) -> None:
        self._image_status.setdefault(key, []).append(label)

    def apply_event(self, action: str, message: ChatMessage) -> bool:
        """Apply a streaming update in place; return False when a slot rebuild is needed."""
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
                self.update_image_progress(message.iter_tool_events())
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

    def update_image_progress(self, events: Iterable[ToolEvent]) -> None:
        if not self._image_progress and not self._image_status:
            return
        for event in events:
            for label in self._image_status.get(event.invocation_key, ()):
                if not label.is_deleted:
                    label.set_text(image_status_text(event))
            for view in self._image_progress.get(event.invocation_key, ()):
                if not view.is_deleted:
                    view.show(event)

    def tick_timers(self, now: float) -> None:
        if not self.is_alive():
            return
        for view in list(self._reasoning.values()):
            view.tick(now)
        for activity, label in list(self._timers):
            if not label.is_deleted:
                label.text = format_duration(activity.elapsed_seconds(now))
        for views in self._image_progress.values():
            for view in views:
                if not view.is_deleted:
                    view.refresh()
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
