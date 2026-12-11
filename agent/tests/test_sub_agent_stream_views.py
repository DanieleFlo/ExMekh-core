from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ContentBlock,
    ReasoningBlock,
    SkillNode,
    ToolEvent,
)
from exmekh_agent.exmekh_bridge.models.inference_timing import InferenceTiming
from exmekh_agent.ui.chat.sub_agent_stream import (
    SubAgentCardSlot,
    SubAgentStreamRegistry,
    SubAgentStreamSlot,
)


@pytest.fixture
def slot():
    return SubAgentStreamSlot("worker", "message", SimpleNamespace(is_deleted=False))


def test_stream_updates_only_existing_rendered_blocks(slot):
    empty = ChatMessage(role="assistant")
    assert not slot.apply_event("reasoning", empty)
    assert not slot.apply_event("token", empty)
    assert not slot.apply_event("history", empty)
    assert not slot.apply_event("compaction", empty)
    assert slot.apply_event("started", empty)

    thought = ReasoningBlock(content="**Thinking**", timestamp=10)
    answer = ContentBlock(content="**Answer**")
    message = ChatMessage(
        role="assistant", reasoning_blocks=[thought], content_blocks=[answer]
    )
    assert not slot.apply_event("reasoning", message)
    assert not slot.apply_event("token", message)

    reasoning = SimpleNamespace(is_deleted=False, content="")
    timer = SimpleNamespace(is_deleted=False, text="")
    content = SimpleNamespace(is_deleted=False, content="")
    slot.register_reasoning(thought, reasoning, timer)
    slot.register_content(answer.id, content)
    assert slot.apply_event("reasoning", message)
    assert slot.apply_event("token", message)
    assert "<strong>Thinking</strong>" in reasoning.content
    assert "<strong>Answer</strong>" in content.content

    slot.record_snapshot(message)
    assert slot.apply_event("history", message)
    thought.finalize_timing(now=12)
    assert not slot.apply_event("history", message)
    message.reasoning_blocks[0].end_time = None
    message.content_blocks.append(ContentBlock(content="Another block"))
    assert not slot.apply_event("skill", message)
    message.content_blocks.pop()
    assert slot.apply_event("skill", message)

    reasoning.is_deleted = content.is_deleted = timer.is_deleted = True
    assert not slot.apply_event("reasoning", message)
    assert not slot.apply_event("token", message)
    slot.tick_timers(15)
    assert timer.text == ""
    slot.reset_views()
    assert not slot.apply_event("reasoning", message)


def test_inference_timing_restores_and_updates_in_place(slot, monkeypatch):
    monkeypatch.setattr(
        "exmekh_agent.ui.chat.sub_agent_stream.execution_timestamp", lambda: 12.0
    )
    message = ChatMessage(role="assistant", timestamp=10)
    message.observe_inference_timing(InferenceTiming("prefill", 125, 25), now=10)
    label = Mock(is_deleted=False)
    slot.bind_timing(message, label)
    label.set_text.assert_called_once_with("Prefill 25% 125.0 tok/s · 2s")
    label.set_visibility.assert_called_once_with(True)

    message.observe_inference_timing(InferenceTiming("decode", 42), now=12)
    assert slot.apply_event("timing", message)
    label.set_text.assert_called_with("Decode 42.0 tok/s · 2s")

    slot.tick_timers(15)
    label.set_text.assert_called_with("Decode 42.0 tok/s · 5s")

    message.append_reasoning("Choose a tool", timestamp=15)
    slot.record_snapshot(message)
    message.observe_inference_timing(InferenceTiming("tool", 20), now=16)
    assert not slot.apply_event("timing", message)

    slot.record_snapshot(message)
    message.observe_inference_timing(
        InferenceTiming("tool", None, awaiting_tool=True), now=17
    )
    assert slot.apply_event("timing", message)
    label.set_text.assert_called_with("Starting tool… · 2s")

    message.observe_inference_timing(None, now=18)
    assert slot.apply_event("timing", message)
    label.set_visibility.assert_called_with(False)


def test_progress_updates_and_ticks_skip_deleted_widgets(slot):
    tool = ToolEvent(tool_name="generate_image", status="running", timestamp=5)
    message = ChatMessage(role="assistant", tool_events=[tool])
    assert not slot.apply_event("tool", message)
    slot.record_snapshot(message)
    assert slot.apply_event("tool", message)

    label = Mock(is_deleted=False)
    deleted_label = Mock(is_deleted=True)
    progress = Mock(is_deleted=False)
    deleted_progress = Mock(is_deleted=True)
    for widget in (label, deleted_label):
        slot.image_progress.add_label(tool, widget)
    for widget in (progress, deleted_progress):
        slot.image_progress.add_view(tool, widget)
    assert slot.apply_event("tool", message)
    label.set_text.assert_called_once()
    progress.show.assert_called_once_with(tool)
    deleted_label.set_text.assert_not_called()
    deleted_progress.show.assert_not_called()

    slot.image_progress.update([ToolEvent(tool_name="other")])
    label.set_text.assert_called_once()
    timer = SimpleNamespace(is_deleted=False, text="")
    deleted_timer = SimpleNamespace(is_deleted=True, text="")
    slot.register_timer(tool, timer)
    slot.register_timer(SkillNode(start_time=5), deleted_timer)
    compaction = Mock()
    slot.register_compaction("compact", compaction)
    slot.tick_timers(10)
    assert timer.text == "5s"
    assert deleted_timer.text == ""
    progress.refresh.assert_called_once()
    deleted_progress.refresh.assert_not_called()
    compaction.refresh.assert_called_once()

    slot.container.is_deleted = True
    slot.tick_timers(20)
    assert timer.text == "5s"
    progress.refresh.assert_called_once()


def test_registry_replaces_views_for_remounted_containers(slot):
    registry = SubAgentStreamRegistry()
    other = SubAgentStreamSlot(
        slot.conversation_id, slot.message_id, Mock(is_deleted=False)
    )
    registry.register_stream_slot(slot)
    registry.register_stream_slot(other)
    replacement = SubAgentStreamSlot(
        slot.conversation_id, slot.message_id, slot.container
    )
    registry.register_stream_slot(replacement)
    assert registry.stream_slots_for(slot.message_id) == [other, replacement]

    tool = ToolEvent(tool_name="call_sub_agent")
    first = SubAgentCardSlot("delegate", tool, None, slot.container)
    second = SubAgentCardSlot("delegate", tool, None, other.container)
    registry.register_card_slot(first)
    registry.register_card_slot(second)
    registry.register_card_slot(first)
    assert registry.card_slots_for("delegate") == [second, first]

    for item in (slot, other):
        item.container.is_deleted = True
    registry.tick_timers(42)
    assert registry.stream_slots_for(slot.message_id) == []
    registry.register_card_slot(first)
    assert registry.card_slots_for("delegate") == []
    registry.clear()
