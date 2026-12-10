"""Rewind an assistant turn to a confirmed steering boundary, preserving prior work."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.core.agents.node import RestoredSkillExecution, RestoredSkillFrame
from exmekh_lib.core.cache.node_cache import NodeCache
from exmekh_lib.core.models.assistant_message import AssistantMessage, ToolCall
from exmekh_lib.core.models.tool_output_reference import ToolOutputReference
from exmekh_lib.core.models.user_message import UserMessage
from exmekh_lib.core.tool_calls.execution_history import ExecutionHistory
from exmekh_lib.interfaces.message import Message

from exmekh_agent.exmekh_bridge.agents.execution_restore import ExecutionHistoryRestorer
from exmekh_agent.exmekh_bridge.history.converter import (
    convert_to_exmekh_messages,
    exmekh_message_to_raw_dict,
    raw_dict_to_exmekh_message,
)
from exmekh_agent.exmekh_bridge.history.image_input import (
    serialize_user_content,
    user_content,
)
from exmekh_agent.exmekh_bridge.history.recorded_output import RecordedToolOutput
from exmekh_agent.exmekh_bridge.history.skill_history import (
    skill_opening_call_id,
)
from exmekh_agent.exmekh_bridge.history.steering_history import (
    direct_steering_output_ids,
)
from exmekh_agent.exmekh_bridge.history.tool_calls import parse_tool_calls
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    QueuedMessage,
    SkillNode,
    SteeringInsertion,
    ToolEvent,
)


@dataclass(frozen=True, slots=True)
class SteeringTurnResume:
    """Validated rewind plan to resume inside an existing assistant turn or skill."""

    turn_index: int
    cutoff_timestamp: float
    initiating_user: ChatMessage
    edited_steering: ChatMessage
    preserved_turn: ChatMessage
    prior_messages: tuple[Message[Any], ...]
    active_skills: tuple[RestoredSkillFrame, ...]
    completed_skills: tuple[RestoredSkillExecution, ...]
    active_skill_nodes: tuple[SkillNode, ...]
    base_prefix_count: int
    prior_user_count: int
    raw_history_start: int
    steering_image_content: dict[str, list[dict[str, Any]]]
    restoration_turn_history: tuple[dict[str, Any], ...]
    restoration_skill_tree: tuple[dict[str, Any], ...]
    open_skill_steering_ids: dict[str, tuple[str, ...]]

    def restore_turn_execution_state(
        self,
        execution_history: ExecutionHistory,
        node_cache: NodeCache,
        *,
        restore_files: Any = None,
    ) -> None:
        """Restore pre-steering tools, skills and steerings via public ExMekh-Lib APIs."""
        restorer = ExecutionHistoryRestorer(
            execution_history, node_cache, restore_files=restore_files
        )
        restorer.restore_turn_prefix(
            deepcopy(list(self.restoration_turn_history)),
            deepcopy(list(self.restoration_skill_tree)),
            open_skill_steering_ids=self.open_skill_steering_ids,
        )


@dataclass(slots=True)
class _ActiveLevelSlice:
    skill: SkillNode
    orig_dict: dict[str, Any]
    start_index: int
    completed_children_execs: list[RestoredSkillExecution]
    completed_children_dicts: list[dict[str, Any]]
    kept_slice: list[dict[str, Any]]
    restoration_slice: list[dict[str, Any]]


def build_steering_turn_rewind(
    session: ChatSession,
    message_id: str,
    replacement: ChatMessage,
) -> SteeringTurnResume | None:
    """Build a mid-turn rewind plan when editing a confirmed steering message.

    Returns ``None`` when the edited message is not a confirmed steering message
    inside a turn with recorded history, allowing callers to fall back to a
    full turn restart.
    """
    if replacement.role != "user":
        return None
    messages = session.message_history()
    located = _locate_steering_turn(messages, message_id)
    if located is None:
        return None
    turn_index, initiating_user, owning_msg, original_guidance = located
    if not owning_msg.raw_history:
        return None

    confirmed = owning_msg.confirmed_steering_insertions()
    target_pos = next(
        (
            index
            for index, insertion in enumerate(confirmed)
            if insertion.message_id == message_id
        ),
        None,
    )
    if target_pos is None:
        return None
    target_insertion = confirmed[target_pos]

    timeline = owning_msg.execution_timeline(include_stream=True)
    skill_chain = timeline.skill_chain_for_insertion(message_id)
    if target_insertion.skill_path != "/" and not skill_chain:
        return None
    if any(not skill.opening_tool_call_id for skill in skill_chain):
        return None

    base_before_exmekh = convert_to_exmekh_messages(messages[: turn_index - 1])
    initiating_exmekh = convert_to_exmekh_messages([initiating_user])
    if len(initiating_exmekh) != 1:
        return None
    base_prior_exmekh = [*base_before_exmekh, *initiating_exmekh]
    base_prefix_count = len(base_before_exmekh)
    prior_user_count = sum(
        1 for msg in base_before_exmekh if msg.get_role_name() == "user"
    )
    raw_history_start = base_prefix_count + 2

    turn_root = _extract_working_turn_root(
        messages[:turn_index], owning_msg, prior_user_count
    )
    if turn_root is None:
        return None

    guidance_by_id = {item.id: item for item in owning_msg.steering_messages}
    target_scope_ids = tuple(skill.id for skill in skill_chain)
    earlier_in_scope = [
        guidance_by_id[ins.message_id]
        for ins in confirmed[:target_pos]
        if tuple(
            skill.id for skill in timeline.skill_chain_for_insertion(ins.message_id)
        )
        == target_scope_ids
        and ins.message_id in guidance_by_id
    ]

    spliced = _splice_turn_history(
        turn_root=turn_root,
        skill_tree=owning_msg.skill_history_tree,
        skill_chain=skill_chain,
        base_len=len(base_prior_exmekh),
        earlier_in_scope=earlier_in_scope,
        original_guidance=original_guidance,
        target_insertion=target_insertion,
    )
    if spliced is None:
        return None

    (
        spliced_raw,
        completed_root_execs,
        completed_root_dicts,
        active_levels,
        restoration_root_slice,
    ) = spliced

    pending_calls: list[ToolCall] = []
    spliced_exmekh = [
        raw_dict_to_exmekh_message(item, pending_tool_calls=pending_calls)
        for item in spliced_raw
    ]
    if pending_calls:
        return None

    prior_messages = tuple([*base_prior_exmekh, *spliced_exmekh])
    active_frames, open_skill_steering_ids = _build_active_frames(active_levels)
    for frame in active_frames:
        if not (0 <= frame.start_index < len(prior_messages)) or not isinstance(
            prior_messages[frame.start_index], AssistantMessage
        ):
            return None

    kept_call_ids = _collect_kept_call_ids(
        spliced_raw, completed_root_dicts, active_levels
    )
    completed_call_ids = {
        call_id
        for entry in (
            *completed_root_dicts,
            *(
                child
                for level in active_levels
                for child in level.completed_children_dicts
            ),
        )
        if (call_id := skill_opening_call_id(entry)) is not None
    }
    cutoff_time = _resolve_cutoff_timestamp(
        owning_msg, target_insertion, original_guidance, kept_call_ids
    )

    edited_user_msg = replacement.model_copy(
        deep=True,
        update={"id": original_guidance.id, "timestamp": original_guidance.created_at},
    )
    edited_queued = QueuedMessage.from_user_message(edited_user_msg)
    edited_insertion = target_insertion.model_copy(
        deep=True,
        update=(
            {"timestamp": cutoff_time} if target_insertion.timestamp is None else {}
        ),
    )

    earlier_confirmed_insertions = [
        ins.model_copy(deep=True) for ins in confirmed[:target_pos]
    ]
    earlier_confirmed_messages = [
        guidance_by_id[ins.message_id].model_copy(deep=True)
        for ins in confirmed[:target_pos]
        if ins.message_id in guidance_by_id
    ]
    preserved_steering_messages = [*earlier_confirmed_messages, edited_queued]
    preserved_steering_insertions = [*earlier_confirmed_insertions, edited_insertion]

    edited_raw_user = exmekh_message_to_raw_dict(
        UserMessage(user_content(edited_queued.text, edited_queued.image_urls))
    )
    preserved_raw_history = [
        *(
            [deepcopy(owning_msg.raw_history[0])]
            if owning_msg.raw_history
            and str(owning_msg.raw_history[0].get("role", "")).lower() == "system"
            else [{"role": "system", "content": ""}]
        ),
        *(exmekh_message_to_raw_dict(msg) for msg in prior_messages),
        deepcopy(edited_raw_user),
    ]
    preserved_skill_tree = _build_preserved_skill_tree(
        completed_root_dicts, active_levels, edited_raw_user
    )
    restoration_skill_tree = _build_restoration_skill_tree(
        completed_root_dicts, active_levels
    )

    preserved_skills, reopened_chain = _trim_skills(
        owning_msg.skills,
        skill_chain=skill_chain,
        kept_call_ids=kept_call_ids,
        completed_call_ids=completed_call_ids,
        cutoff_time=cutoff_time,
    )
    if len(reopened_chain) != len(skill_chain):
        return None

    preserved_tools = _trim_tool_events(
        owning_msg.tool_events, kept_call_ids=kept_call_ids, cutoff_time=cutoff_time
    )
    preserved_reasoning = [
        block.model_copy(deep=True)
        for block in owning_msg.reasoning_blocks
        if block.timestamp < cutoff_time
    ]
    for block in preserved_reasoning:
        block.finalize_timing(now=min(block.end_time or cutoff_time, cutoff_time))
    preserved_content_blocks = [
        block.model_copy(deep=True)
        for block in owning_msg.content_blocks
        if block.timestamp < cutoff_time
    ]

    preserved_turn = ChatMessage(
        role="assistant",
        content="".join(
            block.content for block in preserved_content_blocks if block.depth == 0
        ),
        reasoning_content="".join(block.content for block in preserved_reasoning),
        reasoning_blocks=preserved_reasoning,
        content_blocks=preserved_content_blocks,
        final_content_block_id=None,
        tool_events=preserved_tools,
        skills=preserved_skills,
        raw_history=preserved_raw_history,
        model_context=None,
        raw_history_start=raw_history_start,
        steering_messages=preserved_steering_messages,
        steering_insertions=preserved_steering_insertions,
        skill_history_tree=preserved_skill_tree,
        context_usage=None,
        timestamp=owning_msg.timestamp,
        duration_seconds=None,
        is_streaming=True,
        error=None,
    )
    preserved_turn.image_urls = preserved_turn.generated_image_urls()

    steering_image_content = _collect_steering_image_content(
        preserved_steering_messages
    )

    return SteeringTurnResume(
        turn_index=turn_index,
        cutoff_timestamp=cutoff_time,
        initiating_user=initiating_user.model_copy(deep=True),
        edited_steering=edited_user_msg,
        preserved_turn=preserved_turn,
        prior_messages=prior_messages,
        active_skills=tuple(active_frames),
        completed_skills=tuple(completed_root_execs),
        active_skill_nodes=tuple(reopened_chain),
        base_prefix_count=base_prefix_count,
        prior_user_count=prior_user_count,
        raw_history_start=raw_history_start,
        steering_image_content=steering_image_content,
        restoration_turn_history=tuple(deepcopy(restoration_root_slice)),
        restoration_skill_tree=tuple(restoration_skill_tree),
        open_skill_steering_ids=open_skill_steering_ids,
    )


def _locate_steering_turn(
    messages: Sequence[ChatMessage], message_id: str
) -> tuple[int, ChatMessage, ChatMessage, QueuedMessage] | None:
    for index, message in enumerate(messages):
        if message.role != "assistant":
            continue
        guidance = next(
            (item for item in message.steering_messages if item.id == message_id),
            None,
        )
        if guidance is None:
            continue
        if index == 0 or messages[index - 1].role != "user":
            return None
        return index, messages[index - 1], message, guidance
    return None


def _extract_working_turn_root(
    prior_messages: Sequence[ChatMessage],
    owning_msg: ChatMessage,
    prior_user_count: int,
) -> list[dict[str, Any]] | None:
    if owning_msg.model_context is not None and owning_msg.model_context.history:
        user_indices = [
            idx
            for idx, item in enumerate(owning_msg.model_context.history)
            if str(item.get("role", "")).lower() == "user"
        ]
        if len(user_indices) > prior_user_count:
            return deepcopy(
                owning_msg.model_context.history[user_indices[prior_user_count] + 1 :]
            )
    previous_raw = next(
        (
            msg.raw_history
            for msg in reversed(prior_messages)
            if msg.role == "assistant" and msg.raw_history
        ),
        None,
    )
    return deepcopy(owning_msg.turn_raw_history(previous_history=previous_raw))


def _splice_turn_history(
    *,
    turn_root: list[dict[str, Any]],
    skill_tree: list[dict[str, Any]],
    skill_chain: list[SkillNode],
    base_len: int,
    earlier_in_scope: list[QueuedMessage],
    original_guidance: QueuedMessage,
    target_insertion: SteeringInsertion,
) -> (
    tuple[
        list[dict[str, Any]],
        list[RestoredSkillExecution],
        list[dict[str, Any]],
        list[_ActiveLevelSlice],
        list[dict[str, Any]],
    ]
    | None
):
    if not skill_chain:
        cut_idx = _find_steering_cut_index(
            turn_root,
            min_idx=0,
            earlier_in_scope=earlier_in_scope,
            original_guidance=original_guidance,
            target_insertion=target_insertion,
        )
        if cut_idx is None:
            return None
        root_slice = deepcopy(turn_root[:cut_idx])
        completed_execs, completed_dicts = _collect_completed_skills(
            root_slice, skill_tree
        )
        return root_slice, completed_execs, completed_dicts, [], root_slice

    outer = skill_chain[0]
    assert outer.opening_tool_call_id is not None
    open_idx = _find_opening_index(turn_root, outer.opening_tool_call_id, outer.name)
    if open_idx is None:
        return None
    spliced_raw: list[dict[str, Any]] = deepcopy(turn_root[:open_idx])
    completed_root_execs, completed_root_dicts = _collect_completed_skills(
        spliced_raw, skill_tree, exclude_call_id=outer.opening_tool_call_id
    )

    current_tree = skill_tree
    active_levels: list[_ActiveLevelSlice] = []
    restoration_root_slice: list[dict[str, Any]] = deepcopy(spliced_raw)

    for level, skill_node in enumerate(skill_chain):
        assert skill_node.opening_tool_call_id is not None
        skill_dict = _find_skill_dict(
            current_tree, skill_node.opening_tool_call_id, skill_node.name
        )
        if skill_dict is None:
            return None
        scope_hist = deepcopy(skill_dict.get("history") or [])
        if not scope_hist:
            return None
        if (
            _find_opening_index(
                scope_hist[:1], skill_node.opening_tool_call_id, skill_node.name
            )
            is None
        ):
            return None
        min_idx = _opening_batch_end(scope_hist, 0)
        frame_start_index = base_len + len(spliced_raw)

        if level == 0:
            restoration_root_slice.extend(deepcopy(scope_hist[:min_idx]))

        children_tree = skill_dict.get("children") or []
        if level < len(skill_chain) - 1:
            next_skill = skill_chain[level + 1]
            assert next_skill.opening_tool_call_id is not None
            next_open_idx = _find_opening_index(
                scope_hist,
                next_skill.opening_tool_call_id,
                next_skill.name,
                start=min_idx,
            )
            if next_open_idx is None:
                return None
            next_skill_dict = _find_skill_dict(
                children_tree, next_skill.opening_tool_call_id, next_skill.name
            )
            if next_skill_dict is None:
                return None
            next_scope_hist = next_skill_dict.get("history") or []
            if not next_scope_hist:
                return None
            next_opening_len = _opening_batch_end(next_scope_hist, 0)
            kept_slice = deepcopy(scope_hist[:next_open_idx])
            restoration_slice = [
                *deepcopy(kept_slice),
                *deepcopy(next_scope_hist[:next_opening_len]),
            ]
            completed_execs, completed_dicts = _collect_completed_skills(
                kept_slice[min_idx:],
                children_tree,
                exclude_call_id=next_skill.opening_tool_call_id,
            )
            spliced_raw.extend(deepcopy(kept_slice))
            active_levels.append(
                _ActiveLevelSlice(
                    skill=skill_node,
                    orig_dict=skill_dict,
                    start_index=frame_start_index,
                    completed_children_execs=completed_execs,
                    completed_children_dicts=completed_dicts,
                    kept_slice=kept_slice,
                    restoration_slice=restoration_slice,
                )
            )
            current_tree = children_tree
        else:
            cut_idx = _find_steering_cut_index(
                scope_hist,
                min_idx=min_idx,
                earlier_in_scope=earlier_in_scope,
                original_guidance=original_guidance,
                target_insertion=target_insertion,
            )
            if cut_idx is None:
                return None
            kept_slice = deepcopy(scope_hist[:cut_idx])
            completed_execs, completed_dicts = _collect_completed_skills(
                kept_slice[min_idx:], children_tree
            )
            spliced_raw.extend(deepcopy(kept_slice))
            active_levels.append(
                _ActiveLevelSlice(
                    skill=skill_node,
                    orig_dict=skill_dict,
                    start_index=frame_start_index,
                    completed_children_execs=completed_execs,
                    completed_children_dicts=completed_dicts,
                    kept_slice=kept_slice,
                    restoration_slice=deepcopy(kept_slice),
                )
            )

    return (
        spliced_raw,
        completed_root_execs,
        completed_root_dicts,
        active_levels,
        restoration_root_slice,
    )


def _find_opening_index(
    scope_hist: Sequence[dict[str, Any]],
    call_id: str,
    skill_name: str,
    *,
    start: int = 0,
) -> int | None:
    for idx in range(start, len(scope_hist)):
        item = scope_hist[idx]
        if str(item.get("role", "")).lower() != "assistant":
            continue
        calls = parse_tool_calls(item.get("tool_calls"), generate_missing_ids=False)
        for call in calls or ():
            if call.get_id() == call_id and call.get_name() == skill_name:
                return idx
    return None


def _opening_batch_end(scope_hist: Sequence[dict[str, Any]], open_idx: int) -> int:
    idx = open_idx + 1
    while idx < len(scope_hist) and str(scope_hist[idx].get("role", "")).lower() in (
        "tool",
        "function",
    ):
        idx += 1
    return idx


def _find_skill_dict(
    tree_level: Sequence[dict[str, Any]],
    call_id: str,
    skill_name: str,
) -> dict[str, Any] | None:
    for entry in tree_level:
        if skill_opening_call_id(entry) == call_id:
            return entry
    for entry in tree_level:
        if not skill_opening_call_id(entry) and entry.get("skill") == skill_name:
            return entry
    return None


def _find_steering_cut_index(
    scope_hist: Sequence[dict[str, Any]],
    *,
    min_idx: int,
    earlier_in_scope: Sequence[QueuedMessage],
    original_guidance: QueuedMessage,
    target_insertion: SteeringInsertion,
) -> int | None:
    earlier_idx = 0
    for idx in range(min_idx, len(scope_hist)):
        item = scope_hist[idx]
        if str(item.get("role", "")).lower() != "user":
            continue
        if earlier_idx < len(earlier_in_scope):
            if _raw_user_matches_guidance(item, earlier_in_scope[earlier_idx]):
                earlier_idx += 1
            continue
        if _raw_user_matches_guidance(item, original_guidance):
            return idx

    if earlier_idx != len(earlier_in_scope):
        return None

    # Timing case: steering was confirmed right after a boundary before any
    # subsequent tool execution published an updated history snapshot.
    after_call_id = target_insertion.after_tool_call_id
    if after_call_id is not None:
        asst_idx = _find_call_assistant_index(scope_hist, after_call_id)
        if asst_idx is not None and _opening_batch_end(scope_hist, asst_idx) == len(
            scope_hist
        ):
            return len(scope_hist)
        return None

    if len(scope_hist) == min_idx:
        return len(scope_hist)
    last_role = str(scope_hist[-1].get("role", "")).lower()
    if last_role == "user":
        return len(scope_hist)
    if last_role == "assistant" and not parse_tool_calls(
        scope_hist[-1].get("tool_calls"), generate_missing_ids=False
    ):
        return len(scope_hist)
    return None


def _find_call_assistant_index(
    scope_hist: Sequence[dict[str, Any]], call_id: str
) -> int | None:
    for idx in range(len(scope_hist) - 1, -1, -1):
        item = scope_hist[idx]
        if str(item.get("role", "")).lower() != "assistant":
            continue
        calls = parse_tool_calls(item.get("tool_calls"), generate_missing_ids=False)
        if any(call.get_id() == call_id for call in calls or ()):
            return idx
    return None


def _raw_user_matches_guidance(item: dict[str, Any], guidance: QueuedMessage) -> bool:
    if str(item.get("role", "")).lower() != "user":
        return False
    raw_content = item.get("content")
    if isinstance(raw_content, str):
        if raw_content == guidance.text:
            return True
        if guidance.image_urls:
            try:
                expected = UserMessage(user_content(guidance.text, guidance.image_urls))
                return raw_content == expected.message_dump()["content"]
            except (OSError, TypeError, ValueError):
                return False
        return False
    if isinstance(raw_content, list):
        text_parts = [
            str(part.get("text", ""))
            for part in raw_content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        image_parts = [
            part
            for part in raw_content
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        return "\n".join(text_parts) == guidance.text and len(image_parts) == len(
            guidance.image_urls
        )
    return False


def _collect_completed_skills(
    scope_slice: Sequence[dict[str, Any]],
    tree_level: Sequence[dict[str, Any]],
    *,
    exclude_call_id: str | None = None,
) -> tuple[list[RestoredSkillExecution], list[dict[str, Any]]]:
    completed_execs: list[RestoredSkillExecution] = []
    completed_dicts: list[dict[str, Any]] = []
    remaining = list(tree_level)

    for item in scope_slice:
        if str(item.get("role", "")).lower() != "assistant":
            continue
        calls = parse_tool_calls(item.get("tool_calls"), generate_missing_ids=False)
        for call in calls or ():
            if exclude_call_id is not None and call.get_id() == exclude_call_id:
                continue
            matched = _pop_matching_skill(remaining, call)
            if matched is None or matched.get("output") is None:
                continue
            completed_dicts.append(deepcopy(matched))
            completed_execs.append(_to_restored_execution(matched))
    return completed_execs, completed_dicts


def _pop_matching_skill(
    remaining: list[dict[str, Any]], call: ToolCall
) -> dict[str, Any] | None:
    for idx, entry in enumerate(remaining):
        if skill_opening_call_id(entry) == call.get_id():
            return remaining.pop(idx)
    for idx, entry in enumerate(remaining):
        if not skill_opening_call_id(entry) and entry.get("skill") == call.get_name():
            return remaining.pop(idx)
    return None


def _to_restored_execution(entry: dict[str, Any]) -> RestoredSkillExecution:
    pending_calls: list[ToolCall] = []
    history_messages = tuple(
        raw_dict_to_exmekh_message(item, pending_tool_calls=pending_calls)
        for item in (entry.get("history") or ())
    )
    children = tuple(
        _to_restored_execution(child)
        for child in (entry.get("children") or ())
        if child.get("output") is not None
    )
    start_index = entry.get("start_index")
    end_index = entry.get("end_index")
    valid_bounds = (
        type(start_index) is int
        and type(end_index) is int
        and 0 <= start_index <= end_index
    )
    return RestoredSkillExecution(
        name=str(entry.get("skill") or ""),
        opening_tool_call_id=skill_opening_call_id(entry) or "",
        output=str(entry.get("output") or ""),
        start_index=start_index if valid_bounds else 0,
        end_index=end_index if valid_bounds else 0,
        history=history_messages,
        children=children,
    )


def _build_active_frames(
    active_levels: Sequence[_ActiveLevelSlice],
) -> tuple[list[RestoredSkillFrame], dict[str, tuple[str, ...]]]:
    if not active_levels:
        return [], {}

    level_used_tools: list[list[ToolOutputReference]] = [
        [] for _ in range(len(active_levels))
    ]
    open_skill_steering_ids: dict[str, tuple[str, ...]] = {}

    for level in range(len(active_levels) - 1, -1, -1):
        info = active_levels[level]
        call_id = info.skill.opening_tool_call_id or ""
        min_idx = _opening_batch_end(info.kept_slice, 0)
        inner = info.kept_slice[min_idx:]
        completed_by_call = {
            cid: entry
            for entry in info.completed_children_dicts
            if (cid := skill_opening_call_id(entry)) is not None
        }
        orig_output = RecordedToolOutput.parse(info.orig_dict.get("output"))
        child_outputs = [
            RecordedToolOutput.parse(child.get("output"))
            for child in (info.orig_dict.get("children") or ())
        ]
        orig_steering_ids = iter(direct_steering_output_ids(orig_output, child_outputs))

        refs: list[ToolOutputReference] = []
        steering_ids: list[str] = []
        pending_calls: list[ToolCall] = []

        for item in inner:
            role = str(item.get("role", "")).lower()
            if role == "assistant":
                pending_calls = (
                    parse_tool_calls(item.get("tool_calls"), generate_missing_ids=False)
                    or []
                )
            elif role in ("tool", "function"):
                matched_call = _consume_tool_call(pending_calls, item)
                tc_id = str(item.get("tool_call_id") or "") or (
                    matched_call.get_id() if matched_call else ""
                )
                if tc_id and tc_id in completed_by_call:
                    child_out = RecordedToolOutput.parse(
                        completed_by_call[tc_id].get("output")
                    )
                    if child_out and child_out.used_tools:
                        refs.extend(child_out.used_tools)
                    continue
                output = RecordedToolOutput.parse(item.get("content"))
                if output is not None:
                    name = (
                        output.name
                        or str(item.get("name") or "")
                        or (matched_call.get_name() if matched_call else "")
                    )
                    if name:
                        refs.append(ToolOutputReference(name, output.id))
            elif role == "user":
                steer_id = next(orig_steering_ids, None)
                if steer_id is None:
                    steer_id = f"restored-steering-{uuid.uuid4().hex[:12]}"
                steering_ids.append(steer_id)
                refs.append(ToolOutputReference(RUNTIME.steering_output_name, steer_id))

        if steering_ids and call_id:
            open_skill_steering_ids[call_id] = tuple(steering_ids)

        if level < len(active_levels) - 1:
            refs.extend(level_used_tools[level + 1])

        deduped: list[ToolOutputReference] = []
        seen: set[tuple[str, str]] = set()
        for ref in refs:
            key = (ref.name, ref.id)
            if key not in seen:
                seen.add(key)
                deduped.append(ref)
        level_used_tools[level] = deduped

    frames = [
        RestoredSkillFrame(
            name=info.skill.name,
            opening_tool_call_id=info.skill.opening_tool_call_id or "",
            start_index=info.start_index,
            used_tools=tuple(level_used_tools[level]),
            children=tuple(info.completed_children_execs),
        )
        for level, info in enumerate(active_levels)
    ]
    return frames, open_skill_steering_ids


def _consume_tool_call(
    pending_calls: list[ToolCall], item: dict[str, Any]
) -> ToolCall | None:
    call_id = str(item.get("tool_call_id") or "")
    for idx, call in enumerate(pending_calls):
        if call.get_id() == call_id:
            return pending_calls.pop(idx)
    if not call_id and pending_calls:
        return pending_calls.pop(0)
    return None


def _collect_kept_call_ids(
    spliced_raw: Sequence[dict[str, Any]],
    completed_root_dicts: Sequence[dict[str, Any]],
    active_levels: Sequence[_ActiveLevelSlice],
) -> set[str]:
    call_ids: set[str] = set()

    def scan_history(messages: Sequence[dict[str, Any]]) -> None:
        for item in messages:
            if str(item.get("role", "")).lower() != "assistant":
                continue
            calls = parse_tool_calls(item.get("tool_calls"), generate_missing_ids=False)
            for call in calls or ():
                call_ids.add(call.get_id())

    def scan_tree(entries: Sequence[dict[str, Any]]) -> None:
        for entry in entries:
            if (cid := skill_opening_call_id(entry)) is not None:
                call_ids.add(cid)
            scan_history(entry.get("history") or ())
            scan_tree(entry.get("children") or ())

    scan_history(spliced_raw)
    scan_tree(completed_root_dicts)
    for level in active_levels:
        scan_tree(level.completed_children_dicts)
    return call_ids


def _resolve_cutoff_timestamp(
    owning_msg: ChatMessage,
    target_insertion: SteeringInsertion,
    original_guidance: QueuedMessage,
    kept_call_ids: set[str],
) -> float:
    if target_insertion.timestamp is not None:
        return target_insertion.timestamp
    kept_times = [
        event.end_time if event.end_time is not None else event.timestamp
        for event in owning_msg.iter_tool_events()
        if event.tool_call_id in kept_call_ids
    ]
    return max(kept_times) if kept_times else original_guidance.created_at


def _build_preserved_skill_tree(
    completed_root_dicts: Sequence[dict[str, Any]],
    active_levels: Sequence[_ActiveLevelSlice],
    edited_raw_user: dict[str, Any],
) -> list[dict[str, Any]]:
    tree = [deepcopy(entry) for entry in completed_root_dicts]
    if not active_levels:
        return tree

    child_entry: dict[str, Any] | None = None
    child_tail: list[dict[str, Any]] = [deepcopy(edited_raw_user)]
    for level in range(len(active_levels) - 1, -1, -1):
        info = active_levels[level]
        level_history = [*deepcopy(info.kept_slice), *deepcopy(child_tail)]
        children = [deepcopy(c) for c in info.completed_children_dicts]
        if child_entry is not None:
            children.append(child_entry)
        child_entry = {
            "skill": info.skill.name,
            "opening_tool_call_id": info.skill.opening_tool_call_id,
            "output": None,
            "history": level_history,
            "children": children,
        }
        child_tail = level_history
    assert child_entry is not None
    tree.append(child_entry)
    return tree


def _build_restoration_skill_tree(
    completed_root_dicts: Sequence[dict[str, Any]],
    active_levels: Sequence[_ActiveLevelSlice],
) -> list[dict[str, Any]]:
    tree = [deepcopy(entry) for entry in completed_root_dicts]
    if not active_levels:
        return tree

    child_entry: dict[str, Any] | None = None
    for level in range(len(active_levels) - 1, -1, -1):
        info = active_levels[level]
        children = [deepcopy(c) for c in info.completed_children_dicts]
        if child_entry is not None:
            children.append(child_entry)
        child_entry = {
            "skill": info.skill.name,
            "opening_tool_call_id": info.skill.opening_tool_call_id,
            "output": None,
            "history": deepcopy(info.restoration_slice),
            "children": children,
        }
    assert child_entry is not None
    tree.append(child_entry)
    return tree


def _trim_skills(
    skills: Sequence[SkillNode],
    *,
    skill_chain: Sequence[SkillNode],
    kept_call_ids: set[str],
    completed_call_ids: set[str],
    cutoff_time: float,
) -> tuple[list[SkillNode], list[SkillNode]]:
    active_ids = {skill.id for skill in skill_chain}
    reopened_by_id: dict[str, SkillNode] = {}

    def trim_node(node: SkillNode) -> SkillNode | None:
        if node.id in active_ids:
            reopened = node.model_copy(deep=True)
            reopened.status = "active"
            reopened.end_time = None
            reopened.duration_seconds = None
            reopened.is_collapsed = False
            reopened.tokens_before_close = None
            reopened.tokens_after_close = None
            reopened.tokens_pending = False
            reopened.tool_events = _trim_tool_events(
                reopened.tool_events,
                kept_call_ids=kept_call_ids,
                cutoff_time=cutoff_time,
            )
            reopened.reasoning_blocks = [
                block
                for block in reopened.reasoning_blocks
                if block.timestamp < cutoff_time
            ]
            for block in reopened.reasoning_blocks:
                block.finalize_timing(
                    now=min(block.end_time or cutoff_time, cutoff_time)
                )
            trimmed_children: list[SkillNode] = []
            for child in reopened.sub_skills:
                kept_child = trim_node(child)
                if kept_child is not None:
                    trimmed_children.append(kept_child)
            reopened.sub_skills = trimmed_children
            reopened_by_id[node.id] = reopened
            return reopened

        if (
            node.opening_tool_call_id is not None
            and node.opening_tool_call_id in kept_call_ids
            and (
                node.status != "active"
                or node.opening_tool_call_id in completed_call_ids
            )
        ):
            kept = node.model_copy(deep=True)
            kept.finalize_timing(
                "completed", now=min(kept.end_time or cutoff_time, cutoff_time)
            )
            return kept
        return None

    preserved: list[SkillNode] = []
    for root in skills:
        kept_root = trim_node(root)
        if kept_root is not None:
            preserved.append(kept_root)

    reopened_chain = [
        reopened_by_id[skill.id] for skill in skill_chain if skill.id in reopened_by_id
    ]
    return preserved, reopened_chain


def _trim_tool_events(
    events: Sequence[ToolEvent],
    *,
    kept_call_ids: set[str],
    cutoff_time: float,
) -> list[ToolEvent]:
    kept: list[ToolEvent] = []
    for event in events:
        keep = (
            event.tool_call_id in kept_call_ids
            if event.tool_call_id is not None
            else event.timestamp < cutoff_time
        )
        if not keep:
            continue
        copied = event.model_copy(deep=True)
        if copied.is_running:
            copied.finalize_timing(
                "completed", now=min(copied.end_time or cutoff_time, cutoff_time)
            )
        kept.append(copied)
    return kept


def _collect_steering_image_content(
    messages: Sequence[QueuedMessage],
) -> dict[str, list[dict[str, Any]]]:
    image_content: dict[str, list[dict[str, Any]]] = {}
    for item in messages:
        if not item.image_urls:
            continue
        try:
            msg = UserMessage(user_content(item.text, item.image_urls))
        except (OSError, TypeError, ValueError):
            continue
        if not isinstance(msg.get_message(), str):
            serialized = serialize_user_content(msg)
            if isinstance(serialized, list):
                image_content[msg.message_dump()["content"]] = serialized
    return image_content
