from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Sequence
from hashlib import sha256
from typing import Any

from exmekh_lib.config.model_text import MODEL_TEXT
from exmekh_lib.core.agents.deep_skill.execution import DeepSkillExecution
from exmekh_lib.core.agents.node import (
    Node,
    RestoredSkillExecution,
    RestoredSkillFrame,
)
from exmekh_lib.core.cache.node_cache import NodeCache
from exmekh_lib.core.cache.user_message_codec import serialize_user_message
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.external_tool_output import ExternalToolOutput
from exmekh_lib.core.models.system_message import SystemMessage
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.models.user_message import UserMessage
from exmekh_lib.core.tool_calls.execution_history import ExecutionHistory
from exmekh_lib.interfaces.message import Message
from PIL import Image

from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.exmekh_bridge.agents.execution_restore import ExecutionHistoryRestorer
from exmekh_agent.exmekh_bridge.history.compaction import replay_model_context
from exmekh_agent.exmekh_bridge.history.image_input import (
    deserialize_tool_attachments,
    deserialize_user_content,
    serialize_user_content,
    tool_attachment_image_urls,
    user_content,
)
from exmekh_agent.exmekh_bridge.history.recorded_output import RecordedToolOutput
from exmekh_agent.exmekh_bridge.history.tool_calls import parse_tool_calls
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    QueuedMessage,
    SkillNode,
    ToolEvent,
)
from exmekh_agent.exmekh_bridge.resources import load_prompt

logger = logging.getLogger(__name__)
AGENT_METADATA_KEYS = (
    "_fe_chat_message_snapshot",
    "_fe_session_metadata",
    "_fe_steering_message",
)


def serialize_skill_execution(execution: DeepSkillExecution) -> dict[str, Any]:
    """Keep the call metadata needed to restore saved skill outputs."""
    tree = execution.history_tree()
    tree["opening_tool_call_id"] = execution.opening_tool_call_id
    tree["start_index"] = execution.start_index
    tree["end_index"] = execution.end_index
    tree["history"] = [
        exmekh_message_to_raw_dict(message) for message in execution.history
    ]
    tree["children"] = [
        serialize_skill_execution(child) for child in execution.children
    ]
    return tree


def _history_role(item: Any) -> str | None:
    if isinstance(item, Message):
        return item.get_role_name()
    if isinstance(item, ChatMessage):
        return item.role
    if isinstance(item, dict):
        return str(item.get("role", "")).lower()
    return None


def convert_to_exmekh_messages(
    history: Any | None,
    current_user_prompt: str = "",
) -> list[Message[Any]]:
    """Converts a sequence of ChatMessage objects or dicts into exmekh_lib Message instances.

    Filters out initial system messages (managed by Client) and any trailing user message
    matching current_user_prompt to prevent duplication, while preserving all tool calls,
    nested skills, and sub-agent interactions.
    """
    if not history:
        return []

    exmekh_messages: list[Message[Any]] = []
    items = list(history)

    if items:
        last = items[-1]
        last_role = _history_role(last)
        if isinstance(last, Message):
            last_content = last.get_message()
        elif isinstance(last, ChatMessage):
            last_content = last.content
        elif isinstance(last, dict):
            last_content = last.get("content")
        else:
            last_content = None
        if (
            last_role == "user"
            and current_user_prompt
            and last_content == current_user_prompt
        ):
            items = items[:-1]

    pending_tool_calls: list[ToolCall] = []

    # UI transcripts retain originals; resume from the latest working-context
    # checkpoint, then append only inputs recorded after that checkpoint.
    resumed = replay_model_context(items)
    if resumed is not None:
        _restore_legacy_image_occurrences(items, resumed)
        items = resumed

    for item in items:
        role = _history_role(item)
        if pending_tool_calls and role in ("user", "assistant"):
            close_pending_tool_calls(exmekh_messages, pending_tool_calls)
            if role == "user":
                exmekh_messages.append(
                    AssistantMessage(
                        content=app_text("execution.history.execution_interrupted")
                    )
                )
        if isinstance(item, Message):
            if item.get_role_name() != "system":
                exmekh_messages.append(item)
            continue

        if isinstance(item, ChatMessage):
            if item.role == "system":
                continue
            exmekh_messages.extend(chat_message_to_exmekh_messages(item))
        elif isinstance(item, dict):
            role = str(item.get("role", "")).lower()
            if role == "system":
                continue
            exmekh_messages.append(
                raw_dict_to_exmekh_message(item, pending_tool_calls=pending_tool_calls)
            )

    if pending_tool_calls:
        close_pending_tool_calls(exmekh_messages, pending_tool_calls)
        exmekh_messages.append(
            AssistantMessage(
                content=app_text("execution.history.execution_interrupted")
            )
        )

    return exmekh_messages


def _legacy_image_signature(message: UserMessage) -> str:
    return "\n".join(
        part
        if isinstance(part, str)
        else MODEL_TEXT.image_hash.format(hash=sha256(part.tobytes()).hexdigest())
        for part in message.iter_content_parts()
        if isinstance(part, (str, Image.Image))
    )


def _restore_legacy_image_occurrences(original: list[Any], replay: list[Any]) -> None:
    """Recover old image collisions when every saved user occurrence aligns."""
    checkpoint_index = next(
        (
            index
            for index in range(len(original) - 1, -1, -1)
            if getattr(original[index], "model_context", None) is not None
        ),
        None,
    )
    if checkpoint_index is None:
        return
    checkpoint = original[checkpoint_index].model_context
    if checkpoint.format_version >= 2:
        return
    turns = original[: checkpoint_index + 1]
    if not all(isinstance(turn, ChatMessage) for turn in turns):
        return

    inputs = []
    for turn in turns:
        if turn.role == "user":
            inputs.append((turn.content, turn.image_urls))
        if turn.role == "assistant":
            steering = {message.id: message for message in turn.steering_messages or ()}
            for insertion in turn.steering_insertions or ():
                guidance = steering.get(insertion.message_id)
                if guidance is not None:
                    inputs.append((guidance.text, guidance.image_urls))
    if not any(urls for _, urls in inputs):
        return
    slots = [
        item
        for item in replay[: len(checkpoint.history)]
        if isinstance(item, dict) and item.get("role") == "user"
    ]
    if len(slots) != len(inputs):
        return

    repaired = []
    try:
        for slot, (text, urls) in zip(slots, inputs, strict=True):
            current = UserMessage(deserialize_user_content(slot.get("content")))
            source = UserMessage(user_content(text, urls))
            if _legacy_image_signature(current) != _legacy_image_signature(source):
                return
            if urls:
                repaired.append((slot, serialize_user_content(source)))
    except (KeyError, OSError, TypeError, ValueError):
        return  # Keep the original checkpoint readable when an attachment is unavailable.
    for slot, content in repaired:
        slot["content"] = content


def raw_dict_to_exmekh_message(
    data: dict[str, Any],
    pending_tool_calls: list[ToolCall] | None = None,
) -> Message[Any]:
    """Converts a raw dictionary (from raw_history or dump_history) to a exmekh_lib Message instance."""
    role = str(data.get("role", "user")).lower()
    content = data.get("content")
    exmekh_msg: Message[Any]

    if role == "system":
        exmekh_msg = SystemMessage(content=str(content or ""))

    elif role == "user":
        exmekh_msg = UserMessage(content=deserialize_user_content(content))

    elif role == "assistant":
        tool_calls = parse_tool_calls(data.get("tool_calls"))
        if tool_calls and pending_tool_calls is not None:
            pending_tool_calls.extend(tool_calls)
        content_str = str(content) if content is not None else None
        exmekh_msg = AssistantMessage(content=content_str, tool_calls=tool_calls)

    elif role in ("tool", "function"):
        tool_call_id = str(data.get("tool_call_id") or "")
        name = str(data.get("name") or "")

        if pending_tool_calls:
            matching_index = next(
                (
                    index
                    for index, call in enumerate(pending_tool_calls)
                    if call.get_id() == tool_call_id
                ),
                None,
            )
            if matching_index is None and not tool_call_id:
                matching_index = 0
            if matching_index is not None:
                matched_call = pending_tool_calls.pop(matching_index)
                tool_call_id = tool_call_id or matched_call.get_id()
                name = name or matched_call.get_name()

        if not tool_call_id:
            tool_call_id = "call_default"
        if not name:
            name = "tool_default"

        exmekh_msg = ToolMessage(
            content=str(content or ""),
            tool_call_id=tool_call_id,
            name=name,
            attachments=deserialize_tool_attachments(data.get("attachments")),
        )

    else:
        exmekh_msg = UserMessage(content=deserialize_user_content(content))

    for key in AGENT_METADATA_KEYS:
        if key in data:
            exmekh_msg.set_metadata(key, data[key])

    return exmekh_msg


def exmekh_message_to_raw_dict(
    msg: Message[Any], include_snapshots: bool = False
) -> dict[str, Any]:
    """Converts a exmekh_lib Message instance to a clean, standardized raw history dict."""
    role = msg.get_role_name()

    if isinstance(msg, SystemMessage):
        res: dict[str, Any] = {
            "role": "system",
            "content": str(msg.get_message() or ""),
        }

    elif isinstance(msg, UserMessage):
        res = {"role": "user", "content": serialize_user_content(msg)}

    elif isinstance(msg, AssistantMessage):
        tool_calls = msg.get_tool_calls()
        tc_data = None
        if tool_calls:
            tc_data = [
                {
                    "id": tc.get_id(),
                    "type": "function",
                    "function": {
                        "name": tc.get_name(),
                        "arguments": tc.get_arguments(),
                    },
                }
                for tc in tool_calls
            ]
        res = {"role": "assistant", "content": msg.get_message()}
        if tc_data is not None:
            res["tool_calls"] = tc_data

    elif isinstance(msg, ToolMessage):
        res = {
            "role": "tool",
            "name": msg.get_name(),
            "tool_call_id": msg.get_tool_call_id(),
            "content": str(msg.get_message() or ""),
        }
        if (attachments := msg.get_attachments()) is not None:
            res["attachments"] = serialize_user_message(attachments)

    else:
        res = {"role": role, "content": str(msg.get_message() or "")}

    if include_snapshots:
        metadata = msg.get_metadata()
        res.update(
            {key: metadata[key] for key in AGENT_METADATA_KEYS if key in metadata}
        )

    return res


def _serialize_skill_node_to_tool_call(
    skill: SkillNode, index: int
) -> tuple[ToolCall, ToolMessage]:
    """Serializes a SkillNode (and its recursive sub_skills and tool_events) into a ToolCall and ToolMessage pair."""
    call_id = f"call_skill_{skill.name}_{index}"
    args = {
        "path": skill.path,
        "depth": skill.depth,
        "status": skill.status,
        "skill_node": skill.model_dump(),
    }
    tc = ToolCall(id=call_id, function=FunctionCall(name=skill.name, arguments=args))
    tm = ToolMessage(
        content=f'<DeepSkill name="{skill.name}" path="{skill.path}" depth="{skill.depth}" status="{skill.status}">{app_text("execution.context_usage.completed_skill_name", skill_name=skill.name)}</DeepSkill>',
        tool_call_id=call_id,
        name=skill.name,
    )
    return tc, tm


def close_pending_tool_calls(
    messages: list[Message[Any]], pending_tool_calls: list[ToolCall]
) -> None:
    """Repair an interrupted tool batch before the next conversation message."""
    for tool_call in pending_tool_calls:
        messages.append(
            ToolMessage(
                content=app_text("execution.history.execution_interrupted"),
                tool_call_id=tool_call.get_id(),
                name=tool_call.get_name(),
            )
        )
    pending_tool_calls.clear()


def chat_message_to_exmekh_messages(msg: ChatMessage) -> list[Message[Any]]:
    """Converts a ChatMessage into a sequence of exmekh_lib Message objects.

    Guarantees valid MessageHistory role transitions:
    - user ChatMessage -> [UserMessage]
    - system ChatMessage -> [SystemMessage]
    - assistant ChatMessage -> [AssistantMessage(tool_calls), ToolMessage, ..., AssistantMessage(final)]
    """
    if msg.role == "user":
        um = UserMessage(content=user_content(msg.content, msg.image_urls))
        um.set_metadata("_fe_chat_message_snapshot", msg.model_dump())
        return [um]

    if msg.role == "system":
        sm = SystemMessage(content=msg.content)
        sm.set_metadata("_fe_chat_message_snapshot", msg.model_dump())
        return [sm]

    exmekh_list: list[Message[Any]] = []

    if msg.raw_history:
        raw_slice = msg.turn_raw_history()
        pending_tool_calls: list[ToolCall] = []
        for item in raw_slice:
            exmekh_msg = raw_dict_to_exmekh_message(
                item, pending_tool_calls=pending_tool_calls
            )
            if isinstance(exmekh_msg, UserMessage):
                exmekh_msg.set_metadata("_fe_steering_message", True)
            # Ensure a ToolMessage is never the first message of an assistant turn without a preceding AssistantMessage
            if isinstance(exmekh_msg, ToolMessage) and not exmekh_list:
                synth_tc = ToolCall(
                    id=exmekh_msg.get_tool_call_id(),
                    function=FunctionCall(name=exmekh_msg.get_name(), arguments={}),
                )
                exmekh_list.append(
                    AssistantMessage(content=None, tool_calls=[synth_tc])
                )
            exmekh_list.append(exmekh_msg)

        close_pending_tool_calls(exmekh_list, pending_tool_calls)

    if not exmekh_list:
        if msg.skills:
            tool_calls: list[ToolCall] = []
            tool_msgs: list[ToolMessage] = []
            for idx, sk in enumerate(msg.skills):
                tc, tm = _serialize_skill_node_to_tool_call(sk, idx + 1)
                tool_calls.append(tc)
                tool_msgs.append(tm)
            exmekh_list.append(AssistantMessage(content=None, tool_calls=tool_calls))
            exmekh_list.extend(tool_msgs)

        if msg.tool_events:
            tool_calls = []
            tool_msgs = []
            for idx, ev in enumerate(msg.tool_events):
                cid = ev.tool_call_id or f"call_tool_{ev.tool_name}_{idx + 1}"
                tc = ToolCall(
                    id=cid,
                    function=FunctionCall(
                        name=ev.tool_name,
                        arguments=ev.arguments
                        or {
                            "depth": ev.depth,
                            "skill_path": ev.skill_path,
                            "event_type": ev.event_type,
                        },
                    ),
                )
                tm = ToolMessage(
                    content=f'<Tool name="{ev.tool_name}" depth="{ev.depth}" path="{ev.skill_path}">{app_text("execution.history.tool_output", tool_name=ev.tool_name)}</Tool>',
                    tool_call_id=cid,
                    name=ev.tool_name,
                )
                tool_calls.append(tc)
                tool_msgs.append(tm)
            exmekh_list.append(AssistantMessage(content=None, tool_calls=tool_calls))
            exmekh_list.extend(tool_msgs)

        exmekh_list.append(AssistantMessage(content=msg.content))

    # Ensure the sequence ends with an AssistantMessage so transition to next UserMessage is valid
    if not isinstance(exmekh_list[-1], AssistantMessage):
        exmekh_list.append(AssistantMessage(content=msg.content or "[Interrupted]"))

    # Attach lossless snapshot to the final AssistantMessage of the turn
    exmekh_list[-1].set_metadata("_fe_chat_message_snapshot", msg.model_dump())
    return exmekh_list


def _is_skill_output(content: object, name: str) -> bool:
    output = RecordedToolOutput.parse(content)
    if output is not None:
        return output.source == "DeepSkill" and output.name == name
    # Older frontend exports used a named XML envelope for these calls.
    return isinstance(content, str) and bool(
        re.match(rf'<(?:DeepSkill|SubAgent) name="{re.escape(name)}"(?:\s|>)', content)
    )


def exmekh_messages_to_chat_messages(
    exmekh_messages: Sequence[Message[Any]],
) -> list[ChatMessage]:
    """Converts a sequence of exmekh_lib Message objects back into structured ChatMessage instances."""
    chat_messages: list[ChatMessage] = []
    current_assistant_exmekh: list[Message[Any]] = []

    def flush_assistant() -> None:
        nonlocal current_assistant_exmekh
        if not current_assistant_exmekh:
            return

        last_msg = current_assistant_exmekh[-1]
        snapshot = last_msg.get_metadata().get("_fe_chat_message_snapshot", None)
        if isinstance(snapshot, dict):
            chat_messages.append(ChatMessage.model_validate(snapshot))
            current_assistant_exmekh = []
            return

        raw_hist = [exmekh_message_to_raw_dict(m) for m in current_assistant_exmekh]
        tool_events: list[ToolEvent] = []
        skills: list[SkillNode] = []
        skill_calls: set[str] = set()
        results = {
            message.get_tool_call_id(): message.get_message()
            for message in current_assistant_exmekh
            if isinstance(message, ToolMessage)
        }
        final_content = ""

        for m in current_assistant_exmekh:
            if isinstance(m, AssistantMessage):
                if m.get_message() is not None:
                    final_content = str(m.get_message() or "")
                tcs = m.get_tool_calls()
                if tcs:
                    for tc in tcs:
                        fn_name = tc.get_name()
                        fn_args = tc.get_arguments() or {}
                        call_id = tc.get_id()
                        if isinstance(fn_args.get("skill_node"), dict):
                            skills.append(
                                SkillNode.model_validate(fn_args["skill_node"])
                            )
                            skill_calls.add(call_id)
                        elif _is_skill_output(results.get(call_id), fn_name):
                            skills.append(
                                SkillNode(
                                    name=fn_name,
                                    path=str(fn_args.get("path") or f"/{fn_name}"),
                                    depth=fn_args.get("depth", 1),
                                    status="completed",
                                    opening_tool_call_id=call_id,
                                )
                            )
                            skill_calls.add(call_id)
                        else:
                            depth = (
                                int(fn_args.get("depth", 0))
                                if isinstance(fn_args, dict)
                                else 0
                            )
                            skill_path = (
                                str(fn_args.get("skill_path", "/"))
                                if isinstance(fn_args, dict)
                                else "/"
                            )
                            ev_type = (
                                str(fn_args.get("event_type", "execution"))
                                if isinstance(fn_args, dict)
                                else "execution"
                            )
                            tool_events.append(
                                ToolEvent(
                                    event_type=ev_type,
                                    tool_name=fn_name,
                                    tool_call_id=tc.get_id(),
                                    arguments=fn_args
                                    if isinstance(fn_args, dict)
                                    else {},
                                    depth=depth,
                                    skill_path=skill_path,
                                )
                            )
            # Embedded steering stays in the turn until its final snapshot arrives.
            elif isinstance(m, ToolMessage):  # pragma: no branch
                tname = m.get_name()
                call_id = m.get_tool_call_id()
                if call_id not in skill_calls and not any(
                    event.tool_call_id == call_id for event in tool_events
                ):
                    tool_events.append(
                        ToolEvent(
                            tool_name=tname,
                            tool_call_id=call_id,
                            depth=0,
                            skill_path="/",
                        )
                    )

        chat_messages.append(
            ChatMessage(
                role="assistant",
                content=final_content,
                tool_events=tool_events,
                skills=skills,
                raw_history=raw_hist,
                image_urls=[
                    url
                    for message in current_assistant_exmekh
                    if isinstance(message, ToolMessage)
                    and (attachments := message.get_attachments()) is not None
                    for url in tool_attachment_image_urls(
                        serialize_user_message(attachments)
                    )
                ],
            )
        )
        current_assistant_exmekh = []

    for msg in exmekh_messages:
        if msg.get_metadata().get("_fe_steering_message", False):
            current_assistant_exmekh.append(msg)
        elif isinstance(msg, SystemMessage):
            flush_assistant()
            snap = msg.get_metadata().get("_fe_chat_message_snapshot", None)
            if isinstance(snap, dict):
                chat_messages.append(ChatMessage.model_validate(snap))
            else:
                chat_messages.append(
                    ChatMessage(role="system", content=str(msg.get_message() or ""))
                )
        elif isinstance(msg, UserMessage):
            flush_assistant()
            snap = msg.get_metadata().get("_fe_chat_message_snapshot", None)
            if isinstance(snap, dict):
                chat_messages.append(ChatMessage.model_validate(snap))
            else:
                chat_messages.append(
                    ChatMessage(
                        role="user",
                        content="\n".join(
                            part
                            for part in msg.iter_content_parts()
                            if isinstance(part, str)
                        ),
                        image_urls=[
                            part["image_url"]["url"]
                            for part in serialize_user_content(msg)
                            if isinstance(part, dict) and part["type"] == "image_url"
                        ]
                        if not isinstance(msg.get_message(), str)
                        else [],
                    )
                )
        elif isinstance(msg, (AssistantMessage, ToolMessage)):
            current_assistant_exmekh.append(msg)
        else:
            flush_assistant()
            role = msg.get_role_name()
            chat_messages.append(
                ChatMessage(role=role, content=str(msg.get_message() or ""))
            )

    flush_assistant()
    return chat_messages


def session_to_exmekh_messages(session: ChatSession) -> list[Message[Any]]:
    """Bidirectional conversion: ChatSession -> list[exmekh_lib.interfaces.message.Message]."""
    exmekh_messages: list[Message[Any]] = []
    sys_prompt = session.system_prompt or load_prompt("quick_chat")
    sys_msg = SystemMessage(content=sys_prompt)
    sys_msg.set_metadata(
        "_fe_session_metadata",
        {
            "id": session.id,
            "title": session.title,
            "project_id": session.project_id,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "model": session.model,
            "agent_mode": session.agent_mode,
            "system_prompt": session.system_prompt,
            "settings": session.settings.model_dump(),
            "queued_messages": [m.model_dump() for m in session.queued_messages],
            "sub_agent_conversations": [
                child.model_dump() for child in session.sub_agent_conversations
            ],
            "split_origin_id": session.split_origin_id,
            "split_base_title": session.split_base_title,
            "split_number": session.split_number,
        },
    )
    exmekh_messages.append(sys_msg)

    for msg in session.messages:
        exmekh_messages.extend(chat_message_to_exmekh_messages(msg))

    return exmekh_messages


def exmekh_messages_to_session(
    exmekh_messages: Sequence[Message[Any]],
    session_id: str | None = None,
    title: str = app_text("execution.agent_runner.new_conversation"),
    model: str = "Qwen3.8-27B-UD-Q4_K_S",
    agent_mode: str = "deep_agent",
) -> ChatSession:
    """Bidirectional conversion: list[exmekh_lib.interfaces.message.Message] -> ChatSession."""
    sys_prompt = ""
    session_meta: dict[str, Any] | None = None
    filtered_exmekh: list[Message[Any]] = []

    for i, m in enumerate(exmekh_messages):
        if i == 0 and isinstance(m, SystemMessage):
            sys_prompt = str(m.get_message() or "")
            session_meta = m.get_metadata().get("_fe_session_metadata", None)
        else:
            filtered_exmekh.append(m)

    messages = exmekh_messages_to_chat_messages(filtered_exmekh)

    if isinstance(session_meta, dict):
        raw_queued = session_meta.get("queued_messages", [])
        queued_messages = [
            QueuedMessage.model_validate(q) if isinstance(q, dict) else q
            for q in raw_queued
        ]
        return ChatSession(
            id=session_id or session_meta.get("id"),
            title=session_meta.get("title", title),
            project_id=session_meta.get("project_id"),
            created_at=session_meta.get("created_at") or time.time(),
            updated_at=session_meta.get("updated_at") or time.time(),
            model=session_meta.get("model", model),
            agent_mode=session_meta.get("agent_mode", agent_mode),
            system_prompt=session_meta.get("system_prompt", sys_prompt),
            settings=session_meta.get("settings", {}),
            messages=messages,
            queued_messages=queued_messages,
            sub_agent_conversations=session_meta.get("sub_agent_conversations", []),
            split_origin_id=session_meta.get("split_origin_id"),
            split_base_title=session_meta.get("split_base_title"),
            split_number=session_meta.get("split_number", 0),
        )

    session = ChatSession(
        title=title,
        model=model,
        agent_mode=agent_mode
        if agent_mode in ("deep_agent", "quick_chat")
        else "deep_agent",
        system_prompt=sys_prompt,
        messages=messages,
    )
    if session_id:
        session.id = session_id
    return session


def reconstruct_execution_history_and_cache(
    messages: Sequence[ChatMessage],
    execution_history: ExecutionHistory,
    node_cache: NodeCache | None = None,
    *,
    restore_files: Callable[[ExternalToolOutput], ExternalToolOutput] | None = None,
) -> None:
    """Restore tool, skill and steering state from persisted frontend turns."""
    ExecutionHistoryRestorer(execution_history, node_cache, restore_files).restore(
        messages
    )


def restore_node_history(
    node: Node,
    history: Sequence[ChatMessage] | None,
    prior_exmekh: list[Message[Any]],
    *,
    active_skills: Sequence[RestoredSkillFrame] = (),
    completed_skills: Sequence[RestoredSkillExecution] = (),
    restore_extra_execution: Callable[[ExecutionHistory, NodeCache], None]
    | None = None,
) -> None:
    """Convert saved ExMekh Agent state into the public ExMekh-Lib node restoration API."""
    if not history and not prior_exmekh:
        return

    def restore_execution_state(
        execution_history: ExecutionHistory, node_cache: NodeCache
    ) -> None:
        try:
            if history:
                reconstruct_execution_history_and_cache(
                    history,
                    execution_history,
                    node_cache,
                    restore_files=node.restore_output_files,
                )
            if restore_extra_execution is not None:
                restore_extra_execution(execution_history, node_cache)
        except Exception as error:  # noqa: BLE001 - legacy history is best-effort
            logger.warning(
                app_text(
                    "errors_history.converter.failed_to_restore_node_execution_history_s"
                ),
                error,
            )

    try:
        node.restore_history(
            prior_exmekh,
            restore_execution_state,
            active_skills=active_skills,
            completed_skills=completed_skills,
        )
    except Exception as error:  # noqa: BLE001 - legacy history is best-effort
        if active_skills:
            raise
        logger.warning(
            app_text(
                "errors_history.converter.failed_to_restore_node_message_history_s"
            ),
            error,
        )
