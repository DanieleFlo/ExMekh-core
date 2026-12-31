"""Recall visible turns through the node's existing history tool."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from typing import Any
from xml.etree import ElementTree as ET

from exmekh_lib.config.history_compaction import HISTORY_COMPACTION
from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.core.models.assistant_message import AssistantMessage
from exmekh_lib.core.models.tool import PreformattedToolResult
from exmekh_lib.core.models.user_message import UserMessage
from exmekh_lib.interfaces.message import Message
from exmekh_lib.utils.xml import append_text_element, render_xml

from exmekh_agent.exmekh_bridge.history.compaction import HistoryArchive
from exmekh_agent.exmekh_bridge.history.image_input import content_text
from exmekh_agent.exmekh_bridge.history.tool_calls import parse_tool_calls

_EXCERPT_LENGTH = 240
_COMMAND_LENGTH = 120


def _visible_messages(messages: Sequence[Message]) -> Iterator[dict[str, Any]]:
    for message in messages:
        if isinstance(message, UserMessage):
            text = "\n".join(
                part for part in message.iter_content_parts() if isinstance(part, str)
            )
            yield {"role": "user", "content": text}
        elif isinstance(message, AssistantMessage):
            yield {
                "role": "assistant",
                "content": message.get_message(),
                "tool_calls": message.get_tool_calls(),
            }


def _entries(
    archive: HistoryArchive, messages: Sequence[Message]
) -> Iterator[tuple[int, str, str]]:
    # Resolve only markers still on this branch. System prompts, reasoning,
    # attachments and tool output bodies are outside the conversation log.
    turn = 0
    for message in archive.iter_messages(_visible_messages(messages)):
        role = message.get("role")
        if role not in ("assistant", "user"):
            continue
        if role == "user":
            turn += 1
        text = content_text(message.get("content"))
        if text:
            yield turn, role, text
        if role != "assistant":
            continue
        for call in parse_tool_calls(message.get("tool_calls")) or ():
            name = call.get_name()
            if name in (HISTORY_COMPACTION.tool_name, RUNTIME.history_tool_name):
                continue
            preview = f"{name} {call.get_id()}"
            if name == RUNTIME.bash_tool_name:
                command = call.get_arguments().get("command")
                if isinstance(command, str):
                    preview += " " + " ".join(command[:_COMMAND_LENGTH].split())
            yield turn, "tool", preview


def search_conversation(
    archive: HistoryArchive,
    messages: Sequence[Message],
    query: str,
    start_position: int | None,
    limit: int,
) -> PreformattedToolResult:
    """Return bounded literal matches using the validated history pagination."""
    pattern = re.compile(re.escape(query), re.IGNORECASE)
    start = start_position or 1
    root = ET.Element("conversation-matches")
    position = 0
    for turn, role, text in _entries(archive, messages):
        match = pattern.search(text)
        if not match:
            continue
        position += 1
        if position < start:
            continue
        if position >= start + limit:
            append_text_element(root, "next-position", str(position))
            break
        offset = max(0, match.start() - _EXCERPT_LENGTH // 3)
        excerpt = text[offset : offset + _EXCERPT_LENGTH]
        item = ET.SubElement(
            root, "match", position=str(position), turn=str(turn), role=role
        )
        append_text_element(item, "excerpt", excerpt)
    return PreformattedToolResult(render_xml(root))
