"""Interpret recorded invocation transcripts without exposing their storage layout."""

from __future__ import annotations

import json
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import chain
from typing import Any

from exmekh_agent.config.formatting import DEFAULTS as FORMAT_DEFAULTS
from exmekh_agent.exmekh_bridge.history.recorded_output import RecordedToolOutput
from exmekh_agent.exmekh_bridge.history.skill_history import skill_opening_call_id
from exmekh_agent.exmekh_bridge.history.tool_attachments import (
    tool_attachment_image_urls,
)
from exmekh_agent.exmekh_bridge.history.tool_calls import (
    extract_tool_arguments,
    restore_tool_call_ids,
)


@dataclass(frozen=True)
class RecordedHistory:
    messages: list[dict[str, Any]]
    skills: list[dict[str, Any]] = field(default_factory=list)

    def messages_after(self, previous: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return a cumulative suffix, or all independent messages, as owned data.

        Matching includes call IDs, arguments and attachments: equal role/text
        alone does not establish that two recorded messages are the same.
        """
        if self.messages[: len(previous)] == previous:
            return deepcopy(self.messages[len(previous) :])
        return deepcopy(self.messages)

    def system_prompt_message(self) -> dict[str, Any] | None:
        """Return the first nonempty root prompt without sharing retained data."""
        for message in self.messages:
            role = str(message.get("role", "")).lower()
            if (
                role in {"system", "developer"}
                and str(message.get("content", "")).strip()
            ):
                owned = deepcopy(message)
                owned["role"] = role
                return owned
        return None

    def scopes(self) -> Iterator[list[dict[str, Any]]]:
        """Visit the root transcript and all retained skill transcripts."""
        yield self.messages
        for skill in self._skill_entries():
            yield skill.get("history") or []

    def _skill_entries(self) -> Iterator[dict[str, Any]]:
        pending = list(self.skills)
        for skill in pending:
            yield skill
            pending.extend(skill.get("children") or [])

    def output_ids(self) -> Iterator[str]:
        """Include retained skill results and their references outside the working context."""
        messages = (
            message.get("content")
            for scope in self.scopes()
            for message in scope
            if self._is_tool_message(message)
        )
        for content in chain(
            messages, (skill.get("output") for skill in self._skill_entries())
        ):
            yield from RecordedToolOutput.output_ids(content)

    def arguments_for_call(self, call_id: str | None) -> dict[str, Any]:
        for scope in self.scopes():
            arguments = extract_tool_arguments(scope, call_id)
            if arguments:
                return arguments
        return {}

    def tool_image_urls(self, *, exclude_calls: set[str] | None = None) -> list[str]:
        """Read generated attachments across root and retained skill transcripts."""
        return [
            url
            for message in self._tool_messages()
            if message.get("tool_call_id") not in (exclude_calls or set())
            for url in tool_attachment_image_urls(message.get("attachments"))
        ]

    def images_for_call(self, call_id: str | None) -> list[str]:
        """Resolve image attachments using the same legacy correlation as outputs."""
        if call_id is None:
            return []
        return [
            url
            for message in self._tool_messages()
            if message.get("tool_call_id") == call_id
            for url in tool_attachment_image_urls(message.get("attachments"))
        ]

    def _tool_messages(self) -> Iterator[dict[str, Any]]:
        for scope in self.scopes():
            correlated = deepcopy(scope)
            restore_tool_call_ids(correlated)
            yield from filter(self._is_tool_message, correlated)

    @staticmethod
    def _is_tool_message(message: dict[str, Any]) -> bool:
        return str(message.get("role", "")).lower() in {"tool", "function"}

    def output_for_call(self, call_id: str | None) -> str | None:
        if call_id is None:
            return None
        for message in self._tool_messages():
            if message.get("tool_call_id") != call_id:
                continue
            content = message.get("content")
            if content is not None:
                return (
                    content
                    if isinstance(content, str)
                    else json.dumps(
                        content,
                        ensure_ascii=False,
                        indent=FORMAT_DEFAULTS["indent_spaces"],
                    )
                )
        for skill in self._skill_entries():
            output = skill.get("output")
            if isinstance(output, str) and skill_opening_call_id(skill) == call_id:
                return output
        return None

    def restored_snapshot(
        self, image_content: dict[str, list[dict[str, Any]]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Restore image payloads and omitted invocation IDs on an owned copy."""
        restored = deepcopy(self)
        for scope in restored.scopes():
            restore_tool_call_ids(scope)
            self._restore_scope_user_content(scope, image_content)
        return restored.messages, restored.skills

    def restore_user_content(
        self, image_content: dict[str, list[dict[str, Any]]]
    ) -> None:
        """Restore serialized user payloads across all scopes of an owned transcript."""
        for scope in self.scopes():
            self._restore_scope_user_content(scope, image_content)

    @staticmethod
    def _restore_scope_user_content(
        scope: list[dict[str, Any]], image_content: dict[str, list[dict[str, Any]]]
    ) -> None:
        for message in scope:
            content = message.get("content")
            if (
                message.get("role") == "user"
                and isinstance(content, str)
                and content in image_content
            ):
                message["content"] = deepcopy(image_content[content])


def extract_turn_raw_history(
    raw_history: list[dict[str, Any]],
    *,
    start: int | None = None,
    previous_history: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Isolate a turn using its explicit boundary or a legacy cumulative prefix."""
    if start is None:
        if (
            previous_history
            and raw_history[: len(previous_history)] == previous_history
        ):
            start = len(previous_history)
        else:
            start = 1 + max(
                (
                    index
                    for index, item in enumerate(raw_history)
                    if str(item.get("role", "")).lower() == "user"
                ),
                default=-1,
            )
    return [
        item
        for item in raw_history[start:]
        if str(item.get("role", "")).lower() != "system"
    ]
