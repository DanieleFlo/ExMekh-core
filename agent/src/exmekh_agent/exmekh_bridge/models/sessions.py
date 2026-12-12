"""Conversation branches, message queues and owned child conversations."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from typing import Any, Literal

from exmekh_lib.config.runtime import RUNTIME
from pydantic import BaseModel, Field

from exmekh_agent.config.agents import DEFAULTS as AGENT_DEFAULTS
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.config.provider import DEFAULTS as PROVIDER_DEFAULTS
from exmekh_agent.exmekh_bridge.models.execution import ToolEvent
from exmekh_agent.exmekh_bridge.models.messages import (
    ChatMessage,
    ImageAttachment,
    ImageReference,
    QueuedMessage,
    SubAgentConversation,
)
from exmekh_agent.exmekh_bridge.models.settings import ChatSettings


class SteeredTurnCheckpoint(BaseModel):
    user_message_id: str
    revision: int
    response: ChatMessage


class ChatSession(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str = app_text("defaults.conversation_title")
    project_id: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    messages: list[ChatMessage] = Field(default_factory=list)
    sub_agent_conversations: list[SubAgentConversation] = Field(default_factory=list)
    queued_messages: list[QueuedMessage] = Field(default_factory=list)
    steered_turn_checkpoint: SteeredTurnCheckpoint | None = None
    model: str = PROVIDER_DEFAULTS["default_model"]
    agent_mode: Literal["deep_agent", "quick_chat"] = AGENT_DEFAULTS["agent_mode"]
    system_prompt: str = ""
    settings: ChatSettings = Field(default_factory=ChatSettings)
    split_origin_id: str | None = None
    split_base_title: str | None = None
    split_number: int = 0

    @property
    def output_archive_scope(self) -> str:
        return self.split_origin_id or self.id

    def retained_output_ids(self) -> Iterator[str]:
        for message in self.messages:
            yield from message.retained_output_ids()
        for child in self.sub_agent_conversations:
            yield from child.retained_output_ids()
        if self.steered_turn_checkpoint is not None:
            yield from self.steered_turn_checkpoint.response.retained_output_ids()

    def split_after(self, message_id: str, number: int) -> ChatSession:
        """Copy a completed turn boundary, retaining only its execution history."""
        index = next(
            (
                index
                for index, message in enumerate(self.messages)
                if message.id == message_id
            ),
            None,
        )
        if index is None:
            raise ValueError(app_text("chat.split.invalid_boundary"))
        message = self.messages[index]
        if not message.can_split:
            raise ValueError(app_text("chat.split.invalid_boundary"))
        branch = self.model_copy(deep=True)
        branch.id = str(uuid.uuid4())
        branch.created_at = branch.updated_at = time.time()
        branch.split_origin_id = self.output_archive_scope
        branch.split_base_title = self.split_base_title or self.title
        branch.split_number = number
        branch.title = f"{branch.split_base_title} ({number})"
        branch.messages = branch.messages[: index + 1]
        cutoff = (
            self.messages[index + 1].timestamp
            if index + 1 < len(self.messages)
            else float("inf")
        )
        branch._discard_branch_state_from(cutoff)
        return branch

    def _discard_branch_state_from(
        self, timestamp: float, *, delegation_retention: dict[str, bool] | None = None
    ) -> None:
        """Reset child calls, pending input and approvals after changing a prefix."""
        self.sub_agent_conversations = [
            child
            for child in self.sub_agent_conversations
            if child.discard_calls_from(
                timestamp, delegation_retention=delegation_retention
            )
        ]
        self.queued_messages = []
        self.steered_turn_checkpoint = None
        self.settings.clear_command_approvals()

    def export_data(self, *, include_history: bool) -> dict[str, Any]:
        """Export conversation content without execution settings or pending input."""
        data = {
            "id": self.id,
            "title": self.title,
            "system_prompt": self.system_prompt,
            "messages": [
                message.export_data(include_history=include_history)
                for message in self.messages
            ],
        }
        if include_history:
            data["sub_agent_conversations"] = [
                child.model_dump(mode="json") for child in self.sub_agent_conversations
            ]
        return data

    def _recorded_messages(self) -> Iterator[ChatMessage]:
        yield from self.messages
        checkpoint = self.steered_turn_checkpoint
        if checkpoint is not None and self._input_for_checkpoint(checkpoint) is not None:
            yield checkpoint.response
        for child in self.sub_agent_conversations:
            yield from child.message_history()

    def retained_inputs(self) -> Iterator[ChatMessage]:
        """Include steering saved inside completed or interrupted turns."""
        for message in self._recorded_messages():
            yield message
            yield from (
                guidance.to_chat_message() for guidance in message.steering_messages
            )

    def pending_inputs(self) -> Iterator[ChatMessage]:
        return (message.to_chat_message() for message in self.queued_messages)

    def saved_context_count(self) -> int:
        return sum(
            message.model_context is not None for message in self._recorded_messages()
        )

    @property
    def message_count(self) -> int:
        return len(self.messages)

    @property
    def subagent_count(self) -> int:
        return len(self.sub_agent_conversations)

    @property
    def is_empty(self) -> bool:
        return not (
            self.messages or self.queued_messages or self.sub_agent_conversations
        )

    @property
    def has_queued_messages(self) -> bool:
        return bool(self.queued_messages)

    def message_history(self) -> list[ChatMessage]:
        """Return the conversation without sharing its mutable message list."""
        return list(self.messages)

    def add_message(self, message: ChatMessage) -> None:
        self.messages.append(message)

    def with_message(self, message: ChatMessage) -> ChatSession:
        """Return a snapshot with an independent message list and one appended item."""
        return self.model_copy(update={"messages": [*self.messages, message]})

    def with_steered_turn_checkpoint(
        self, checkpoint: SteeredTurnCheckpoint
    ) -> ChatSession | None:
        """Snapshot a newer response to the pending input, when they still match."""
        if self._input_for_checkpoint(checkpoint) is None:
            return None
        previous = self.steered_turn_checkpoint
        if (
            previous is not None
            and previous.user_message_id == checkpoint.user_message_id
            and previous.revision >= checkpoint.revision
        ):
            return None
        return self.model_copy(update={"steered_turn_checkpoint": checkpoint})

    def interrupted_steered_response(self) -> ChatMessage | None:
        checkpoint = self.steered_turn_checkpoint
        if (
            checkpoint is None
            or (user := self._input_for_checkpoint(checkpoint)) is None
        ):
            return None
        response = checkpoint.response.model_copy(deep=True)
        response.finish("error", now=response.timestamp)
        response.duration_seconds = max(0.0, response.timestamp - user.timestamp)
        response.error = "interrupted"
        return response

    def _input_for_checkpoint(
        self, checkpoint: SteeredTurnCheckpoint
    ) -> ChatMessage | None:
        if (
            not self.messages
            or checkpoint.response.role != "assistant"
            or not checkpoint.response.steering_messages
        ):
            return None
        message = self.messages[-1]
        return (
            message
            if message.role == "user" and message.id == checkpoint.user_message_id
            else None
        )

    def find_user_message(self, message_id: str) -> ChatMessage | None:
        for message in self.messages:
            found = message.find_user_message(message_id)
            if found is not None:
                return found
        return None

    def revised_user_message(
        self, message_id: str, replacement: ChatMessage
    ) -> ChatSession | None:
        """Build an independent conversation branch without modifying this session."""
        if replacement.role != "user":
            return None
        revised = self.model_copy(deep=True)
        boundary = revised._revision_boundary(message_id)
        if boundary is None:
            return None
        prefix, original, cutoff = boundary
        revised.messages = prefix + [
            replacement.model_copy(
                deep=True,
                update={
                    "id": original.id,
                    "timestamp": original.timestamp,
                },
            )
        ]
        revised._discard_branch_state_from(cutoff)
        return revised

    def with_rewound_turn(
        self,
        *,
        turn_index: int,
        preserved_response: ChatMessage,
        cutoff_timestamp: float,
    ) -> ChatSession | None:
        """Build an independent branch rewound inside an existing assistant turn."""
        if (
            turn_index <= 0
            or turn_index >= len(self.messages)
            or self.messages[turn_index - 1].role != "user"
            or self.messages[turn_index].role != "assistant"
            or preserved_response.role != "assistant"
        ):
            return None
        revised = self.model_copy(deep=True)
        revised.messages = revised.messages[:turn_index]
        delegation_retention = {
            tool.delegation_id: False
            for message in self.messages[turn_index:]
            for tool in message.iter_tool_events()
            if tool.delegation_id
        }
        delegation_retention.update(
            (tool.delegation_id, True)
            for message in [*revised.messages, preserved_response]
            for tool in message.iter_tool_events()
            if tool.delegation_id
        )
        revised._discard_branch_state_from(
            cutoff_timestamp, delegation_retention=delegation_retention
        )
        initiating = revised.messages[-1]
        checkpoint = SteeredTurnCheckpoint(
            user_message_id=initiating.id,
            revision=0,
            response=preserved_response.model_copy(deep=True),
        )
        if revised._input_for_checkpoint(checkpoint) is not None:
            revised.steered_turn_checkpoint = checkpoint
        return revised

    def _revision_boundary(
        self, message_id: str
    ) -> tuple[list[ChatMessage], ChatMessage, float] | None:
        for index, message in enumerate(self.messages):
            if message.role == "user" and message.id == message_id:
                return self.messages[:index], message, message.timestamp
            earlier_guidance = []
            for guidance in message.steering_messages:
                if guidance.id == message_id:
                    # Guidance bubbles precede their owning response. Restart
                    # that response at its initiating input, including child calls.
                    cutoff = next(
                        (
                            item.timestamp
                            for item in reversed(self.messages[:index])
                            if item.role == "user"
                        ),
                        message.timestamp,
                    )
                    return (
                        self.messages[:index] + earlier_guidance,
                        guidance.to_chat_message(),
                        cutoff,
                    )
                earlier_guidance.append(guidance.to_chat_message())
        return None

    def apply_revision(self, revised: ChatSession) -> None:
        """Publish a persisted branch while retaining this managed instance."""
        if revised.id != self.id:
            raise ValueError(
                app_text(
                    "errors_exmekh_bridge.models.revision_belongs_to_another_conversation"
                )
            )
        self.messages = revised.messages
        self.sub_agent_conversations = revised.sub_agent_conversations
        self.queued_messages = revised.queued_messages
        self.steered_turn_checkpoint = revised.steered_turn_checkpoint
        self.settings = revised.settings
        self.updated_at = revised.updated_at

    def find_sub_agent_conversation(
        self, conversation_id: str | None
    ) -> SubAgentConversation | None:
        return next(
            (
                conversation
                for conversation in self.sub_agent_conversations
                if conversation.id == conversation_id
            ),
            None,
        )

    def start_sub_agent_conversation(
        self,
        conversation_id: str,
        path: str,
        persistent_history: bool,
        user_message: str,
        delegation_id: str | None = None,
        *,
        timestamp: float | None = None,
    ) -> SubAgentConversation:
        conversation = self.find_sub_agent_conversation(conversation_id)
        if conversation is None:
            order = 1 + sum(item.path == path for item in self.sub_agent_conversations)
            conversation = SubAgentConversation(
                id=conversation_id,
                path=path,
                order=order,
                persistent_history=persistent_history,
            )
            self.sub_agent_conversations.append(conversation)
        elif (
            conversation.path != path
            or conversation.persistent_history != persistent_history
        ):
            raise ValueError(
                app_text(
                    "errors_exmekh_bridge.models.sub_agent_conversation_changed_identity",
                    value_1=conversation_id,
                )
            )
        conversation.start_call(user_message, delegation_id, timestamp=timestamp)
        return conversation

    def delegated_call_for(
        self, event: ToolEvent, parent: ChatMessage | None
    ) -> tuple[SubAgentConversation, ChatMessage] | None:
        """Resolve the recorded invocation and fall back to unambiguous old records."""
        if event.tool_name != RUNTIME.sub_agent_tool_name:
            return None
        if event.delegation_id:
            for child in self.sub_agent_conversations:
                if answer := child.find_delegated_answer(event.delegation_id):
                    return child, answer
            return None
        if event.end_time is None:
            return None
        arguments = parent.arguments_for_tool(event) if parent else event.arguments
        name, prompt = arguments.get("sub_agent"), arguments.get("text")
        if not isinstance(name, str) or not isinstance(prompt, str):
            return None
        matches = [
            (child, answer)
            for child in self.sub_agent_conversations
            if child.path.rsplit("/", 1)[-1] == name
            for answer in child.legacy_answers(prompt, event.timestamp, event.end_time)
        ]
        return matches[0] if len(matches) == 1 else None

    def cleanup_active_sub_agents(self) -> None:
        """Close any unclosed sub-agent conversations after interruption or error."""
        for conversation in self.sub_agent_conversations:
            conversation.interrupt_call()

    def add_queued_message(
        self,
        text: str,
        display_content: str | None = None,
        *,
        image_urls: list[str] | None = None,
        image_paths: list[str] | None = None,
        attachment_paths: list[str] | None = None,
        image_references: list[ImageReference] | None = None,
        image_attachments: list[ImageAttachment] | None = None,
    ) -> QueuedMessage:
        msg = QueuedMessage(
            text=text,
            display_content=display_content,
            image_urls=image_urls or [],
            image_paths=image_paths or [],
            attachment_paths=attachment_paths,
            image_references=image_references or [],
            image_attachments=image_attachments or [],
        )
        self.enqueue_message(msg)
        return msg

    def enqueue_message(self, message: QueuedMessage) -> None:
        self.queued_messages.append(message)

    def queue_snapshot(self) -> ChatSession:
        """Allow queue operations on an independent list before saving."""
        return self.model_copy(update={"queued_messages": list(self.queued_messages)})

    def next_queued_message(self) -> QueuedMessage | None:
        return self.queued_messages[0] if self.queued_messages else None

    def pop_queued_message(self) -> QueuedMessage | None:
        if self.queued_messages:
            return self.queued_messages.pop(0)
        return None

    def find_queued_message(self, message_id: str) -> QueuedMessage | None:
        return next(
            (message for message in self.queued_messages if message.id == message_id),
            None,
        )

    def remove_queued_message(self, message_id: str) -> QueuedMessage | None:
        for i, m in enumerate(self.queued_messages):
            if m.id == message_id:
                return self.queued_messages.pop(i)
        return None

    def reorder_queued_message(
        self, source_id: str, target_id: str, position: str = "before"
    ) -> bool:
        if source_id == target_id or position not in ("before", "after"):
            return False
        src_idx = next(
            (i for i, m in enumerate(self.queued_messages) if m.id == source_id),
            None,
        )
        if src_idx is None:
            return False
        item = self.queued_messages.pop(src_idx)
        target_idx = next(
            (i for i, m in enumerate(self.queued_messages) if m.id == target_id),
            None,
        )
        if target_idx is None:
            self.queued_messages.insert(src_idx, item)
            return False
        insert_idx = target_idx if position == "before" else target_idx + 1
        self.queued_messages.insert(insert_idx, item)
        return True
