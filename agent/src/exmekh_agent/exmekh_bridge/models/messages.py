"""Message content, guidance and child-agent conversation lifecycle."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from copy import deepcopy
from typing import Any, Literal

from exmekh_lib.core.agents.deep_agent import DeepAgentCompactionProgressEvent
from exmekh_lib.core.models.assistant_message import ToolCall
from pydantic import BaseModel, Field, PrivateAttr

from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.exmekh_bridge.history.compaction import (
    CompactionActivity,
    ModelContextCheckpoint,
    replay_model_context,
    update_compaction_activity,
)
from exmekh_agent.exmekh_bridge.history.recorded_history import (
    RecordedHistory,
    extract_turn_raw_history,
)
from exmekh_agent.exmekh_bridge.history.tool_calls import (
    parse_tool_calls,
)
from exmekh_agent.exmekh_bridge.models.execution import (
    ContentBlock,
    ProviderContextUsage,
    ReasoningBlock,
    SkillNode,
    TerminalStatus,
    ToolEvent,
    ordered_execution_activity,
    record_skill_snapshot,
    record_tool_event,
)
from exmekh_agent.exmekh_bridge.models.inference_timing import InferenceTiming
from exmekh_agent.exmekh_bridge.models.timeline import (
    ExecutionTimeline,
    SteeringInsertion,
)
from exmekh_agent.utils.execution_clock import execution_timestamp

MessageRole = Literal["user", "assistant", "system"]
ImageDestination = Literal["llm", "image", "both"]


class ImageReference(BaseModel):
    """An attachment selected for image editing in addition to, or instead of, vision."""

    path: str
    image_only_preview: str | None = None

    @property
    def destination(self) -> ImageDestination:
        return "image" if self.image_only_preview is not None else "both"


class ImageAttachment(BaseModel):
    path: str
    filename: str
    file_size: int
    # Generator-only previews are stored on the matching ImageReference.
    vision_index: int | None = None


class MessageAttachments(BaseModel):
    image_urls: list[str] = Field(default_factory=list)
    image_paths: list[str] = Field(default_factory=list)
    image_references: list[ImageReference] = Field(default_factory=list)
    image_attachments: list[ImageAttachment] = Field(default_factory=list)
    attachment_paths: list[str] | None = None

    @property
    def visible_image_urls(self) -> list[str]:
        return [
            *self.image_urls,
            *(
                ref.image_only_preview
                for ref in self.image_references
                if ref.image_only_preview is not None
            ),
        ]

    def image_tool_routes(self) -> dict[str, bool]:
        """Identify the attached paths allowed to reach the image tool."""
        routes = dict.fromkeys(self.image_paths, False)
        routes.update(dict.fromkeys((ref.path for ref in self.image_references), True))
        return routes

    def image_attachment_paths(self) -> set[str]:
        return {*self.image_paths, *(ref.path for ref in self.image_references)}

    def attachment_fields(self) -> dict[str, Any]:
        return self.model_dump(include=set(MessageAttachments.model_fields))


class QueuedMessage(MessageAttachments):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    display_content: str | None = None
    created_at: float = Field(default_factory=time.time)

    @property
    def visible_text(self) -> str:
        return self.display_content if self.display_content is not None else self.text

    @classmethod
    def from_user_message(cls, message: ChatMessage) -> QueuedMessage:
        return cls(
            id=message.id,
            text=message.content,
            display_content=message.display_content,
            created_at=message.timestamp,
            **message.attachment_fields(),
        )

    def to_chat_message(self) -> ChatMessage:
        return ChatMessage(
            id=self.id,
            role="user",
            content=self.text,
            display_content=self.display_content,
            timestamp=self.created_at,
            **self.attachment_fields(),
        )

    def dispatch_message(self) -> ChatMessage:
        """Place queued input after the turn that was active when it was written."""
        return self.to_chat_message().model_copy(update={"timestamp": time.time()})


class ChatMessage(MessageAttachments):
    _receiving_content: bool = PrivateAttr(default=False)
    _inference_timing: InferenceTiming | None = PrivateAttr(default=None)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    role: MessageRole
    content: str = ""
    display_content: str | None = None
    reasoning_content: str = ""
    reasoning_blocks: list[ReasoningBlock] = Field(default_factory=list)
    content_blocks: list[ContentBlock] = Field(default_factory=list)
    final_content_block_id: str | None = None
    tool_events: list[ToolEvent] = Field(default_factory=list)
    skills: list[SkillNode] = Field(default_factory=list)
    raw_history: list[dict[str, Any]] = Field(default_factory=list)
    model_context: ModelContextCheckpoint | None = None
    raw_history_start: int | None = Field(default=None, ge=0)
    steering_messages: list[QueuedMessage] = Field(default_factory=list)
    # None identifies older chats whose positions still need history reconstruction.
    steering_insertions: list[SteeringInsertion] | None = None
    skill_history_tree: list[dict[str, Any]] = Field(default_factory=list)
    context_usage: ProviderContextUsage | None = None
    compaction_progress: list[CompactionActivity] = Field(
        default_factory=list, exclude=True
    )
    timestamp: float = Field(default_factory=time.time)
    duration_seconds: float | None = None
    is_streaming: bool = False
    error: str | None = None
    delegation_id: str | None = None

    @property
    def can_split(self) -> bool:
        return self.role == "assistant" and not self.is_streaming and not self.error

    @property
    def visible_text(self) -> str:
        return (
            self.display_content if self.display_content is not None else self.content
        )

    def find_user_message(self, message_id: str) -> ChatMessage | None:
        """Return an independent user input, including guidance owned by this turn."""
        if self.role == "user" and self.id == message_id:
            return self.model_copy(deep=True)
        guidance = next(
            (item for item in self.steering_messages if item.id == message_id), None
        )
        return guidance.to_chat_message() if guidance is not None else None

    def system_prompt_message(self) -> dict[str, Any] | None:
        """Expose the retained prompt through the transcript's public API."""
        return RecordedHistory(
            self.raw_history, self.skill_history_tree
        ).system_prompt_message()

    def has_same_execution_details(self, other: ChatMessage) -> bool:
        """Compare panels independently of root text, reasoning and image progress."""
        return (
            self.raw_history == other.raw_history
            and self.model_context == other.model_context
            and self.skill_history_tree == other.skill_history_tree
            and [skill.execution_details() for skill in self.skills]
            == [skill.execution_details() for skill in other.skills]
            and [tool.execution_details() for tool in self.tool_events]
            == [tool.execution_details() for tool in other.tool_events]
            and self.steering_insertions == other.steering_insertions
        )

    def has_same_activity_blocks(self, other: ChatMessage) -> bool:
        """Compare the rendered blocks without comparing their streaming text."""
        return [(block.id, block.end_time) for block in self.reasoning_blocks] == [
            (block.id, block.end_time) for block in other.reasoning_blocks
        ] and [block.id for block in self.content_blocks] == [
            block.id for block in other.content_blocks
        ]

    @property
    def unsegmented_content(self) -> str:
        """Return the answer for records without root text blocks."""
        return (
            ""
            if any(block.depth == 0 for block in self.content_blocks)
            else self.content
        )

    def with_recorded_execution(self, recorded: ChatMessage) -> ChatMessage:
        """Add the recorded history and merge updates into the live tool invocations."""
        tools: list[ToolEvent] = []
        for event in (*self.tool_events, *recorded.tool_events):
            record_tool_event(tools, event)
        return self.model_copy(
            update={
                "tool_events": tools,
                "raw_history": recorded.raw_history,
                "model_context": recorded.model_context,
                "skill_history_tree": recorded.skill_history_tree,
            }
        )

    def iter_tool_events(self) -> Iterator[ToolEvent]:
        yield from self.tool_events
        for skill in self.skills:
            yield from skill.iter_tool_events()

    def arguments_for_tool(self, event: ToolEvent) -> dict[str, Any]:
        """Resolve arguments through the recorded invocation's public API."""
        if event.arguments:
            return event.arguments
        call_id = event.tool_call_id
        arguments = RecordedHistory(
            self.raw_history, self.skill_history_tree
        ).arguments_for_call(call_id)
        if arguments or call_id is None or self.model_context is None:
            return arguments
        return self.model_context.arguments_for_call(call_id)

    def display_tool(self, event: ToolEvent) -> ToolEvent:
        return next(
            (tool for tool in self.tool_events if tool.same_invocation(event)),
            event,
        )

    def images_for_tool(self, event: ToolEvent) -> list[str]:
        tool = self.display_tool(event)
        if tool.image_urls:
            return list(tool.image_urls)
        return RecordedHistory(
            self.raw_history, self.skill_history_tree
        ).images_for_call(tool.tool_call_id)

    def has_model_images_for_tool(self, event: ToolEvent) -> bool:
        """Use the saved delivery policy, inferring it from legacy attachments."""
        tool = self.display_tool(event)
        if tool.images_in_context is not None:
            return tool.images_in_context
        return bool(
            RecordedHistory(self.raw_history, self.skill_history_tree).images_for_call(
                tool.tool_call_id
            )
        )

    def generated_image_urls(self) -> list[str]:
        """Collect this turn's originals, falling back to retained model previews."""
        originals = [url for tool in self.tool_events for url in tool.image_urls]
        original_calls = {
            tool.tool_call_id
            for tool in self.tool_events
            if tool.tool_call_id is not None and tool.image_urls
        }
        return originals + RecordedHistory(
            self.turn_raw_history(), self.skill_history_tree
        ).tool_image_urls(exclude_calls=original_calls)

    def image_gallery(self) -> list[str]:
        """Keep tool order and include retained images without an invocation."""
        return self.image_gallery_for_tool(None)[0]

    def image_gallery_for_tool(self, event: ToolEvent | None) -> tuple[list[str], int]:
        """Return the gallery and the start of this batch, or of unplaced images."""
        recorded = RecordedHistory(
            self.raw_history, self.skill_history_tree
        ).images_by_call()
        gallery: list[str] = []
        assigned: set[str] = set()
        offset = 0
        for tool in self.tool_events:
            if event is not None and tool.same_invocation(event):
                offset = len(gallery)
            previews = recorded.get(tool.tool_call_id, []) if tool.tool_call_id else []
            gallery.extend(tool.image_urls or previews)
            # Retained model previews may differ from the originals shown in chat.
            assigned.update(previews)
            assigned.update(tool.image_urls)
        if event is None:
            offset = len(gallery)
        gallery.extend(url for url in self.image_urls if url not in assigned)
        return gallery, offset

    def unplaced_images(self) -> list[str]:
        gallery, offset = self.image_gallery_for_tool(None)
        return gallery[offset:]

    def skill_prompt_for_call(self, call_id: str | None) -> str | None:
        """Expose the recorded opening instructions for one exact skill invocation."""
        return RecordedHistory(
            self.raw_history, self.skill_history_tree
        ).skill_prompt_for_call(call_id)

    def skill_opening_output(self, skill: SkillNode) -> tuple[ToolEvent, str] | None:
        """Return the opening call with its instructions when history retained them."""
        invocation = skill.opening_invocation()
        if invocation is None:
            return None
        instructions = self.skill_prompt_for_call(invocation.tool_call_id)
        return (invocation, instructions) if instructions is not None else None

    def output_for_call(self, call_id: str | None) -> str | None:
        """Resolve one invocation without exposing how its transcripts are stored."""
        return RecordedHistory(
            self.raw_history, self.skill_history_tree
        ).output_for_call(
            call_id,
            fallback=self.model_context.output_for_call if self.model_context else None,
        )

    def retained_output_ids(self) -> Iterator[str]:
        yield from RecordedHistory(
            self.raw_history, self.skill_history_tree
        ).output_ids()
        if self.model_context is not None:
            yield from self.model_context.retained_output_ids()

    def find_steering_message(
        self,
        content: str | None = None,
        *,
        message_id: str | None = None,
        excluded_ids: set[str] | None = None,
    ) -> QueuedMessage | None:
        """Match history by identity, falling back to FIFO text for legacy entries."""
        excluded_ids = excluded_ids or set()
        candidates = [
            message
            for message in self.steering_messages
            if message.id not in excluded_ids
        ]
        if message_id:
            for message in candidates:
                if message.id == message_id:
                    return message
        return next(
            (message for message in candidates if message.text == content), None
        )

    def confirmed_steering_insertions(self) -> list[SteeringInsertion]:
        """Use explicit confirmations, reconstructing positions only for older chats."""
        if self.steering_insertions is not None:
            return [item.model_copy(deep=True) for item in self.steering_insertions]

        pending = iter(self.steering_messages)
        current = next(pending, None)
        if current is None:
            return []

        tools_by_id = {
            event.tool_call_id: event
            for event in self.tool_events
            if event.tool_call_id
        }
        skill_paths = {
            node.opening_tool_call_id: node.path
            for skill in self.skills
            for node in skill.iter_nodes()
            if node.opening_tool_call_id
        }
        insertions: list[SteeringInsertion] = []
        preceding_tool: tuple[str | None, str | None] | None = None
        pending_calls: list[ToolCall] = []
        for item in self.turn_raw_history():
            role = str(item.get("role", "")).lower()
            if role in ("tool", "function"):
                call_id = str(item.get("tool_call_id") or "")
                call = next(
                    (
                        candidate
                        for candidate in pending_calls
                        if candidate.get_id() == call_id
                    ),
                    None,
                )
                if call is None and not call_id and pending_calls:
                    call = pending_calls[0]
                if call is not None:
                    pending_calls.remove(call)
                preceding_tool = (
                    call_id or (call.get_id() if call else None),
                    str(item.get("name") or "") or (call.get_name() if call else None),
                )
            elif role == "user":
                if current is not None and item.get("content") == current.text:
                    call_id = preceding_tool[0] if preceding_tool else None
                    event = tools_by_id.get(call_id)
                    insertions.append(
                        SteeringInsertion(
                            message_id=current.id,
                            after_tool_call_id=call_id,
                            tool_name=(preceding_tool[1] if preceding_tool else None)
                            or (event.tool_name if event else None),
                            skill_path=skill_paths.get(
                                call_id, event.skill_path if event else "/"
                            ),
                        )
                    )
                    current = next(pending, None)
            elif role == "assistant":
                pending_calls = parse_tool_calls(item.get("tool_calls")) or []
                preceding_tool = None
            else:
                preceding_tool = None
        return insertions

    def export_data(self, *, include_history: bool) -> dict[str, Any]:
        """Select this message's root or complete execution history."""
        if include_history:
            return self.model_dump(mode="json")
        data = self.model_dump(
            mode="json",
            exclude={
                "skill_history_tree",
                "skills",
                "tool_events",
                "reasoning_blocks",
                "content_blocks",
            },
        )
        data["skills"] = [
            skill.export_data(include_history=False) for skill in self.skills
        ]
        data["tool_events"] = [
            tool.model_dump(mode="json")
            for tool in self.tool_events
            if tool.skill_path == "/"
        ]
        root_reasoning = [block for block in self.reasoning_blocks if block.depth == 0]
        data["reasoning_blocks"] = [
            block.model_dump(mode="json") for block in root_reasoning
        ]
        if self.reasoning_blocks:
            data["reasoning_content"] = "\n\n".join(
                block.content for block in root_reasoning
            )
        return data

    def ordered_activity(self) -> list[SkillNode | ToolEvent]:
        """Expose root invocations through the same timeline used for child skills."""
        return ordered_execution_activity(self.skills, self.tool_events, scope_path="/")

    def execution_timeline(
        self, *, include_stream: bool = False, omit_answer: bool = False
    ) -> ExecutionTimeline:
        """Expose execution order without requiring views to correlate confirmations."""
        blocks = None
        if include_stream:
            reasoning = self.reasoning_blocks
            if not reasoning and self.reasoning_content:
                reasoning = [
                    ReasoningBlock(
                        id=self.id,
                        content=self.reasoning_content,
                        timestamp=0,
                    )
                ]
            answer_id = self._answer_block_id() if omit_answer else None
            blocks = [
                *reasoning,
                *(block for block in self.content_blocks if block.id != answer_id),
            ]
        return ExecutionTimeline(
            self.ordered_activity(),
            self.confirmed_steering_insertions(),
            blocks=blocks,
            compactions=self.model_context.compactions if self.model_context else None,
            active_compactions=self.compaction_progress,
        )

    def _answer_block_id(self) -> str | None:
        if self.final_content_block_id:
            return self.final_content_block_id
        if self.content_blocks and not self.error and not self.is_streaming:
            last = self.content_blocks[-1]
            if (
                last.depth == 0
                and last.content == self.content
                and all(
                    tool.timestamp <= last.timestamp for tool in self.iter_tool_events()
                )
            ):
                return last.id
        return None

    def turn_raw_history(
        self,
        *,
        previous_history: list[dict[str, Any]] | None = None,
        fallback_history: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Keep the entire turn, including guidance received after tool results."""
        return extract_turn_raw_history(
            self.raw_history or fallback_history or [],
            start=self.raw_history_start,
            previous_history=previous_history,
        )

    def append_token(
        self,
        token: str,
        skill_path: str = "/",
        depth: int = 0,
        *,
        timestamp: float | None = None,
    ) -> None:
        """End the active reasoning phase before adding visible answer content."""
        if not token:
            return
        self.close_reasoning(now=timestamp)
        if (
            not self._receiving_content
            or not self.content_blocks
            or self.content_blocks[-1].skill_path != skill_path
            or self.content_blocks[-1].depth != depth
        ):
            self.content_blocks.append(
                ContentBlock(
                    skill_path=skill_path,
                    depth=depth,
                    timestamp=time.time() if timestamp is None else timestamp,
                )
            )
            self._receiving_content = True
        self.content_blocks[-1].content += token
        if depth == 0:
            self.content += token

    def complete_content(
        self,
        response: str,
        *,
        continues_stream: bool = False,
        timestamp: float | None = None,
    ) -> None:
        """Keep prior streamed blocks and reconcile the final assistant text."""
        if not response:
            return
        if self.content_blocks and (self._receiving_content or continues_stream):
            answer = self.content_blocks[-1]
            answer.content = response
        elif self.content_blocks and self.content_blocks[-1].content == response:
            self.content = response
            return
        else:
            answer = ContentBlock(
                content=response,
                timestamp=execution_timestamp() if timestamp is None else timestamp,
            )
            self.content_blocks.append(answer)
        self.final_content_block_id = answer.id
        self.content = response

    def append_reasoning(
        self,
        token: str,
        skill_path: str = "/",
        depth: int = 0,
        *,
        timestamp: float | None = None,
    ) -> None:
        """Own reasoning segmentation instead of exposing block storage to callers."""
        self._receiving_content = False
        self.reasoning_content += token
        if (
            self.reasoning_blocks
            and self.reasoning_blocks[-1].end_time is None
            and self.reasoning_blocks[-1].skill_path == skill_path
            and self.reasoning_blocks[-1].depth == depth
        ):
            self.reasoning_blocks[-1].content += token
            return
        self.close_reasoning(now=timestamp)
        self.reasoning_blocks.append(
            ReasoningBlock(
                skill_path=skill_path,
                depth=depth,
                generation_index=len(self.reasoning_blocks) + 1,
                content=token,
                timestamp=time.time() if timestamp is None else timestamp,
            )
        )

    @property
    def inference_timing(self) -> InferenceTiming | None:
        return self._inference_timing

    def elapsed_seconds(self, now: float) -> float:
        if self.duration_seconds is not None:
            return self.duration_seconds
        return max(0.0, now - self.timestamp)

    def observe_inference_timing(
        self, timing: InferenceTiming | None, *, now: float
    ) -> None:
        previous = self._inference_timing
        self._inference_timing = timing
        if (
            timing
            and timing.preparing_tool
            and not (previous and previous.preparing_tool)
        ):
            self._finish_stream_block(now=now)

    def _finish_stream_block(self, *, now: float | None = None) -> None:
        self.close_reasoning(now=now)
        self._receiving_content = False

    def add_tool_event(self, event: ToolEvent) -> None:
        count = len(self.tool_events)
        record_tool_event(self.tool_events, event)
        if len(self.tool_events) != count:
            timing = self._inference_timing
            if event.is_running and timing and timing.preparing_tool:
                self._inference_timing = None
            self._finish_stream_block()

    def add_skill_event(self, node: SkillNode, action: str = "opened") -> None:
        """Record or update a skill invocation through the shared snapshot API."""
        if action != "updated":
            self._finish_stream_block()
        record_skill_snapshot(self.skills, node.receive_snapshot(action))

    def set_recorded_history(
        self,
        raw_history: list[dict[str, Any]],
        skill_history_tree: list[dict[str, Any]] | None = None,
        *,
        model_context: ModelContextCheckpoint | None = None,
    ) -> None:
        """Attach recorded transcripts so tool and skill outputs stay inspectable live."""
        self.raw_history = deepcopy(raw_history)
        if skill_history_tree is not None:
            self.skill_history_tree = deepcopy(skill_history_tree)
        if model_context is not None:
            self.model_context = model_context.model_copy(deep=True)
            self.raw_history_start = model_context.turn_start

    def set_compaction_progress(
        self, event: DeepAgentCompactionProgressEvent, *, timestamp: float
    ) -> None:
        if update_compaction_activity(
            self.compaction_progress, event, timestamp=timestamp
        ):
            self._finish_stream_block(now=timestamp)

    def close_reasoning(self, *, now: float | None = None) -> None:
        for block in self.reasoning_blocks:
            block.finalize_timing(now=now)

    def finish(self, status: TerminalStatus, *, now: float | None = None) -> None:
        """Close the streamed message and all pending nested executions."""
        current = now if now is not None else time.time()
        self.finalize_execution(status, now=current)
        self.duration_seconds = max(0.0, current - self.timestamp)
        self.is_streaming = False

    def finalize_execution(
        self, status: TerminalStatus, *, now: float | None = None
    ) -> None:
        """Finalize owned reasoning, tools and skills through their lifecycle APIs."""
        current = now if now is not None else time.time()
        self.compaction_progress.clear()
        self._inference_timing = None
        self._finish_stream_block(now=current)
        for event in self.tool_events:
            event.finalize_timing(status, now=current)
        for skill in self.skills:
            skill.finalize_timing(status, now=current)


class SubAgentConversation(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    path: str
    order: int = 1
    persistent_history: bool = True
    status: Literal["active", "completed", "error"] = "active"
    messages: list[ChatMessage] = Field(default_factory=list)
    raw_history: list[dict[str, Any]] = Field(default_factory=list)
    skill_history_tree: list[dict[str, Any]] = Field(default_factory=list)

    def message_history(self) -> list[ChatMessage]:
        return list(self.messages)

    def latest_message(self) -> ChatMessage | None:
        return self.messages[-1] if self.messages else None

    def retained_output_ids(self) -> Iterator[str]:
        yield from RecordedHistory(
            self.raw_history, self.skill_history_tree
        ).output_ids()
        for message in self.messages:
            yield from message.retained_output_ids()

    def find_delegated_answer(self, delegation_id: str) -> ChatMessage | None:
        return next(
            (
                message
                for message in self.messages
                if message.delegation_id == delegation_id
            ),
            None,
        )

    def legacy_answers(
        self, prompt: str, started_at: float, ended_at: float
    ) -> Iterator[ChatMessage]:
        for request, answer in zip(self.messages, self.messages[1:]):
            if (
                request.role == "user"
                and request.content == prompt
                and answer.role == "assistant"
                and answer.delegation_id is None
                and started_at <= answer.timestamp <= ended_at
            ):
                yield answer

    def replay_history(self) -> list[dict[str, Any] | ChatMessage]:
        """Replay the retained ExMekh-Lib snapshot, with a safe fallback for legacy calls."""
        resumed = replay_model_context(self.messages)
        if resumed is not None:
            return resumed
        return (
            deepcopy(self.raw_history) if self.raw_history else deepcopy(self.messages)
        )

    def discard_calls_from(
        self, timestamp: float, *, delegation_retention: dict[str, bool] | None = None
    ) -> bool:
        """Retain only the completed prefix before a revised parent turn."""
        retained_count = 0
        for index, message in enumerate(self.messages):
            if message.is_streaming:
                break
            if message.role != "assistant":
                continue
            keep = (delegation_retention or {}).get(message.delegation_id or "")
            if keep is None:
                # Legacy records lack delegation IDs. Compare the entire call interval.
                request = self.messages[index - 1] if index else message
                keep = max(request.timestamp, message.timestamp) < timestamp
            if not keep:
                break
            retained_count = index + 1
        self.messages = self.messages[:retained_count]
        if not self.messages:
            self.raw_history = []
            self.skill_history_tree = []
            return False
        last = self.messages[-1]
        self.raw_history = deepcopy(last.raw_history)
        self.skill_history_tree = deepcopy(last.skill_history_tree)
        self.status = "error" if last.error else "completed"
        return True

    def start_call(
        self,
        user_message: str,
        delegation_id: str | None = None,
        *,
        timestamp: float | None = None,
    ) -> None:
        if self.messages and self.messages[-1].is_streaming:
            raise ValueError(
                app_text(
                    "errors_exmekh_bridge.models.sub_agent_conversation_is_already_active",
                    value_1=self.id,
                )
            )
        self.status = "active"
        now = execution_timestamp() if timestamp is None else timestamp
        self.messages.append(
            ChatMessage(role="user", content=user_message, timestamp=now)
        )
        self.messages.append(
            ChatMessage(
                role="assistant",
                is_streaming=True,
                delegation_id=delegation_id,
                timestamp=now,
            )
        )

    def append_token(
        self,
        token: str,
        skill_path: str = "/",
        depth: int = 0,
        *,
        timestamp: float | None = None,
    ) -> None:
        self._active_assistant().append_token(
            token, skill_path, depth, timestamp=timestamp
        )

    def append_reasoning(
        self,
        token: str,
        skill_path: str,
        depth: int,
        *,
        timestamp: float | None = None,
    ) -> None:
        self._active_assistant().append_reasoning(
            token, skill_path, depth, timestamp=timestamp
        )

    def observe_inference_timing(
        self, timing: InferenceTiming | None, *, now: float
    ) -> None:
        self._active_assistant().observe_inference_timing(timing, now=now)

    def add_tool_event(self, event: ToolEvent) -> None:
        self._active_assistant().add_tool_event(event)

    def add_skill_event(self, node: SkillNode, action: str = "opened") -> None:
        self._active_assistant().add_skill_event(node, action)

    def set_raw_history(
        self,
        raw_history: list[dict[str, Any]],
        skill_history_tree: list[dict[str, Any]] | None = None,
        *,
        model_context: ModelContextCheckpoint | None = None,
    ) -> None:
        self._record_history(
            self._active_assistant(), raw_history, skill_history_tree, model_context
        )

    def set_model_context(
        self,
        context: ModelContextCheckpoint,
        raw_history: list[dict[str, Any]],
        skill_history_tree: list[dict[str, Any]] | None = None,
    ) -> None:
        """Attach a restored context to the latest message, even after completion."""
        self._record_history(
            self.messages[-1], raw_history, skill_history_tree, context
        )

    def _record_history(
        self,
        message: ChatMessage,
        raw_history: list[dict[str, Any]],
        skill_history_tree: list[dict[str, Any]] | None,
        model_context: ModelContextCheckpoint | None,
    ) -> None:
        message.set_recorded_history(
            raw_history, skill_history_tree, model_context=model_context
        )
        self.raw_history = deepcopy(raw_history)
        if skill_history_tree is not None:
            self.skill_history_tree = deepcopy(skill_history_tree)

    def set_compaction_progress(
        self, event: DeepAgentCompactionProgressEvent, *, timestamp: float
    ) -> None:
        self._active_assistant().set_compaction_progress(event, timestamp=timestamp)

    def complete_call(
        self,
        response: str,
        raw_history: list[dict[str, Any]],
        skill_history_tree: list[dict[str, Any]] | None = None,
        *,
        model_context: ModelContextCheckpoint | None = None,
        timestamp: float | None = None,
    ) -> None:
        message = self._active_assistant()
        message.complete_content(response, timestamp=timestamp)
        self.set_raw_history(
            raw_history, skill_history_tree, model_context=model_context
        )
        message.finish("completed", now=timestamp)
        self.status = "completed"

    def fail_call(self, *, timestamp: float | None = None) -> None:
        message = self._active_assistant()
        message.error = app_text("execution.models.sub_agent_call_failed")
        message.finish("error", now=timestamp)
        self.status = "error"

    def interrupt_call(self) -> None:
        """Fail an unfinished call; repeated cleanup leaves terminal calls unchanged."""
        if self.messages and self.messages[-1].is_streaming:
            self.fail_call()
        elif self.status == "active":
            self.status = "error"

    def _active_assistant(self) -> ChatMessage:
        if not self.messages or not self.messages[-1].is_streaming:
            raise ValueError(
                app_text(
                    "errors_exmekh_bridge.models.sub_agent_conversation_has_no_active_call",
                    value_1=self.id,
                )
            )
        return self.messages[-1]


class ChatTitle(BaseModel):
    """Structured output schema for generating a concise chat session title."""

    title: str = Field(
        description=app_text("execution.agent_runner.title_schema_description")
    )
