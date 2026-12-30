"""Invocation lifecycle, timing, execution ordering and provider token usage."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal

from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.interfaces.operation_progress import OperationProgress
from pydantic import BaseModel, Field

from exmekh_agent.exmekh_bridge.history.recorded_output import RecordedToolOutput
from exmekh_agent.utils.execution_clock import execution_timestamp

TerminalStatus = Literal["completed", "error"]
ImageState = Literal["running", "completed", "error", "unavailable"]
ToolInvocationKey = tuple[str | None, str, str, int]
type SkillExecutionDetails = tuple[
    dict[str, Any], list[dict[str, Any]], list[SkillExecutionDetails]
]


class ToolEvent(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tool_call_id: str | None = None
    event_type: str = "execution"  # tool_start, tool_end, execution
    status: Literal["running", "completed", "error"] = "completed"
    tool_name: str
    delegation_id: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    approval_state: Literal["pending", "approved", "denied"] | None = None
    image_urls: list[str] = Field(default_factory=list)
    images_in_context: bool | None = None
    image_state: ImageState | None = None
    image_progress: OperationProgress | None = None
    depth: int = 0
    skill_path: str = "/"
    timestamp: float = Field(default_factory=execution_timestamp)
    end_time: float | None = None
    duration_seconds: float | None = None

    @property
    def is_running(self) -> bool:
        return self.execution_status == "running"

    @property
    def is_running_sub_agent(self) -> bool:
        return self.is_running and self.tool_name == RUNTIME.sub_agent_tool_name

    @property
    def is_generating_image(self) -> bool:
        return (
            self.is_running
            if self.image_state is None
            else self.image_state == "running"
        )

    @property
    def execution_status(self) -> Literal["running", "completed", "error"]:
        """Interpret terminal events and legacy starts consistently for all views."""
        if self.event_type == "tool_end":
            return "error" if self.status == "error" else "completed"
        if self.status == "running" or (
            self.event_type == "tool_start"
            and self.status == "completed"
            and self.end_time is None
            and self.duration_seconds is None
        ):
            return "running"
        return self.status

    def outcome(
        self, output: str | None
    ) -> Literal["running", "failed", "negative_result", "completed"]:
        """Distinguish a failed execution from a tool returning a negative answer."""
        if self.is_running:
            return "running"
        if self.execution_status == "error":
            return "failed"
        if RecordedToolOutput.reports_failure(output):
            return "negative_result"
        return "completed"

    def same_invocation(self, other: ToolEvent) -> bool:
        """Saved events without a provider call ID still have a local identity."""
        if self.tool_call_id is None or other.tool_call_id is None:
            return self.id == other.id
        return self.invocation_key == other.invocation_key

    def matches_call(self, incoming: ToolEvent) -> bool:
        """Use invocation IDs when available; otherwise match the execution scope."""
        same_scope = (
            self.tool_name == incoming.tool_name
            and self.skill_path == incoming.skill_path
            and self.depth == incoming.depth
        )
        return same_scope and (
            incoming.tool_call_id is None or self.tool_call_id == incoming.tool_call_id
        )

    @property
    def invocation_key(self) -> ToolInvocationKey:
        """Call IDs are unique only within a tool's execution scope."""
        return self.tool_call_id, self.tool_name, self.skill_path, self.depth

    def execution_details(self) -> dict[str, Any]:
        """Describe the rendered invocation independently of transient progress."""
        return self.model_dump(exclude={"image_progress"})

    def is_progress_update_for(self, previous: ToolEvent) -> bool:
        return (
            self.image_progress is not None
            and previous.matches_update(self)
            and self.execution_details() == previous.execution_details()
        )

    def complete_from(self, incoming: ToolEvent) -> None:
        """Apply a terminal update while retaining this invocation's opening time."""
        self.event_type = "tool_end"
        self.status = "error" if incoming.status == "error" else "completed"
        self.end_time = (
            incoming.end_time if incoming.end_time is not None else incoming.timestamp
        )
        self.duration_seconds = (
            incoming.duration_seconds
            if incoming.duration_seconds is not None
            else max(0.0, self.end_time - self.timestamp)
        )
        if not self.arguments:
            self.arguments = deepcopy(incoming.arguments)

    def matches_update(self, incoming: ToolEvent) -> bool:
        """Correlate callbacks, including replayed legacy results without call IDs."""
        if not self.matches_call(incoming):
            return False
        if (
            self.id == incoming.id
            or incoming.tool_call_id is not None
            or self.is_running
        ):
            return True
        result_time = (
            incoming.end_time if incoming.end_time is not None else incoming.timestamp
        )
        return not incoming.is_running and self.end_time == result_time

    def merge_update(self, incoming: ToolEvent) -> None:
        """Keep the first terminal result while accepting missing arguments later."""
        if incoming.delegation_id is not None:
            self.delegation_id = incoming.delegation_id
        if incoming.approval_state is not None:
            self.approval_state = incoming.approval_state
        if incoming.image_state is not None and (
            incoming.image_state != "running"
            or self.image_state not in {"completed", "error", "unavailable"}
        ):
            self.image_state = incoming.image_state
        if incoming.image_progress is not None and incoming.image_progress.follows(
            self.image_progress
        ):
            self.image_progress = incoming.image_progress
        if incoming.images_in_context is not None:
            self.images_in_context = incoming.images_in_context
        if incoming.image_urls:
            self.image_urls = list(incoming.image_urls)
        if self.is_running and not incoming.is_running:
            self.complete_from(incoming)
        elif not self.arguments:
            self.arguments = deepcopy(incoming.arguments)
        if self.execution_status == "error":
            self.finalize_timing("error")

    def normalized_copy(self) -> ToolEvent:
        """Normalize an incoming event without mutating the publisher's instance."""
        event = self.model_copy(deep=True)
        event.status = self.execution_status
        if event.is_running:
            event.event_type = "tool_start"
        else:
            if event.event_type == "tool_start":
                event.event_type = "tool_end"
            if event.end_time is None:
                event.end_time = event.timestamp
            event.finalize_timing()
        return event

    def finalize_timing(
        self, status: TerminalStatus | None = None, *, now: float | None = None
    ) -> None:
        """Close a running tool when requested, preserving recorded terminal results."""
        if status == "error":
            if self.image_state == "running":
                self.image_state = "error"
            if self.approval_state == "pending":
                self.approval_state = None
        if self.is_running and status is not None:
            self.status = status
            self.event_type = "tool_end"
            self.end_time = now if now is not None else execution_timestamp()
        if self.duration_seconds is None:
            if self.end_time is not None:
                self.duration_seconds = max(0.0, self.end_time - self.timestamp)
            elif not self.is_running:
                self.duration_seconds = 0.0

    @property
    def has_timing(self) -> bool:
        return (
            self.is_running
            or self.duration_seconds is not None
            or self.end_time is not None
        )

    def elapsed_seconds(self, now: float | None = None) -> float:
        """Return the tool execution duration or live elapsed time in seconds."""
        if self.duration_seconds is not None:
            return max(0.0, self.duration_seconds)
        if self.end_time is not None:
            return max(0.0, self.end_time - self.timestamp)
        if self.is_running:
            current = now if now is not None else execution_timestamp()
            return max(0.0, current - self.timestamp)
        return 0.0


def record_tool_event(events: list[ToolEvent], incoming: ToolEvent) -> ToolEvent:
    """Keep one independent entry per invocation, preserving its first result."""
    existing = next(
        (event for event in reversed(events) if event.matches_update(incoming)),
        None,
    )
    if existing is not None:
        existing.merge_update(incoming)
        return existing
    recorded = incoming.normalized_copy()
    events.append(recorded)
    return recorded


class ContentBlock(BaseModel):
    """Consecutive visible response tokens from one execution scope."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    skill_path: str = "/"
    depth: int = 0
    content: str = ""
    timestamp: float = Field(default_factory=execution_timestamp)

    def token_snapshot(self, token: str) -> ContentBlock:
        """Detach the published token from the block still being accumulated."""
        return self.model_copy(update={"content": token})


class ReasoningBlock(ContentBlock):
    generation_index: int = 1
    end_time: float | None = None
    duration_seconds: float | None = None

    def finalize_timing(self, *, now: float | None = None) -> None:
        """Close this reasoning block without replacing previously recorded timing."""
        if self.end_time is None:
            self.end_time = now if now is not None else execution_timestamp()
        if self.duration_seconds is None:
            self.duration_seconds = max(0.0, self.end_time - self.timestamp)

    def elapsed_seconds(self, now: float | None = None) -> float:
        """Return the thinking block duration or live elapsed time in seconds."""
        if self.duration_seconds is not None:
            return max(0.0, self.duration_seconds)
        if self.end_time is not None:
            return max(0.0, self.end_time - self.timestamp)
        current = now if now is not None else execution_timestamp()
        return max(0.0, current - self.timestamp)


class SkillNode(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = "root"
    path: str = "/"
    depth: int = 0
    status: Literal["active", "completed", "error"] = "active"
    start_time: float = Field(default_factory=execution_timestamp)
    end_time: float | None = None
    duration_seconds: float | None = None
    reasoning_blocks: list[ReasoningBlock] = Field(default_factory=list)
    tool_events: list[ToolEvent] = Field(default_factory=list)
    sub_skills: list[SkillNode] = Field(default_factory=list)
    is_collapsed: bool = False
    tokens_before_close: int | None = None
    tokens_after_close: int | None = None
    opening_tool_call_id: str | None = None
    tokens_pending: bool = False

    def receive_snapshot(self, action: str) -> SkillNode:
        """Own the published data and apply the lifecycle event to the copy."""
        snapshot = self.model_copy(deep=True)
        snapshot.finalize_timing(action if action in ("completed", "error") else None)
        return snapshot

    def execution_details(self) -> SkillExecutionDetails:
        """Panel structure and results, excluding transient image progress."""
        return (
            self.model_dump(exclude={"tool_events", "sub_skills"}),
            [tool.execution_details() for tool in self.tool_events],
            [child.execution_details() for child in self.sub_skills],
        )

    def add_tool_event(self, event: ToolEvent) -> None:
        """Apply the same invocation lifecycle used by chat messages."""
        for block in self.reasoning_blocks:
            block.finalize_timing()
        record_tool_event(self.tool_events, event)

    def completed_exit_call_ids(self) -> Iterator[str]:
        """Identify returns owned by this invocation and its descendants."""
        for node in self.iter_nodes():
            for event in node.tool_events:
                if (
                    event.tool_name == RUNTIME.exit_tool_name
                    and event.skill_path == node.path
                    and event.execution_status == "completed"
                    and event.tool_call_id is not None
                ):
                    yield event.tool_call_id

    def ordered_activity(self) -> list[SkillNode | ToolEvent]:
        """Expose child invocations and tools once, in their opening order."""
        return ordered_execution_activity(
            self.sub_skills,
            self.tool_events,
            excluded_opening_ids=(
                {self.opening_tool_call_id} if self.opening_tool_call_id else None
            ),
        )

    def opening_invocation(self) -> ToolEvent | None:
        """Describe the opening call independently of the skill's execution."""
        if self.opening_tool_call_id is None:
            return None
        return ToolEvent(
            id=f"skill-opening:{self.id}",
            tool_call_id=self.opening_tool_call_id,
            tool_name=self.name,
            skill_path=self.path.rpartition("/")[0] or "/",
            depth=max(0, self.depth - 1),
            timestamp=self.start_time,
        )

    def export_data(self, *, include_history: bool) -> dict[str, Any]:
        """Retain invocation metadata when nested execution details are omitted."""
        if include_history:
            return self.model_dump(mode="json")
        data = self.model_dump(
            mode="json", exclude={"reasoning_blocks", "tool_events", "sub_skills"}
        )
        data["sub_skills"] = [
            child.export_data(include_history=False) for child in self.sub_skills
        ]
        return data

    @property
    def has_closure_tokens(self) -> bool:
        return (
            self.tokens_before_close is not None and self.tokens_after_close is not None
        )

    def record_closure_tokens(self, before: int, after: int) -> None:
        """Freeze this invocation's closure totals, preserving the first measurement."""
        if not self.has_closure_tokens:
            self.tokens_before_close = before
            self.tokens_after_close = after
        self.tokens_pending = False

    def await_closure_tokens(self) -> None:
        if not self.has_closure_tokens:
            self.tokens_pending = True

    def matches_invocation(self, path: str, call_id: str | None = None) -> bool:
        return self.path == path and (
            call_id is None or self.opening_tool_call_id == call_id
        )

    def find_invocation(
        self, path: str, call_id: str | None = None
    ) -> SkillNode | None:
        """Find this invocation or its most recent matching descendant."""
        if self.matches_invocation(path, call_id):
            return self
        for child in reversed(self.sub_skills):
            found = child.find_invocation(path, call_id)
            if found is not None:
                return found
        return None

    def attach_descendant(self, node: SkillNode) -> bool:
        """Attach a new invocation to its deepest known parent in this tree."""
        if not node.path.startswith(self.path.rstrip("/") + "/"):
            return False
        for child in reversed(self.sub_skills):
            if child.attach_descendant(node):
                return True
        self.sub_skills.append(node)
        return True

    def iter_nodes(self) -> Iterator[SkillNode]:
        """Visit this skill and its descendants without exposing traversal details."""
        yield self
        for child in self.sub_skills:
            yield from child.iter_nodes()

    def iter_tool_events(self) -> Iterator[ToolEvent]:
        for node in self.iter_nodes():
            yield from node.tool_events

    @property
    def action_count(self) -> int:
        """Count actions across the whole invocation, including nested skills."""
        return sum(len(node.tool_events) for node in self.iter_nodes())

    def merge_snapshot(self, snapshot: SkillNode) -> None:
        """Apply a stream update while retaining opening time and frozen totals."""
        self.start_time = min(self.start_time, snapshot.start_time)
        if self.status == "active":
            self.status = snapshot.status
            self.end_time = snapshot.end_time
            self.duration_seconds = snapshot.duration_seconds
            self.is_collapsed = snapshot.is_collapsed
        if self.end_time is not None:
            self.duration_seconds = max(0.0, self.end_time - self.start_time)
        self.opening_tool_call_id = (
            snapshot.opening_tool_call_id or self.opening_tool_call_id
        )
        if snapshot.has_closure_tokens:
            self.record_closure_tokens(
                snapshot.tokens_before_close, snapshot.tokens_after_close
            )
        elif snapshot.tokens_pending:
            self.await_closure_tokens()
        if snapshot.reasoning_blocks:
            self.reasoning_blocks = [
                block.model_copy(deep=True) for block in snapshot.reasoning_blocks
            ]
        if snapshot.tool_events:
            for event in snapshot.tool_events:
                record_tool_event(self.tool_events, event)
        for child in snapshot.sub_skills:
            existing = next(
                (
                    node
                    for node in reversed(self.sub_skills)
                    if node.matches_invocation(child.path, child.opening_tool_call_id)
                ),
                None,
            )
            if existing is not None:
                existing.merge_snapshot(child)
            else:
                self.sub_skills.append(child.model_copy(deep=True))
        self.finalize_timing()

    def finalize_timing(
        self, status: TerminalStatus | None = None, *, now: float | None = None
    ) -> None:
        """Finalize this skill and its descendants, preserving completed/error states."""
        current = now if now is not None else execution_timestamp()
        if self.status == "active" and status is not None:
            self.status = status
        terminal_status = None if self.status == "active" else self.status
        if terminal_status is not None:
            if self.end_time is None:
                self.end_time = current
            if self.duration_seconds is None:
                self.duration_seconds = max(0.0, self.end_time - self.start_time)
        closed_at = self.end_time if self.end_time is not None else current
        for block in self.reasoning_blocks:
            if terminal_status is not None or block.end_time is not None:
                block.finalize_timing(now=closed_at)
        for event in self.tool_events:
            event.finalize_timing(terminal_status, now=closed_at)
        for child in self.sub_skills:
            child.finalize_timing(terminal_status, now=closed_at)

    def elapsed_seconds(self, now: float | None = None) -> float:
        """Return the skill open-to-close duration or live elapsed time in seconds."""
        if self.duration_seconds is not None:
            return max(0.0, self.duration_seconds)
        if self.end_time is not None:
            return max(0.0, self.end_time - self.start_time)
        if self.status == "active":
            current = now if now is not None else execution_timestamp()
            return max(0.0, current - self.start_time)
        return 0.0


def find_skill_invocation(
    skills: list[SkillNode], path: str, call_id: str | None = None
) -> SkillNode | None:
    for root in reversed(skills):
        found = root.find_invocation(path, call_id)
        if found is not None:
            return found
    return None


def record_skill_snapshot(
    skills: list[SkillNode], snapshot: SkillNode
) -> SkillNode | None:
    """Merge an invocation and return it when only transient details changed."""
    existing = find_skill_invocation(
        skills, snapshot.path, snapshot.opening_tool_call_id
    )
    if existing is not None:
        previous = existing.execution_details()
        existing.merge_snapshot(snapshot)
        return existing if previous == existing.execution_details() else None

    for root in reversed(skills):
        if root.attach_descendant(snapshot):
            return None
    if snapshot.depth <= 1:
        skills.append(snapshot)
    return None


def ordered_execution_activity(
    skills: list[SkillNode],
    tools: list[ToolEvent],
    *,
    scope_path: str | None = None,
    excluded_opening_ids: set[str] | None = None,
) -> list[SkillNode | ToolEvent]:
    """Expose tools, skill openings and nested returns once per invocation."""
    opening_ids = {skill.opening_tool_call_id for skill in skills}
    if excluded_opening_ids:
        opening_ids.update(excluded_opening_ids)
    nested_exit_ids = {
        call_id for skill in skills for call_id in skill.completed_exit_call_ids()
    }
    recorded_tools: list[ToolEvent] = []
    for event in tools:
        if skills and scope_path is not None and event.skill_path != scope_path:
            continue
        if event.tool_call_id is not None and event.tool_call_id in opening_ids:
            continue
        if (
            event.tool_name == RUNTIME.exit_tool_name
            and event.tool_call_id in nested_exit_ids
        ):
            continue
        record_tool_event(recorded_tools, event)
    return sorted(
        [*skills, *recorded_tools],
        key=lambda activity: (
            activity.start_time
            if isinstance(activity, SkillNode)
            else activity.timestamp
        ),
    )


@dataclass(frozen=True)
class ContextUsageSummary:
    model_name: str
    used_tokens: int
    context_length: int
    estimated: bool
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    image_tokens: int | None = None
    image_tokens_estimated: bool = False
    system_prompt_tokens: int | None = None
    system_prompt_tokens_estimated: bool = False

    @property
    def percentage(self) -> float:
        return (
            max(0, self.used_tokens) / self.context_length * 100
            if self.context_length > 0
            else 0.0
        )


def _prompt_detail(
    reported: int | None, estimate: int | None, prompt: int
) -> tuple[int | None, bool]:
    if type(reported) is int and 0 <= reported <= prompt:
        return reported, False
    if estimate is None:
        return None, False
    return min(estimate, prompt), True


class ProviderContextUsage(BaseModel):
    """One model request's context, with authoritative totals when available."""

    prompt_tokens: int
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    image_tokens: int | None = None
    image_tokens_estimated: bool = False
    system_prompt_tokens: int | None = None
    system_prompt_tokens_estimated: bool = False
    model_name: str | None = None
    endpoint_id: str | None = None
    prompt_estimated: bool = False
    return_call_id: str | None = None
    streamed_content: str = ""
    streamed_reasoning: str = ""
    completion_estimate: int | None = None
    is_final: bool = False
    closure_tokens_ready: bool = False
    origin: str | None = None
    history_prefix: str | None = None

    @property
    def is_estimated(self) -> bool:
        return self.prompt_estimated or self.completion_tokens is None

    @property
    def authoritative_total(self) -> int | None:
        if self.prompt_estimated or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens

    @staticmethod
    def endpoint_identity(base_url: str) -> str:
        return sha256(base_url.rstrip("/").encode()).hexdigest()

    def matches_source(
        self, model_name: str, endpoint_id: str, *, legacy_model: str
    ) -> bool:
        return (self.model_name or legacy_model) == model_name and (
            self.endpoint_id is None or self.endpoint_id == endpoint_id
        )

    def with_request_details(
        self,
        *,
        model_name: str | None,
        endpoint_id: str | None,
        image_tokens: int,
        system_prompt_tokens: int,
    ) -> ProviderContextUsage:
        return self.model_copy(
            update={
                "model_name": model_name,
                "endpoint_id": endpoint_id,
                "image_tokens": image_tokens,
                "image_tokens_estimated": image_tokens > 0,
                "system_prompt_tokens": system_prompt_tokens,
                "system_prompt_tokens_estimated": True,
            }
        )

    def total_tokens(self, count_tokens: Callable[[str], int]) -> int:
        """Use provider totals when available, otherwise count this request's deltas."""
        return self.prompt_tokens + self.output_tokens(count_tokens)

    def output_tokens(self, count_tokens: Callable[[str], int]) -> int:
        if self.completion_tokens is not None:
            return self.completion_tokens
        content = self.completion_estimate if self.is_final else None
        if content is None:
            content = count_tokens(self.streamed_content)
        return content + count_tokens(self.streamed_reasoning)

    def append_content(self, token: str) -> None:
        self.streamed_content += token

    def append_reasoning(self, token: str) -> None:
        self.streamed_reasoning += token

    def with_stream_from(self, previous: ProviderContextUsage) -> ProviderContextUsage:
        return self.model_copy(
            update={
                "streamed_content": previous.streamed_content,
                "streamed_reasoning": self.streamed_reasoning
                or previous.streamed_reasoning,
            },
            deep=True,
        )

    def with_provider_totals(
        self,
        prompt: int | None,
        completion: int | None,
        *,
        cached_tokens: int | None = None,
        image_tokens: int | None = None,
        system_prompt_tokens: int | None = None,
    ) -> ProviderContextUsage:
        input_tokens = self.prompt_tokens if prompt is None else prompt
        cached_tokens, _ = _prompt_detail(cached_tokens, None, input_tokens)
        image_tokens, image_estimated = _prompt_detail(
            image_tokens, self.image_tokens, input_tokens
        )
        system_prompt_tokens, system_estimated = _prompt_detail(
            system_prompt_tokens, self.system_prompt_tokens, input_tokens
        )
        return self.model_copy(
            update={
                "prompt_tokens": input_tokens,
                "prompt_estimated": prompt is None,
                "completion_tokens": completion,
                "cached_tokens": cached_tokens,
                "image_tokens": image_tokens,
                "image_tokens_estimated": image_estimated
                and self.image_tokens_estimated,
                "system_prompt_tokens": system_prompt_tokens,
                "system_prompt_tokens_estimated": system_estimated
                and self.system_prompt_tokens_estimated,
                "is_final": True,
            }
        )

    def as_preflight_estimate(
        self, prompt_tokens: int | None = None
    ) -> ProviderContextUsage:
        """Return a non-final preflight estimate without freezing skill closure totals."""
        return self.model_copy(
            update={
                "prompt_tokens": (
                    self.prompt_tokens if prompt_tokens is None else prompt_tokens
                ),
                "closure_tokens_ready": False,
            }
        )
