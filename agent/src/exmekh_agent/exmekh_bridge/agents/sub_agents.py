"""Observe child node calls independently of the root conversation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal
from uuid import uuid4

from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.core.agents.deep_agent import (
    DeepAgentCompactionProgressEvent,
    DeepAgentEvent,
    DeepAgentExecutionEvent,
    DeepAgentHistoryCompactionEvent,
    DeepAgentStreamEvent,
)
from exmekh_lib.core.agents.node import Node
from exmekh_lib.core.models.provider_stream_event import ProviderStreamEventType
from exmekh_lib.interfaces.message import Message

from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.exmekh_bridge.agents.skill_tracker import ExecutionScopeTracker
from exmekh_agent.exmekh_bridge.history.compaction import (
    HistoryArchive,
    ModelContextCheckpoint,
    latest_model_context,
)
from exmekh_agent.exmekh_bridge.history.conversation_search import search_conversation
from exmekh_agent.exmekh_bridge.history.converter import (
    exmekh_message_to_raw_dict,
    restore_node_history,
    serialize_skill_execution,
)
from exmekh_agent.exmekh_bridge.history.recorded_history import RecordedHistory
from exmekh_agent.exmekh_bridge.models import (
    SkillNode,
    SubAgentConversation,
    ToolEvent,
)
from exmekh_agent.exmekh_bridge.models.inference_timing import (
    InferenceTiming,
    TimingObserver,
)
from exmekh_agent.exmekh_bridge.tools.tool_events import tool_event_from_execution
from exmekh_agent.exmekh_bridge.tools.tool_feedback import ToolFeedback
from exmekh_agent.utils.execution_clock import execution_timestamp


@dataclass(frozen=True, slots=True)
class SubAgentEvent:
    action: Literal[
        "started",
        "token",
        "reasoning",
        "tool",
        "skill",
        "compaction",
        "timing",
        "completed",
        "error",
        "history",
    ]
    id: str
    path: str
    persistent_history: bool
    user_message: str = ""
    response: str = ""
    raw_history: list[dict[str, Any]] = field(default_factory=list)
    skill_history_tree: list[dict[str, Any]] = field(default_factory=list)
    token: str = ""
    skill_path: str = "/"
    depth: int = 0
    tool_event: ToolEvent | None = None
    skill_node: SkillNode | None = None
    skill_action: str = "opened"
    model_context: ModelContextCheckpoint | None = None
    compaction_progress: DeepAgentCompactionProgressEvent | None = None
    delegation_id: str | None = None
    timestamp: float = field(default_factory=execution_timestamp)
    timing: InferenceTiming | None = None

    @property
    def changes_status(self) -> bool:
        return self.action in {"started", "completed", "error"}


@dataclass(frozen=True, slots=True)
class _Delegation:
    call_id: str
    id: str


class SubAgentEventRouter:
    """Route a shared DeepAgent stream to the child currently running."""

    def __init__(
        self,
        on_event: Callable[[SubAgentEvent], None] | None,
        *,
        feedback: ToolFeedback | None = None,
        on_root_timing: TimingObserver | None = None,
    ) -> None:
        self._on_event = on_event
        self._on_root_timing = on_root_timing
        self._feedback = feedback
        self._active_nodes: list[ObservedNode] = []
        self._delegations: dict[ObservedNode | None, _Delegation] = {}

    @property
    def _active_node(self) -> ObservedNode | None:
        return self._active_nodes[-1] if self._active_nodes else None

    def observe_tool(
        self, event: DeepAgentExecutionEvent, *, now: float | None = None
    ) -> ToolEvent:
        tool = tool_event_from_execution(event, now=now)
        if event.tool_name == RUNTIME.sub_agent_tool_name:
            scope = self._active_node
            delegation = self._delegations.get(scope)
            if event.is_tool_running and (
                delegation is None or delegation.call_id != event.tool_call_id
            ):
                delegation = _Delegation(event.tool_call_id, str(uuid4()))
                self._delegations[scope] = delegation
            if delegation and delegation.call_id == event.tool_call_id:
                tool.delegation_id = delegation.id
                if not event.is_tool_running:
                    del self._delegations[scope]
        return tool

    def enter(self, node: ObservedNode) -> str | None:
        delegation = self._delegations.get(self._active_node)
        self._active_nodes.append(node)
        return delegation.id if delegation else None

    def leave(self, node: ObservedNode) -> None:
        if not self._active_nodes or self._active_nodes[-1] is not node:
            raise RuntimeError(
                app_text(
                    "errors_agents.sub_agents.sub_agent_call_stack_is_out_of_order"
                )
            )
        self._active_nodes.pop()
        self._delegations.pop(node, None)

    def publish(self, event: SubAgentEvent) -> None:
        if self._feedback is not None and event.tool_event is not None:
            self._feedback.publish(
                event.tool_event,
                lambda tool: self._notify(replace(event, tool_event=tool)),
            )
        else:
            self._notify(event)

    def _notify(self, event: SubAgentEvent) -> None:
        if self._on_event:
            self._on_event(event)

    def observe_timing(self, timing: InferenceTiming | None) -> None:
        node = self._active_node
        if node is not None:
            node.publish_timing(timing)
        elif self._on_root_timing is not None:
            self._on_root_timing(timing)

    def route(self, event: DeepAgentEvent) -> bool:
        if not self._active_nodes:
            return False
        self._active_nodes[-1].forward_stream_event(event)
        return True


class ObservedNode(Node):
    """Emit a stable identity for each persistent child, or one per fresh call."""

    def __init__(
        self,
        *,
        path: str,
        event_router: SubAgentEventRouter,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.path = path
        self._event_router = event_router
        self._conversation_id = str(uuid4())
        self._active_conversation_id: str | None = None
        self._archive = HistoryArchive()
        self._tracker: ExecutionScopeTracker | None = None

    def bind_conversation_search(self) -> None:
        # A restore or a new non-persistent run can replace the archive.
        self.set_conversation_search(
            lambda messages, query, start, limit: search_conversation(
                self._archive, messages, query, start, limit
            )
        )

    def restore_conversation(
        self,
        previous: SubAgentConversation,
        prior_exmekh: list[Message[Any]],
    ) -> None:
        if not self.persistent_history:
            return
        self._conversation_id = previous.id
        self._archive = HistoryArchive(latest_model_context(previous.message_history()))
        self._archive.begin_turn([exmekh_message_to_raw_dict(m) for m in prior_exmekh])
        if prior_exmekh:
            restore_node_history(
                self, previous.message_history(), prior_exmekh=prior_exmekh
            )

    def _shared_event_fields(self) -> dict[str, Any]:
        return {
            "id": self._active_conversation_id,
            "path": self.path,
            "persistent_history": self.persistent_history,
        }

    def _snapshot_history(
        self,
        raw_history: list[dict[str, Any]],
        skill_tree: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        expanded_history = self._archive.update(raw_history)
        expanded_tree = self._archive.expand_tree(skill_tree)
        return RecordedHistory(expanded_history, expanded_tree).restored_snapshot({})

    def _create_tracker(self) -> ExecutionScopeTracker:
        shared = self._shared_event_fields()

        def publish_tool(tool_event: ToolEvent) -> None:
            self._event_router.publish(
                SubAgentEvent(
                    action="tool",
                    tool_event=tool_event.model_copy(deep=True),
                    **shared,
                )
            )

        def publish_skill(node: SkillNode, action: str) -> None:
            self._event_router.publish(
                SubAgentEvent(
                    action="skill",
                    skill_node=node.model_copy(deep=True),
                    skill_action=action,
                    **shared,
                )
            )

        return ExecutionScopeTracker(
            on_tool_event=publish_tool,
            on_skill_event=publish_skill,
            clock=execution_timestamp,
        )

    def publish_timing(self, timing: InferenceTiming | None) -> None:
        self._event_router.publish(
            SubAgentEvent(action="timing", timing=timing, **self._shared_event_fields())
        )

    def forward_stream_event(self, event: DeepAgentEvent) -> None:
        tracker = self._tracker
        if self._active_conversation_id is None or tracker is None:
            return
        shared = self._shared_event_fields()
        if isinstance(event, DeepAgentHistoryCompactionEvent):
            self._archive.record_applied(event)
            raw_history, skill_tree = self._snapshot_history(
                list(event.history), list(event.history_tree)
            )
            self._event_router.publish(
                SubAgentEvent(
                    action="history",
                    raw_history=raw_history,
                    skill_history_tree=skill_tree,
                    model_context=self._archive.checkpoint(),
                    **shared,
                )
            )
            return

        if isinstance(event, DeepAgentCompactionProgressEvent):
            tracker.sync_scope(event.skill_path, event.depth)
            self._archive.observe_compaction_progress(event)
            self._event_router.publish(
                SubAgentEvent(
                    action="compaction",
                    compaction_progress=event,
                    **shared,
                )
            )
            return

        if isinstance(event, DeepAgentStreamEvent):
            tracker.sync_scope(event.skill_path, event.depth)
            provider_event = event.provider_event
            if (
                provider_event.type == ProviderStreamEventType.RESPONSE
                and provider_event.content
            ):
                self._event_router.publish(
                    SubAgentEvent(
                        action="token",
                        token=provider_event.content,
                        skill_path=event.skill_path,
                        depth=event.depth,
                        **shared,
                    )
                )
            elif (
                provider_event.type == ProviderStreamEventType.REASONING
                and provider_event.content
            ):
                self._event_router.publish(
                    SubAgentEvent(
                        action="reasoning",
                        token=provider_event.content,
                        skill_path=event.skill_path,
                        depth=event.depth,
                        **shared,
                    )
                )
            return

        if isinstance(event, DeepAgentExecutionEvent):
            if event.history or event.history_tree:
                raw_history, skill_tree = self._snapshot_history(
                    list(event.history), list(event.history_tree)
                )
                self._event_router.publish(
                    SubAgentEvent(
                        action="history",
                        raw_history=raw_history,
                        skill_history_tree=skill_tree,
                        model_context=self._archive.checkpoint(),
                        **shared,
                    )
                )
            tracker.record_execution(self._event_router.observe_tool(event))

    def run(self, user_message: str) -> Any:
        if not self.persistent_history:
            self._archive = HistoryArchive()
        self._archive.begin_turn()
        conversation_id = (
            self._conversation_id if self.persistent_history else str(uuid4())
        )
        self._active_conversation_id = conversation_id
        tracker = self._create_tracker()
        self._tracker = tracker
        delegation_id = self._event_router.enter(self)
        try:
            self._event_router.publish(
                SubAgentEvent(
                    action="started",
                    id=conversation_id,
                    path=self.path,
                    persistent_history=self.persistent_history,
                    user_message=user_message,
                    delegation_id=delegation_id,
                )
            )
            response = super().run(user_message)
            tracker.finish("completed")
            raw_executions = getattr(response, "skill_executions", None)
            serialized_tree = (
                [serialize_skill_execution(s) for s in raw_executions]
                if isinstance(raw_executions, (list, tuple))
                else []
            )
            raw_history, skill_tree = self._snapshot_history(
                list(response.history), serialized_tree
            )
            self._event_router.publish(
                SubAgentEvent(
                    action="completed",
                    id=conversation_id,
                    path=self.path,
                    persistent_history=self.persistent_history,
                    response=str(response.get_message() or ""),
                    raw_history=raw_history,
                    skill_history_tree=skill_tree,
                    model_context=self._archive.checkpoint(),
                    delegation_id=delegation_id,
                )
            )
            return response
        except BaseException:
            tracker.finish("error")
            self._event_router.publish(
                SubAgentEvent(
                    action="error",
                    id=conversation_id,
                    path=self.path,
                    persistent_history=self.persistent_history,
                    delegation_id=delegation_id,
                )
            )
            raise
        finally:
            self._tracker = None
            self._event_router.leave(self)
            self._active_conversation_id = None
