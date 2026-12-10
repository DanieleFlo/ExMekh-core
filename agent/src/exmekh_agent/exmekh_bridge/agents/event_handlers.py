"""Streaming event handlers for quick chat and deep-agent turns."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable, Sequence
from typing import Any

from exmekh_lib.core.agents.deep_agent import (
    DeepAgentCompactionProgressEvent,
    DeepAgentEvent,
    DeepAgentExecutionEvent,
    DeepAgentHistoryCompactionEvent,
    DeepAgentStreamEvent,
)
from exmekh_lib.core.models.provider_stream_event import (
    ProviderStreamEventType,
)
from exmekh_lib.interfaces.event_handler import (
    DeepAgentEventHandler,
)

from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.exmekh_bridge.agents.skill_tracker import ExecutionScopeTracker
from exmekh_agent.exmekh_bridge.agents.steering import TurnSteering
from exmekh_agent.exmekh_bridge.agents.sub_agents import SubAgentEventRouter
from exmekh_agent.exmekh_bridge.models import (
    SkillNode,
    TerminalStatus,
    ToolEvent,
)
from exmekh_agent.utils.execution_clock import execution_timestamp

logger = logging.getLogger(__name__)


def scoped_stream_callback(
    callback: Callable[..., None],
) -> Callable[[str, str, int], None]:
    """Adapt legacy one-argument observers before calling them, never by retrying.

    A TypeError raised inside an observer is a real failure and must propagate.
    Callables without an inspectable signature follow the scoped callback API.
    """
    try:
        signature = inspect.signature(callback)
    except (TypeError, ValueError):
        return callback
    try:
        signature.bind("", "/", 0)
    except TypeError:
        signature.bind("")
        return lambda content, _path, _depth: callback(content)
    return callback


# Keep the existing reasoning callback API for other stream observers.
scoped_reasoning_callback = scoped_stream_callback


def publish_raw_history(
    callback: Callable[[list[dict[str, Any]], list[dict[str, Any]]], None],
    history: list[dict[str, Any]],
    tree: list[dict[str, Any]],
) -> None:
    """An optional history observer must not interrupt a response or tool execution."""
    try:
        callback(history, tree)
    except Exception as error:  # noqa: BLE001 - observers are best-effort
        logger.warning(
            app_text("errors_agents.event_handlers.unable_to_publish_raw_history_s"),
            error,
        )


class DeepAgentTurnEventHandler(DeepAgentEventHandler):
    """Track root agent streaming, tools, and skill progress for one turn."""

    def __init__(
        self,
        event_router: SubAgentEventRouter,
        on_token: Callable[..., None],
        on_reasoning: Callable[..., None],
        on_tool_event: Callable[[ToolEvent], None],
        on_skill_event: Callable[[SkillNode, str], None] | None,
        on_raw_history: Callable[[list[dict[str, Any]], list[dict[str, Any]]], None]
        | None,
        steering: TurnSteering | None = None,
        on_steering_added: Callable[[], None] | None = None,
        on_compaction: Callable[[DeepAgentHistoryCompactionEvent], None] | None = None,
        on_compaction_progress: Callable[[DeepAgentCompactionProgressEvent], None]
        | None = None,
    ) -> None:
        self.event_router = event_router
        self.on_token = scoped_stream_callback(on_token)
        self.on_reasoning = scoped_stream_callback(on_reasoning)
        self.on_raw_history = on_raw_history
        self.steering = steering
        self.on_steering_added = on_steering_added
        self.on_compaction = on_compaction
        self.on_compaction_progress = on_compaction_progress
        self._preceding_tool: tuple[str, str] | None = None
        self._tracker = ExecutionScopeTracker(
            on_tool_event=on_tool_event,
            on_skill_event=on_skill_event,
            clock=lambda: execution_timestamp(),
        )

    def restore_active_skills(self, active_chain: Sequence[SkillNode]) -> None:
        """Seed active skill scopes when resuming inside an already opened skill."""
        self._tracker.restore_active_skills(active_chain)

    def handle(self, event: DeepAgentEvent) -> None:
        if isinstance(event, DeepAgentCompactionProgressEvent):
            if not self.event_router.route(event) and self.on_compaction_progress:
                self._tracker.sync_scope(event.skill_path, event.depth)
                self.on_compaction_progress(event)
            return
        if isinstance(event, DeepAgentHistoryCompactionEvent):
            if self.on_compaction:
                self.on_compaction(event)
            self.event_router.route(event)
            return
        if self.event_router.route(event):
            return
        if isinstance(event, DeepAgentStreamEvent):
            self._tracker.sync_scope(event.skill_path, event.depth)
            self._handle_stream_event(event)
        elif isinstance(event, DeepAgentExecutionEvent):
            self._handle_execution_event(event)

    def _handle_stream_event(self, event: DeepAgentStreamEvent) -> None:
        provider_event = event.provider_event
        if provider_event.type == ProviderStreamEventType.STEERING_ADDED:
            self._record_steering_insertion(event)
            return

        # A new inference separates its answer from the preceding tool batch.
        self.begin_request()
        if (
            provider_event.type == ProviderStreamEventType.REASONING
            and provider_event.content
        ):
            self.on_reasoning(provider_event.content, event.skill_path, event.depth)
        elif (
            provider_event.type == ProviderStreamEventType.RESPONSE
            and provider_event.content
        ):
            self.on_token(provider_event.content, event.skill_path, event.depth)

    def _record_steering_insertion(self, event: DeepAgentStreamEvent) -> None:
        if self.steering is None:
            return
        call_id, tool_name = self._preceding_tool or (None, None)
        confirmed = self.steering.record_added(
            event.provider_event.message,
            after_tool_call_id=call_id,
            tool_name=tool_name,
            skill_path=event.skill_path,
        )
        if confirmed and self.on_steering_added:
            self.on_steering_added()

    def begin_request(self) -> None:
        """Clear the tool boundary even when the provider emits no stream tokens."""
        self._preceding_tool = None

    def _handle_execution_event(self, event: DeepAgentExecutionEvent) -> None:
        if self.on_raw_history and event.history:
            publish_raw_history(
                self.on_raw_history, list(event.history), list(event.history_tree)
            )

        tool_event = self.event_router.observe_tool(event, now=execution_timestamp())
        if tool_event.event_type == "tool_end":
            self._preceding_tool = (event.tool_call_id, tool_event.tool_name)
        self._tracker.record_execution(tool_event)

    def finish(self, status: TerminalStatus = "completed") -> None:
        self._tracker.finish(status)
