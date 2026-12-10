"""Shared skill and tool invocation lifecycle tracker for root and sub-agent nodes."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from exmekh_agent.exmekh_bridge.models import (
    SkillNode,
    TerminalStatus,
    ToolEvent,
    ToolInvocationKey,
)
from exmekh_agent.utils.execution_clock import execution_timestamp


class ExecutionScopeTracker:
    """Track nested skill scopes and active tool invocations for one node run."""

    def __init__(
        self,
        on_tool_event: Callable[[ToolEvent], None],
        on_skill_event: Callable[[SkillNode, str], None] | None,
        *,
        clock: Callable[[], float] = execution_timestamp,
    ) -> None:
        self._on_tool_event = on_tool_event
        self._on_skill_event = on_skill_event
        self._clock = clock
        self._skill_stack: list[SkillNode] = []
        self._active_tools: dict[ToolInvocationKey, ToolEvent] = {}

    def restore_active_skills(self, active_chain: Sequence[SkillNode]) -> None:
        """Seed active skill frames so resumed events attach to existing SkillNodes."""
        self._skill_stack.clear()
        if not active_chain:
            return
        root = active_chain[0].model_copy(deep=True)
        self._skill_stack.append(root)
        for node in active_chain[1:]:
            descendant = root.find_invocation(node.path, node.opening_tool_call_id)
            if descendant is None:
                descendant = node.model_copy(deep=True)
                self._skill_stack[-1].attach_descendant(descendant)
            self._skill_stack.append(descendant)

    def sync_scope(self, skill_path: str, depth: int) -> None:
        """Align the active skill stack with the event's path and depth."""
        while self._skill_stack and not (
            skill_path == self._skill_stack[-1].path
            or skill_path.startswith(f"{self._skill_stack[-1].path}/")
        ):
            self._finalize_skill(self._skill_stack.pop())

        if not skill_path or skill_path == "/" or depth <= 0:
            return
        if self._skill_stack and self._skill_stack[-1].path == skill_path:
            return

        parent_path, _, skill_name = skill_path.rstrip("/").rpartition("/")
        opening_tool = next(
            (
                tool
                for tool in reversed(self._active_tools.values())
                if tool.tool_name == skill_name
                and tool.skill_path == (parent_path or "/")
            ),
            None,
        )

        node = SkillNode(
            name=skill_name,
            path=skill_path,
            depth=depth,
            status="active",
            start_time=opening_tool.timestamp if opening_tool else self._clock(),
            is_collapsed=False,
            opening_tool_call_id=opening_tool.tool_call_id if opening_tool else None,
        )
        if self._skill_stack and depth > self._skill_stack[-1].depth:
            self._skill_stack[-1].attach_descendant(node)
        self._skill_stack.append(node)

        if self._on_skill_event:
            self._on_skill_event(node, "opened")
            if len(self._skill_stack) > 1:
                self._notify_skill_updated()

    def record_execution(self, tool_event: ToolEvent) -> None:
        """Correlate tool_start and tool_end updates inside the current skill scope."""
        self.sync_scope(tool_event.skill_path, tool_event.depth)
        key = tool_event.invocation_key
        if tool_event.event_type == "tool_start" and tool_event.tool_call_id:
            recorded = self._active_tools.setdefault(key, tool_event)
            if recorded is not tool_event:
                recorded.merge_update(tool_event)
            tool_event = recorded
        elif tool_event.event_type == "tool_end":
            current_skill = self._skill_stack[-1] if self._skill_stack else None
            if (
                current_skill is not None
                and tool_event.tool_call_id
                and current_skill.opening_tool_call_id == tool_event.tool_call_id
                and current_skill.name == tool_event.tool_name
            ):
                started = self._pop_opening_tool(current_skill)
                if started is None:
                    self._on_tool_event(tool_event)
                    return
            else:
                started = self._active_tools.pop(key, None)
            if started is not None:
                started.merge_update(tool_event)
                tool_event = started
        self._publish_tool_event(tool_event)

    def finish(self, status: TerminalStatus = "completed") -> None:
        """Finalize every open skill and lingering tool invocation."""
        now = self._clock()
        while self._skill_stack:
            self._finalize_skill(self._skill_stack.pop(), status, now=now)
        for event in self._active_tools.values():
            event.finalize_timing(status, now=now)
            self._on_tool_event(event)
        self._active_tools.clear()

    def _finalize_skill(
        self,
        node: SkillNode,
        status: TerminalStatus = "completed",
        *,
        now: float | None = None,
    ) -> None:
        now = self._clock() if now is None else now
        self._finalize_scope_tools(node, status, now=now)
        node.finalize_timing(status, now=now)
        node.is_collapsed = True
        if self._on_skill_event:
            self._on_skill_event(node, node.status)
            self._notify_skill_updated()
        if opening_tool := self._pop_opening_tool(node):
            opening_tool.finalize_timing(status, now=now)
            self._publish_tool_event(opening_tool)

    def _publish_tool_event(self, event: ToolEvent) -> None:
        self._on_tool_event(event)
        owner = next(
            (
                node
                for node in reversed(self._skill_stack)
                if node.path == event.skill_path
            ),
            None,
        )
        if owner is not None:
            owner.add_tool_event(event)
            self._notify_skill_updated()

    def _notify_skill_updated(self) -> None:
        if self._on_skill_event and self._skill_stack:
            self._on_skill_event(self._skill_stack[0], "updated")

    def _pop_opening_tool(self, node: SkillNode) -> ToolEvent | None:
        if not node.opening_tool_call_id:
            return None
        parent_path = node.path.rpartition("/")[0] or "/"
        key = (node.opening_tool_call_id, node.name, parent_path, node.depth - 1)
        return self._active_tools.pop(key, None)

    def _finalize_scope_tools(
        self, node: SkillNode, status: TerminalStatus, *, now: float
    ) -> None:
        if node.depth <= 0 or not node.path or node.path == "/":
            return
        prefix = f"{node.path}/"
        for tool in list(self._active_tools.values()):
            if tool.skill_path == node.path or tool.skill_path.startswith(prefix):
                del self._active_tools[tool.invocation_key]
                tool.finalize_timing(status, now=now)
                self._on_tool_event(tool)
