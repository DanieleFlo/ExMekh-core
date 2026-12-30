"""Application threshold policy; node runtimes own safe execution and replacement."""

from __future__ import annotations

from exmekh_lib.config.history_compaction import HISTORY_COMPACTION
from exmekh_lib.core.models.assistant_message import AssistantMessage
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.request_budget import RequestBudget

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.models import ProviderContextUsage
from exmekh_agent.exmekh_bridge.providers.context_usage import count_text_tokens
from exmekh_agent.exmekh_bridge.providers.provider_context import (
    ContextTrackingProvider,
)


def _tool_reserve(request: ProviderRequest, budget: RequestBudget) -> int:
    """Allow a burst of writes within a quarter of the active context."""
    base = budget.capacity - budget.prompt_limit
    ceiling = budget.capacity // 4
    longest = 0
    for message in reversed(request.get_messages()):
        if message.get_role_name() == "user":
            break
        if not isinstance(message, AssistantMessage):
            continue
        calls = message.get_tool_calls()
        if not calls or all(
            call.get_name() == HISTORY_COMPACTION.tool_name for call in calls
        ):
            continue
        dump = message.message_dump()
        size = count_text_tokens(
            "".join(
                dump.get(field) or ""
                for field in ("content", "reasoning_content", "tool_calls")
            )
        )
        longest = max(longest, size)
        if base + 2 * longest >= ceiling:
            return ceiling
    return min(ceiling, base + 2 * longest) if longest else 0


class AutoCompactionPolicy:
    def __init__(self, tracker: ContextTrackingProvider) -> None:
        self._tracker = tracker
        self._compacted_messages: tuple[dict[str, str], ...] | None = None

    def _threshold_usage(self, request: ProviderRequest) -> ProviderContextUsage | None:
        budget = self._tracker.request_budget()
        if budget is None:
            return None
        usage = self._tracker.effective_context(request)
        used = usage.prompt_tokens
        if used * 100 >= budget.capacity * config.auto_compaction_threshold_percent:
            return usage
        # The reserve is a soft trigger. A small prompt cannot reach it and
        # must not pay to tokenize its history. The hard budget stays unchanged.
        remaining = budget.capacity - used
        if remaining <= budget.capacity // 4 and remaining <= _tool_reserve(
            request, budget
        ):
            return usage
        return None

    def before_inference(self, request: ProviderRequest) -> bool:
        usage = self._threshold_usage(request)
        if usage is None:
            self._compacted_messages = None
            return False
        if self._snapshot(request) == self._compacted_messages:
            return False
        self._tracker.publish_context(request, usage)
        return True

    def after_compaction(self, request: ProviderRequest) -> None:
        # Compare content so equivalent restored message objects do not rearm the
        # policy, while edits to existing messages still trigger compaction.
        self._compacted_messages = (
            self._snapshot(request)
            if self._threshold_usage(request) is not None
            else None
        )

    @staticmethod
    def _snapshot(request: ProviderRequest) -> tuple[dict[str, str], ...]:
        return tuple(message.message_dump() for message in request.get_messages())
