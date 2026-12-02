"""Application threshold policy; node runtimes own safe execution and replacement."""

from __future__ import annotations

from exmekh_lib.core.models.provider_request import ProviderRequest

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.models import ProviderContextUsage
from exmekh_agent.exmekh_bridge.providers.provider_context import (
    ContextTrackingProvider,
)


class AutoCompactionPolicy:
    def __init__(self, tracker: ContextTrackingProvider) -> None:
        self._tracker = tracker
        self._compacted_messages: tuple[dict[str, str], ...] | None = None

    def _threshold_usage(self, request: ProviderRequest) -> ProviderContextUsage | None:
        budget = self._tracker.request_budget()
        if budget is None:
            return None
        usage = self._tracker.effective_context(request)
        if (
            usage.prompt_tokens * 100
            < budget.capacity * config.auto_compaction_threshold_percent
        ):
            return None
        return usage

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
