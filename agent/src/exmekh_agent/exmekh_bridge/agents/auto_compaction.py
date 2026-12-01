"""Application threshold policy; node runtimes own safe execution and replacement."""

from __future__ import annotations

from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.request_budget import RequestBudget

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.models import ProviderContextUsage
from exmekh_agent.exmekh_bridge.providers.provider_context import (
    ContextTrackingProvider,
)


class AutoCompactionPolicy:
    def __init__(
        self, tracker: ContextTrackingProvider, *, model: str, base_url: str
    ) -> None:
        self._tracker = tracker
        self._model = model
        self._base_url = base_url
        self._compacted_messages: tuple[dict[str, str], ...] | None = None

    def request_budget(self) -> RequestBudget | None:
        capacity = config.get_server_context_length(self._model, self._base_url)
        return (
            RequestBudget(capacity, self._tracker.count_request_tokens)
            if capacity is not None
            else None
        )

    def _threshold_usage(
        self, request: ProviderRequest
    ) -> ProviderContextUsage | None:
        capacity = config.get_server_context_length(self._model, self._base_url)
        if capacity is None:
            return None
        usage = self._tracker.effective_context(request)
        if (
            usage.prompt_tokens * 100
            < capacity * config.auto_compaction_threshold_percent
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
