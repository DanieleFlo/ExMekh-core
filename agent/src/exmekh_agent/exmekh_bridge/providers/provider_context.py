"""Observe model request boundaries and preserve provider token totals."""

from __future__ import annotations

import json
from collections.abc import Callable

from exmekh_lib.core.models.native_suite import NativeSuiteClient
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.structured_provider_request import StructuredProviderRequest
from exmekh_lib.core.models.structured_provider_response import (
    StructuredProviderResponse,
)
from exmekh_lib.core.models.tools import Tools
from exmekh_lib.core.providers.openai_chat_completion_tool_mapper import (
    OpenAIChatCompletionToolMapper,
)
from exmekh_lib.core.providers.openai_json_schema_mapper import OpenAIJSONSchemaMapper
from exmekh_lib.core.providers.openai_response_tool_mapper import (
    OpenAIResponseToolMapper,
)
from exmekh_lib.interfaces.provider import Provider
from exmekh_lib.utils.json import serialize_json
from pydantic import BaseModel

from exmekh_agent.exmekh_bridge.models import ProviderContextUsage
from exmekh_agent.exmekh_bridge.providers.context_usage import (
    count_message_dict_tokens,
    count_text_tokens,
)
from exmekh_agent.exmekh_bridge.providers.ds4_context import Ds4ContextEstimator


class ContextTrackingProvider(Provider):
    """Wrap the typed provider without changing its requests or event handlers."""

    def __init__(
        self,
        provider: Provider,
        *,
        on_context: Callable[[ProviderContextUsage], None] | None,
        context_id: str | None,
        ds4_qwen: bool,
        thinking: bool,
        api_type: str = "responses",
        on_request: Callable[[], None] | None = None,
        agentic_only: bool = False,
    ) -> None:
        super().__init__(provider.get_tokenizer())
        self._provider = provider
        self._on_context = on_context
        self._on_request = on_request
        self._context_id = context_id
        self._agentic_only = agentic_only
        self._tool_mapper = (
            OpenAIResponseToolMapper
            if api_type == "responses"
            else OpenAIChatCompletionToolMapper
        )
        self._ds4_context = Ds4ContextEstimator(thinking=thinking) if ds4_qwen else None
        self._scope_estimators: dict[str, Ds4ContextEstimator] = {}
        self._last_totals: dict[str, int] = {}

    def get_tools_text(self, tools: Tools | None) -> str:
        return self._provider.get_tools_text(tools)

    def native_suite(self) -> NativeSuiteClient:
        return self._provider.native_suite()

    def invalidate_context(self, context_id: str | None) -> None:
        self._last_totals.pop(context_id or "", None)
        self._scope_estimators.pop(context_id or "", None)
        if self._ds4_context is not None and context_id == self._context_id:
            self._ds4_context = Ds4ContextEstimator(thinking=self._ds4_context.thinking)

    def restore_context_usage(
        self, context_id: str, usage: ProviderContextUsage
    ) -> None:
        if usage.authoritative_total is not None:
            self._last_totals[context_id] = usage.authoritative_total

    @staticmethod
    def _agentic(request: ProviderRequest) -> dict:
        return (request.get_extra() or {}).get("agentic") or {}

    def last_context_total(self, request: ProviderRequest) -> int:
        agentic = self._agentic(request)
        # Closing a skill rewinds the server context to the skill-opening prefix;
        # the inner skill's final total no longer describes the returned request.
        if agentic.get("operation") == "return":
            return 0
        return self._last_totals.get(agentic.get("agent_context_id") or "", 0)

    def effective_context(self, request: ProviderRequest) -> ProviderContextUsage:
        """Return the higher of the prompt estimate and last authoritative total."""
        usage = self.estimate_context(request)
        used_tokens = max(usage.prompt_tokens, self.last_context_total(request))
        return usage.as_preflight_estimate(used_tokens)

    def publish_context(
        self, request: ProviderRequest, usage: ProviderContextUsage
    ) -> None:
        """Publish an observed preflight context estimate for the tracked scope."""
        if self._on_context is not None and self._observes(request):
            self._on_context(usage.as_preflight_estimate())

    def _remember_totals(
        self,
        request: ProviderRequest,
        response: ProviderResponse | StructuredProviderResponse,
    ) -> None:
        agentic = self._agentic(request)
        if not agentic:
            return
        context_id = agentic.get("agent_context_id") or ""
        if agentic.get("operation") == "return":
            self._last_totals.pop(context_id, None)
        usage = response.usage
        if usage is not None and usage.prompt_tokens is not None:
            self._last_totals[context_id] = (
                usage.prompt_tokens + (usage.completion_tokens or 0)
            )

    def set_request_observer(self, observer: Callable[[], None] | None) -> None:
        """Observe owned requests without exposing the provider's callback storage."""
        self._on_request = observer

    def estimate_context(self, request: ProviderRequest) -> ProviderContextUsage:
        """Estimate a node's next prompt without notifying UI or admitting inference."""
        return self._estimate_request(request, self._agentic(request))

    def count_request_tokens(self, request: ProviderRequest) -> int:
        """Use the same complete prompt estimate for admission and observation."""
        return self.estimate_context(request).prompt_tokens

    @staticmethod
    def _thinking_override(request: ProviderRequest) -> bool | None:
        effort = request.get_reasoning_effort_override()
        return None if effort is None else effort != "none"

    def _observes(self, request: ProviderRequest) -> bool:
        agentic = self._agentic(request)
        return not agentic or agentic.get("agent_context_id") == self._context_id

    def _begin_request(self, request: ProviderRequest) -> ProviderContextUsage | None:
        agentic = self._agentic(request)
        # Stateless thinking summaries have no agentic scope and are not chat context.
        if self._agentic_only and not agentic:
            return None
        observes = self._observes(request)
        if observes and self._on_request:
            self._on_request()
        if self._ds4_context is None and (not observes or self._on_context is None):
            return None
        context = self._estimate_request(request, agentic)
        if observes and self._on_context:
            self._on_context(context)
        return context

    def _record_response(
        self,
        context: ProviderContextUsage | None,
        request: ProviderRequest,
        response: ProviderResponse | StructuredProviderResponse,
    ) -> None:
        if context is None:
            return
        usage = response.usage
        has_prompt_usage = usage is not None and usage.prompt_tokens is not None
        prompt_tokens = (
            usage.prompt_tokens if has_prompt_usage else context.prompt_tokens
        )
        completion_tokens = usage.completion_tokens if has_prompt_usage else None
        agentic = self._agentic(request)
        estimator = self._estimator(agentic)
        if estimator:
            estimator.record_response(
                response,
                agentic,
                messages=[message.message_dump() for message in request.get_messages()],
                schemas=self._tool_schemas(request),
                thinking=self._thinking_override(request),
            )
        final_context = context.with_provider_totals(prompt_tokens, completion_tokens)
        if completion_tokens is None:
            # Recount the complete response, including tool arguments not streamed by
            # the library. Provider totals, when present, remain authoritative.
            final_context.completion_estimate = count_message_dict_tokens(
                response.message_dump()
            )
            if response.thinking and response.thinking.thoughts:
                final_context.streamed_reasoning = response.thinking.thoughts
        if self._observes(request) and self._on_context:
            self._on_context(final_context)

    def call(self, request: ProviderRequest) -> ProviderResponse:
        context = self._begin_request(request)
        response = self._provider.call(request)
        self._remember_totals(request, response)
        self._record_response(context, request, response)
        return response

    def _estimate_request(
        self, request: ProviderRequest, agentic: dict
    ) -> ProviderContextUsage:
        messages = [message.message_dump() for message in request.get_messages()]
        schemas = self._tool_schemas(request)
        estimator = self._estimator(agentic)
        response_schema = (
            OpenAIJSONSchemaMapper.map(
                request.get_response_model(), strict=request.get_strict()
            )["schema"]
            if isinstance(request, StructuredProviderRequest)
            else None
        )
        if estimator:
            return estimator.estimate_request(
                messages,
                schemas,
                agentic,
                response_schema=response_schema,
                thinking=self._thinking_override(request),
            )
        prompt_tokens = sum(count_message_dict_tokens(message) for message in messages)
        prompt_tokens += count_text_tokens(json.dumps(schemas, ensure_ascii=False))
        if response_schema is not None:
            prompt_tokens += count_text_tokens(serialize_json(response_schema))
        return ProviderContextUsage(
            prompt_tokens=prompt_tokens, return_call_id=agentic.get("skill_call_id")
        )

    def _tool_schemas(self, request: ProviderRequest) -> list[dict]:
        tools = request.get_tools()
        if tools and (
            self._ds4_context is not None or request.get_tool_choice() != "none"
        ):
            return self._tool_mapper.map_tools(tools)
        return []

    def _estimator(self, agentic: dict) -> Ds4ContextEstimator | None:
        if self._ds4_context is None:
            return None
        context_id = agentic.get("agent_context_id") or ""
        if not agentic or context_id == self._context_id:
            return self._ds4_context
        if context_id not in self._scope_estimators:
            self._scope_estimators[context_id] = Ds4ContextEstimator(
                thinking=self._ds4_context.thinking
            )
        return self._scope_estimators[context_id]

    def call_structured[ResponseModel: BaseModel](
        self, request: StructuredProviderRequest[ResponseModel]
    ) -> StructuredProviderResponse[ResponseModel]:
        context = self._begin_request(request)
        response = self._provider.call_structured(request)
        self._remember_totals(request, response)
        self._record_response(context, request, response)
        return response
