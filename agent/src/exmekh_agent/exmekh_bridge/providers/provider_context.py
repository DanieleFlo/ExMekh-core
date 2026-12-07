"""Observe model request boundaries and preserve provider token totals."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from hashlib import sha256

from exmekh_lib.core.models.native_suite import NativeSuiteClient
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.request_budget import RequestBudget
from exmekh_lib.core.models.structured_provider_request import StructuredProviderRequest
from exmekh_lib.core.models.structured_provider_response import (
    StructuredProviderResponse,
)
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.models.tools import Tools
from exmekh_lib.core.models.user_message import UserMessage
from exmekh_lib.core.providers.openai_chat_completion_tool_mapper import (
    OpenAIChatCompletionToolMapper,
)
from exmekh_lib.core.providers.openai_json_schema_mapper import OpenAIJSONSchemaMapper
from exmekh_lib.core.providers.openai_response_tool_mapper import (
    OpenAIResponseToolMapper,
)
from exmekh_lib.interfaces.message import Message
from exmekh_lib.interfaces.provider import Provider
from exmekh_lib.utils.json import serialize_json
from pydantic import BaseModel

from exmekh_agent.config import config
from exmekh_agent.config.execution import (
    is_thinking_enabled,
    normalize_reasoning_effort,
)
from exmekh_agent.config.provider import DEFAULT_QWEN_IMAGE_MAX_TOKENS
from exmekh_agent.exmekh_bridge.models import ProviderContextUsage
from exmekh_agent.exmekh_bridge.providers.context_usage import (
    count_message_dict_tokens,
    count_system_prompt_tokens,
    count_text_tokens,
)
from exmekh_agent.exmekh_bridge.providers.ds4_context import Ds4ContextEstimator
from exmekh_agent.exmekh_bridge.providers.vision_budget import estimated_user_content


def _history_fingerprint(messages: Iterable[Message]) -> str:
    """Identify the replayed conversation prefix of a saved token observation."""
    digest = sha256()
    for message in messages:
        if message.get_role_name() not in ("system", "developer"):
            snapshot = message.message_dump()
            if isinstance(message, ToolMessage):
                snapshot = {**snapshot, "tool_call_id": message.get_tool_call_id()}
            digest.update(serialize_json(snapshot).encode())
            digest.update(b"\0")
    return digest.hexdigest()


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
        usage_origin: str | None = None,
        request_capacity: Callable[[], int | None] | None = None,
        qwen_image_max_tokens: int = DEFAULT_QWEN_IMAGE_MAX_TOKENS,
        model_name: str | None = None,
        endpoint_id: str | None = None,
    ) -> None:
        super().__init__(provider.get_tokenizer())
        self._provider = provider
        self._on_context = on_context
        self._on_request = on_request
        self._context_id = context_id
        self._agentic_only = agentic_only
        self._usage_origin = usage_origin
        self._model_name = model_name
        self._endpoint_id = endpoint_id
        self._request_capacity = request_capacity
        self._qwen_image_max_tokens = qwen_image_max_tokens if ds4_qwen else None
        self._tool_mapper = (
            OpenAIResponseToolMapper
            if api_type == "responses"
            else OpenAIChatCompletionToolMapper
        )
        self._ds4_context = Ds4ContextEstimator(thinking=thinking) if ds4_qwen else None
        self._scope_estimators: dict[str, Ds4ContextEstimator] = {}
        self._last_totals: dict[str, int] = {}

    @classmethod
    def for_agent_turn(
        cls,
        provider: Provider,
        *,
        model: str,
        base_url: str,
        api_type: str,
        reasoning_effort: str,
        context_id: str,
        agent_mode: str,
        on_context: Callable[[ProviderContextUsage], None] | None,
    ) -> ContextTrackingProvider:
        ds4_qwen = config.uses_ds4_qwen_prompt(model, base_url)
        image_limit = config.get_qwen_image_max_tokens(model, base_url)
        effort = normalize_reasoning_effort(reasoning_effort)
        origin = sha256(
            serialize_json(
                (
                    "history-v2",
                    base_url.rstrip("/"),
                    model,
                    api_type,
                    effort,
                    ds4_qwen,
                    image_limit,
                    context_id,
                    agent_mode,
                )
            ).encode()
        ).hexdigest()
        return cls(
            provider,
            usage_origin=origin,
            model_name=model,
            endpoint_id=ProviderContextUsage.endpoint_identity(base_url),
            qwen_image_max_tokens=image_limit,
            request_capacity=lambda: config.get_server_context_length(model, base_url),
            on_context=on_context,
            context_id=context_id,
            agentic_only=True,
            ds4_qwen=ds4_qwen,
            thinking=is_thinking_enabled(effort),
            api_type=api_type,
        )

    def request_budget(self) -> RequestBudget | None:
        capacity = self._request_capacity() if self._request_capacity else None
        return (
            RequestBudget(capacity, self.count_request_tokens)
            if capacity is not None
            else None
        )

    def get_tools_text(self, tools: Tools | None) -> str:
        return self._provider.get_tools_text(tools)

    def generate_id(self) -> str:
        return self._provider.generate_id()

    def native_suite(self) -> NativeSuiteClient:
        return self._provider.native_suite()

    def invalidate_context(self, context_id: str | None) -> None:
        self._last_totals.pop(context_id or "", None)
        self._scope_estimators.pop(context_id or "", None)
        if self._ds4_context is not None and context_id == self._context_id:
            self._ds4_context = Ds4ContextEstimator(thinking=self._ds4_context.thinking)

    def restore_context_usage(
        self,
        context_id: str,
        usage: ProviderContextUsage,
        *,
        history: Sequence[Message] = (),
    ) -> None:
        total = usage.authoritative_total
        if total is None or usage.origin != self._usage_origin:
            return
        if self._usage_origin is not None:
            prefix = ProviderRequest(list(history)).get_messages() if history else ()
            if usage.history_prefix != _history_fingerprint(prefix):
                return
        self._last_totals[context_id] = total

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
            self._last_totals[context_id] = usage.prompt_tokens + (
                usage.completion_tokens or 0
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
        return None if effort is None else is_thinking_enabled(effort)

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
        completion_tokens = usage.completion_tokens if usage else None
        agentic = self._agentic(request)
        estimator = self._estimator(agentic)
        if estimator:
            estimator.record_response(
                response,
                agentic,
                messages=self._prompt_messages(request)[0],
                schemas=self._tool_schemas(request),
                thinking=self._thinking_override(request),
            )
        final_context = context.with_provider_totals(
            usage.prompt_tokens if has_prompt_usage else None,
            completion_tokens,
            cached_tokens=usage.cached_tokens if has_prompt_usage else None,
            image_tokens=usage.image_tokens if has_prompt_usage else None,
            system_prompt_tokens=usage.system_prompt_tokens
            if has_prompt_usage
            else None,
        )
        if completion_tokens is None:
            # Recount the complete response, including tool arguments not streamed by
            # the library. Provider totals, when present, remain authoritative.
            final_context.completion_estimate = count_message_dict_tokens(
                response.message_dump()
            )
            if response.thinking and response.thinking.thoughts:
                final_context.streamed_reasoning = response.thinking.thoughts
        if self._observes(request) and self._on_context:
            if (
                isinstance(response, ProviderResponse)
                and self._usage_origin is not None
                and final_context.authoritative_total is not None
            ):
                final_context.origin = self._usage_origin
                final_context.history_prefix = _history_fingerprint(
                    [*request.get_messages(), *response.history_messages()]
                )
            self._on_context(final_context)

    def _require_current_budget(
        self, request: ProviderRequest, context: ProviderContextUsage | None
    ) -> None:
        budget = self.request_budget()
        if budget is None:
            return
        if context is None:
            budget.require_fits(request)
        else:
            budget.require_count_fits(context.prompt_tokens)

    def call(self, request: ProviderRequest) -> ProviderResponse:
        context = self._begin_request(request)
        self._require_current_budget(request, context)
        response = self._provider.call(request)
        self._remember_totals(request, response)
        self._record_response(context, request, response)
        return response

    def _prompt_messages(self, request: ProviderRequest) -> tuple[list[dict], int]:
        messages = []
        image_tokens = 0
        for message in request.get_messages():
            if isinstance(message, UserMessage) and not isinstance(
                message.get_message(), str
            ):
                text, tokens = estimated_user_content(
                    message, qwen_max_tokens=self._qwen_image_max_tokens
                )
                messages.append({"role": "user", "content": text})
                image_tokens += tokens
            else:
                messages.append(message.message_dump())
        return messages, image_tokens

    def _estimate_request(
        self, request: ProviderRequest, agentic: dict
    ) -> ProviderContextUsage:
        messages, image_tokens = self._prompt_messages(request)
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
            context = estimator.estimate_request(
                messages,
                schemas,
                agentic,
                response_schema=response_schema,
                thinking=self._thinking_override(request),
            )
        else:
            prompt_tokens = image_tokens + sum(
                count_message_dict_tokens(message) for message in messages
            )
            prompt_tokens += count_text_tokens(json.dumps(schemas, ensure_ascii=False))
            if response_schema is not None:
                prompt_tokens += count_text_tokens(serialize_json(response_schema))
            context = ProviderContextUsage(
                prompt_tokens=prompt_tokens, return_call_id=agentic.get("skill_call_id")
            )
        return context.with_request_details(
            model_name=self._model_name,
            endpoint_id=self._endpoint_id,
            image_tokens=image_tokens,
            system_prompt_tokens=count_system_prompt_tokens(messages) or 0,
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
        self._require_current_budget(request, context)
        response = self._provider.call_structured(request)
        self._remember_totals(request, response)
        self._record_response(context, request, response)
        return response
