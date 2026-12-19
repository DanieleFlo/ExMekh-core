from __future__ import annotations

import asyncio
import json
from threading import Event
from unittest.mock import patch, sentinel

import httpx
import pytest
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.model_usage import ModelUsage
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.structured_assistant_message import (
    StructuredAssistantMessage,
)
from exmekh_lib.core.models.structured_provider_request import StructuredProviderRequest
from exmekh_lib.core.models.structured_provider_response import (
    StructuredProviderResponse,
)
from exmekh_lib.core.models.system_message import SystemMessage
from exmekh_lib.core.models.tool import Tool
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.models.tools import Tools
from exmekh_lib.core.models.user_message import ImagesUserMessage, UserMessage
from exmekh_lib.core.providers.from_openai_chat_completion_mapper import (
    FromOpenAIChatCompletionMapper,
)
from exmekh_lib.core.providers.from_openai_chat_completion_stream_mapper import (
    FromOpenAIChatCompletionStreamMapper,
)
from exmekh_lib.core.providers.from_openai_response_mapper import (
    FromOpenAIResponseMapper,
)
from exmekh_lib.core.providers.openai_json_schema_mapper import OpenAIJSONSchemaMapper
from exmekh_lib.core.providers.openai_response_tool_mapper import (
    OpenAIResponseToolMapper,
)
from exmekh_lib.interfaces.provider import Provider
from exmekh_lib.tokenizers.qwen import QwenTokenizer
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.completion_usage import CompletionUsage
from openai.types.responses import Response
from openai.types.responses.response_usage import ResponseUsage
from PIL import Image
from pydantic import BaseModel

from exmekh_agent.config import config
from exmekh_agent.config.execution import (
    is_thinking_enabled,
    normalize_reasoning_effort,
    parse_reasoning_effort,
)
from exmekh_agent.exmekh_bridge.agents.agent_runner import execute_agent_turn_sync
from exmekh_agent.exmekh_bridge.agents.cancellation import CancellableProvider
from exmekh_agent.exmekh_bridge.agents.collector import TurnStreamCollector
from exmekh_agent.exmekh_bridge.history.compaction import ModelContextCheckpoint
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    ProviderContextUsage,
    SkillNode,
    SubAgentConversation,
)
from exmekh_agent.exmekh_bridge.providers.agent_turn_provider import AgentTurnProvider
from exmekh_agent.exmekh_bridge.providers.context_usage import (
    compute_session_context_usage,
    count_text_tokens,
    populate_skill_closure_tokens,
)
from exmekh_agent.exmekh_bridge.providers.ds4_prompt import (
    render_ds4_qwen_prompt,
)
from exmekh_agent.exmekh_bridge.providers.provider_context import (
    ContextTrackingProvider,
)


class StructuredAnswer(BaseModel):
    text: str


def test_wire_context_depends_on_tools_and_instructions_not_history():
    payloads = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "test-model"}]})
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"text":"ok"}',
                        },
                    }
                ],
            },
        )

    scope = {"agent_context_id": "chat", "allowed_tools": ["search"]}
    schemas = Tools([Tool(search, description="Read the result")])
    first = ProviderRequest(
        [SystemMessage("instructions"), UserMessage("first")],
        extra={"agentic": scope},
        tools=schemas,
    )
    second = first.with_messages([SystemMessage("instructions"), UserMessage("second")])
    changed = ProviderRequest(
        first.get_messages(),
        extra=first.get_extra(),
        tools=Tools([Tool(search, description="A different tool description")]),
    )
    structured = StructuredProviderRequest(
        [UserMessage("plain")], response_model=StructuredAnswer
    )
    restored_return = first.with_extra(
        {"agentic": {**scope, "operation": "return", "skill_call_id": "restored"}}
    )
    live_return = first.with_extra(
        {"agentic": {**scope, "operation": "return", "skill_call_id": "live"}}
    )
    with (
        httpx.Client(transport=httpx.MockTransport(handle)) as client,
        AgentTurnProvider(
            "test-model",
            api="chat_completions",
            api_key="test",
            base_url="http://provider.test/v1",
            http_client=client,
        ) as provider,
    ):
        for request in (
            first,
            second,
            changed,
            first.with_system_message("new instructions"),
        ):
            provider.call(request)
        provider.replay_skill_frames(["restored"])
        provider.call(restored_return)
        provider.call(live_return)
        provider.call_structured(structured)
    ids = [payload["agentic"]["agent_context_id"] for payload in payloads[:4]]
    assert ids[0] == ids[1]
    assert len(set(ids)) == 3
    assert all(identifier.startswith("chat:") for identifier in ids)
    assert first.get_extra() == {"agentic": scope}
    assert payloads[4]["agentic"] == {**scope, "agent_context_id": ids[0]}
    assert payloads[4]["messages"] == payloads[0]["messages"]
    assert restored_return.get_extra()["agentic"]["skill_call_id"] == "restored"
    assert payloads[5]["agentic"] == {
        **scope,
        "agent_context_id": ids[0],
        "operation": "return",
        "skill_call_id": "live",
    }
    assert "agentic" not in payloads[-1]


@pytest.mark.parametrize("cancellation_outermost", [False, True])
def test_native_suite_preserves_shared_client_and_cancellation(cancellation_outermost):
    provider = StubProvider()
    cancellation = Event()

    def track(wrapped):
        return ContextTrackingProvider(
            wrapped, on_context=None, context_id="root", ds4_qwen=True, thinking=False
        )

    wrapped = (
        CancellableProvider(track(provider), cancellation)
        if cancellation_outermost
        else track(CancellableProvider(provider, cancellation))
    )
    with patch.object(provider, "native_suite", return_value=sentinel.suite) as native:
        assert wrapped.native_suite() is sentinel.suite
        cancellation.set()
        with pytest.raises(asyncio.CancelledError):
            wrapped.native_suite()
    native.assert_called_once_with()


@pytest.mark.parametrize("with_tools", [False, True])
def test_nested_provider_wrappers_delegate_tool_serialization(with_tools):
    provider = StubProvider()
    tools = Tools([Tool(search, description="Find a result")]) if with_tools else None
    tracker = ContextTrackingProvider(
        provider, on_context=None, context_id="root", ds4_qwen=True, thinking=False
    )
    cancellation = Event()
    guarded = CancellableProvider(tracker, cancellation)
    cancellation.set()
    with patch.object(
        provider, "get_tools_text", return_value="wire tools"
    ) as serialize:
        assert guarded.get_tools_text(tools) == "wire tools"
    serialize.assert_called_once_with(tools)


def test_nested_provider_wrappers_preserve_the_output_id_allocator():
    provider = StubProvider()
    tracker = ContextTrackingProvider(
        provider, on_context=None, context_id="root", ds4_qwen=True, thinking=False
    )
    guarded = CancellableProvider(tracker, Event())
    with patch.object(
        provider, "generate_id", return_value="one_two_three"
    ) as generate:
        assert guarded.generate_id() == "one_two_three"
    generate.assert_called_once_with()


@pytest.mark.parametrize("changed", ["history", "tools"])
def test_ds4_checkpoint_rejects_changed_caller_prefix(changed):
    provider = StubProvider()
    call = ToolCall("open", FunctionCall("skill", {}))
    provider.tool_calls = [call]
    tracker = ContextTrackingProvider(
        provider, on_context=None, context_id="root", ds4_qwen=True, thinking=False
    )
    scope = {"agent_context_id": "root", "allowed_skills": ["skill"]}
    tools = Tools([Tool(search, description="Find a result")])
    user = UserMessage("original task")
    response = tracker.call(
        ProviderRequest([user], tools=tools, extra={"agentic": scope})
    )

    def returning(messages, schemas):
        return ProviderRequest(
            [*messages, response, ToolMessage("closed", "open", "skill")],
            tools=schemas,
            extra={"agentic": {**scope, "skill_call_id": "open"}},
        )

    assert tracker.estimate_context(returning([user], tools)).closure_tokens_ready
    changed_request = returning(
        [UserMessage("compacted task")] if changed == "history" else [user],
        None if changed == "tools" else tools,
    )
    estimate = tracker.estimate_context(changed_request)
    assert not estimate.closure_tokens_ready
    literal = ContextTrackingProvider(
        provider, on_context=None, context_id="root", ds4_qwen=True, thinking=False
    )
    assert estimate.prompt_tokens == literal.count_request_tokens(changed_request)


@pytest.mark.parametrize("usage", [None, ModelUsage(prompt_tokens=4000)])
def test_ds4_completed_return_consumes_checkpoint_without_usage(usage):
    provider = StubProvider()
    provider.tool_calls = [ToolCall("open", FunctionCall("skill", {}))]
    tracker = ContextTrackingProvider(
        provider, on_context=None, context_id="root", ds4_qwen=True, thinking=True
    )
    scope = {"agent_context_id": "root", "allowed_skills": ["skill"]}
    user = UserMessage("task")
    response = tracker.call(ProviderRequest([user], extra={"agentic": scope}))
    returning = ProviderRequest(
        [user, response, ToolMessage("closed", "open", "skill")],
        extra={"agentic": {**scope, "skill_call_id": "open"}},
    )
    assert tracker.estimate_context(returning).closure_tokens_ready
    provider.tool_calls = None
    provider.usage = usage
    tracker.call(returning)
    assert not tracker.estimate_context(returning).closure_tokens_ready


@pytest.mark.parametrize("ds4_qwen", [True, False])
def test_request_budget_counts_the_structured_schema_and_guidance(ds4_qwen):
    tracker = ContextTrackingProvider(
        StubProvider(),
        on_context=None,
        context_id="root",
        ds4_qwen=ds4_qwen,
        thinking=False,
    )
    messages = [SystemMessage("rules"), UserMessage("task")]
    ordinary = tracker.count_request_tokens(ProviderRequest(messages))
    request = StructuredProviderRequest(messages, StructuredAnswer, tool_choice="none")
    structured = tracker.count_request_tokens(request)
    assert structured > ordinary + count_text_tokens("text")
    assert structured == tracker.estimate_context(request).prompt_tokens


@pytest.mark.parametrize("thinking", [False, True])
def test_scoring_budget_retains_tools_and_places_schema_after_history(thinking):
    tracker = ContextTrackingProvider(
        StubProvider(),
        on_context=None,
        context_id="root",
        ds4_qwen=True,
        thinking=thinking,
    )
    tools = Tools([Tool(search, description="Find a result")])
    messages = [
        SystemMessage("rules"),
        UserMessage("task"),
        AssistantMessage("earlier"),
        UserMessage("rate the outputs"),
    ]
    request = StructuredProviderRequest(
        messages,
        StructuredAnswer,
        tools=tools,
        tool_choice="none",
        reasoning_effort_override="none",
    )
    schemas = OpenAIResponseToolMapper.map_tools(tools)
    prompt = render_ds4_qwen_prompt(
        [message.message_dump() for message in messages],
        schemas,
        thinking=thinking,
        generation_thinking=False,
        response_schema=OpenAIJSONSchemaMapper.map(StructuredAnswer)["schema"],
    )
    assert prompt.index('"name":"search"') < prompt.index("task")
    assert prompt.index("rate the outputs") < prompt.index('"required":["text"]')
    assert prompt.endswith("<think>\n\n</think>\n\n")
    assert tracker.count_request_tokens(request) == count_text_tokens(prompt)
    assert len(messages) == 4


@pytest.mark.parametrize("default_thinking,effort", [(True, "none"), (False, "high")])
def test_prompt_estimate_uses_the_request_thinking_override(default_thinking, effort):
    tracker = ContextTrackingProvider(
        StubProvider(),
        on_context=None,
        context_id="root",
        ds4_qwen=True,
        thinking=default_thinking,
    )
    request = ProviderRequest([UserMessage("task")], reasoning_effort_override=effort)
    expected = count_text_tokens(
        render_ds4_qwen_prompt(
            [message.message_dump() for message in request.get_messages()],
            [],
            thinking=effort != "none",
        )
    )
    assert tracker.count_request_tokens(request) == expected


def test_structured_response_preserves_authoritative_totals_for_compaction():
    provider = StubProvider()
    tracker = ContextTrackingProvider(
        provider,
        on_context=None,
        context_id="root",
        ds4_qwen=False,
        thinking=False,
    )
    request = StructuredProviderRequest(
        [UserMessage("task")],
        StructuredAnswer,
        extra={"agentic": {"agent_context_id": "root"}},
    )
    tracker.call_structured(request)
    assert tracker.last_context_total(request) == 4100


def test_skill_checkpoint_requires_matching_thinking_and_unstructured_prompt():
    provider = StubProvider()
    tracker = ContextTrackingProvider(
        provider,
        on_context=None,
        context_id="root",
        ds4_qwen=True,
        thinking=False,
    )
    call = ToolCall("open", FunctionCall("skill", {}))
    provider.tool_calls = [call]
    opening = ProviderRequest(
        [UserMessage("task")],
        reasoning_effort_override="high",
        extra={"agentic": {"agent_context_id": "root", "allowed_skills": ["skill"]}},
    )
    tracker.call(opening)
    messages = [
        *opening.get_messages(),
        AssistantMessage(None, tool_calls=[call]),
        ToolMessage("result", "open", "skill"),
    ]
    extra = {"agentic": {"agent_context_id": "root", "skill_call_id": "open"}}
    matching = ProviderRequest(messages, extra=extra, reasoning_effort_override="high")
    assert tracker.estimate_context(matching).closure_tokens_ready
    changed_mode = ProviderRequest(messages, extra=extra)
    assert not tracker.estimate_context(changed_mode).closure_tokens_ready
    structured = StructuredProviderRequest(
        messages, StructuredAnswer, extra=extra, reasoning_effort_override="high"
    )
    assert not tracker.estimate_context(structured).closure_tokens_ready


def test_invalidating_root_discards_sampled_skill_checkpoints():
    provider = StubProvider()
    tracker = ContextTrackingProvider(
        provider,
        on_context=None,
        context_id="root",
        ds4_qwen=True,
        thinking=False,
    )
    opening = ProviderRequest(
        [SystemMessage("rules"), UserMessage("task")],
        extra={"agentic": {"agent_context_id": "root", "allowed_skills": ["skill"]}},
    )
    provider.tool_calls = [ToolCall("open", FunctionCall("skill", {}))]
    tracker.call(opening)
    closure = ProviderRequest(
        [
            *opening.get_messages(),
            AssistantMessage(
                None, tool_calls=[ToolCall("open", FunctionCall("skill", {}))]
            ),
            ToolMessage("result", "open", "skill"),
        ],
        extra={"agentic": {"agent_context_id": "root", "skill_call_id": "open"}},
    )
    assert tracker.estimate_context(closure).closure_tokens_ready
    tracker.invalidate_context("root")
    assert not tracker.estimate_context(closure).closure_tokens_ready


class StubProvider(Provider):
    def __init__(self) -> None:
        super().__init__(QwenTokenizer())
        self.requests: list[ProviderRequest] = []
        self.usage: ModelUsage | None = ModelUsage(4000, 100, 4100)
        self.structured_result = StructuredProviderResponse(
            StructuredAssistantMessage(StructuredAnswer(text="done")),
            usage=ModelUsage(4000, 100, 4100),
        )
        self.tool_calls = None

    def call(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        return ProviderResponse(
            AssistantMessage("done", tool_calls=self.tool_calls), usage=self.usage
        )

    def call_structured[ResponseModel: BaseModel](
        self, request: StructuredProviderRequest[ResponseModel]
    ) -> StructuredProviderResponse[ResponseModel]:
        self.requests.append(request)
        return self.structured_result


def search(q: str) -> str:
    return q


def test_request_observer_tracks_root_without_estimating_context_or_child_requests() -> (
    None
):
    provider = StubProvider()
    requests_started: list[bool] = []
    tracker = ContextTrackingProvider(
        provider,
        on_context=None,
        context_id="root",
        ds4_qwen=False,
        thinking=False,
        on_request=lambda: requests_started.append(True),
    )
    root_request = ProviderRequest(
        [UserMessage("Root request")],
        extra={"agentic": {"agent_context_id": "root"}},
    )
    with patch.object(tracker, "_estimate_request", side_effect=AssertionError):
        assert tracker.call(root_request).get_message() == "done"
        assert provider.requests == [root_request]
        assert requests_started == [True]
        child_request = ProviderRequest(
            [UserMessage("Child request")],
            extra={"agentic": {"agent_context_id": "child"}},
        )
        tracker.call(child_request)
        assert requests_started == [True]
        assert provider.requests[-1] is child_request
        tracker.set_request_observer(None)
        tracker.call(root_request)
        assert requests_started == [True]


def test_live_context_deltas_reset_and_provider_totals_survive_save() -> None:
    collector = TurnStreamCollector()
    assert collector.get_provider_context() is None
    session = ChatSession(
        model=config.default_model,
        messages=[ChatMessage(role="user", content="test")],
    )
    collector.append_reasoning("Old reasoning that must not be counted again")
    collector.append_token("Old response")
    collector.set_provider_context(ProviderContextUsage(prompt_tokens=4000))
    assert collector.get_provider_context().prompt_tokens == 4000
    collector.append_reasoning("Current reasoning grows here")
    collector.append_token("Current answer")
    expected = (
        4000
        + count_text_tokens("Current reasoning grows here")
        + count_text_tokens("Current answer")
    )
    assert (
        compute_session_context_usage(session, collector=collector).used_tokens
        == expected
    )
    assert compute_session_context_usage(session, collector=collector).percentage > 0
    snapshot = collector.snapshot_message()
    collector.append_token(" grows")
    assert snapshot.context_usage.streamed_content == "Current answer"
    assert (
        compute_session_context_usage(session, collector=collector).used_tokens
        > expected
    )

    collector.set_provider_context(
        ProviderContextUsage(prompt_tokens=4050, completion_tokens=150, is_final=True)
    )
    assert (
        compute_session_context_usage(session, collector=collector).used_tokens == 4200
    )
    collector.set_provider_context(ProviderContextUsage(prompt_tokens=4300))
    assert (
        compute_session_context_usage(session, collector=collector).used_tokens == 4300
    )
    collector.append_reasoning("New generation")
    assert (
        compute_session_context_usage(session, collector=collector).used_tokens > 4300
    )
    collector.set_provider_context(
        ProviderContextUsage(prompt_tokens=4320, completion_tokens=80, is_final=True)
    )
    session.messages.append(collector.build_message())
    restored = ChatSession.model_validate_json(session.model_dump_json())
    assert compute_session_context_usage(restored).used_tokens == 4400
    sub_agent = SubAgentConversation(path="main/sub", messages=restored.messages)
    assert (
        compute_session_context_usage(restored, sub_agent=sub_agent).used_tokens == 4400
    )


def test_context_breakdown_prefers_server_details_and_tracks_model_changes():
    model = "qwen4-35b-a3b"
    base_url = "http://first.test/v1"
    provider = StubProvider()
    collector = TurnStreamCollector()
    tracker = ContextTrackingProvider(
        provider,
        on_context=collector.set_provider_context,
        context_id=None,
        ds4_qwen=True,
        thinking=False,
        model_name=model,
        endpoint_id=ProviderContextUsage.endpoint_identity(base_url),
    )
    image = Image.new("RGB", (64, 64))
    system = "Answer in Italian."
    request = ProviderRequest(
        [SystemMessage(system), UserMessage(["inspect", ImagesUserMessage([image])])]
    )
    estimate = tracker.estimate_context(request)
    assert estimate.image_tokens == 64 and estimate.image_tokens_estimated
    assert estimate.cached_tokens is None
    assert estimate.system_prompt_tokens == count_text_tokens(system)
    assert estimate.system_prompt_tokens_estimated

    provider.usage = ModelUsage(
        prompt_tokens=7000,
        completion_tokens=100,
        cached_tokens=3000,
        image_tokens=80,
        system_prompt_tokens=1250,
    )
    tracker.call(request)
    session = ChatSession(model=model, messages=[collector.build_message()])
    restored = ChatSession.model_validate_json(session.model_dump_json())
    result = compute_session_context_usage(
        restored, model_override=model, base_url=base_url + "/"
    )
    assert (result.used_tokens, result.input_tokens, result.output_tokens) == (
        7100,
        7000,
        100,
    )
    assert (result.cached_tokens, result.image_tokens) == (3000, 80)
    assert (
        result.system_prompt_tokens == 1250
        and not result.system_prompt_tokens_estimated
    )
    assert not result.estimated and not result.image_tokens_estimated
    other_server = compute_session_context_usage(
        restored, model_override=model, base_url="http://second.test/v1"
    )
    assert other_server.estimated and other_server.cached_tokens is None

    switched = compute_session_context_usage(
        restored, model_override="glm-5.3", base_url=base_url
    )
    assert switched.estimated and switched.used_tokens != result.used_tokens
    assert switched.cached_tokens is None and switched.image_tokens is None
    assert (
        switched.system_prompt_tokens != 1250
        and switched.system_prompt_tokens_estimated
    )

    provider.usage = ModelUsage(prompt_tokens=7000, completion_tokens=100)
    tracker.call(request)
    legacy = collector.get_provider_context()
    assert legacy is not None
    assert legacy.cached_tokens is None
    assert legacy.image_tokens == 64 and legacy.image_tokens_estimated
    assert legacy.system_prompt_tokens == count_text_tokens(system)
    assert legacy.system_prompt_tokens_estimated

    provider.usage = ModelUsage(completion_tokens=10)
    tracker.call(request)
    partial = collector.get_provider_context()
    assert partial is not None
    assert partial.output_tokens(count_text_tokens) == 10
    assert partial.is_estimated and partial.authoritative_total is None


def test_saved_context_without_system_message_keeps_unknown_system_tokens():
    model = "test-model"
    assistant = ChatMessage(
        role="assistant",
        context_usage=ProviderContextUsage(
            prompt_tokens=30, completion_tokens=5, model_name=model
        ),
        model_context=ModelContextCheckpoint(
            history=[{"role": "user", "content": "Prompt"}]
        ),
    )
    session = ChatSession(model=model, messages=[assistant])
    result = compute_session_context_usage(session, model_override=model)
    assert result.used_tokens == 35
    assert result.system_prompt_tokens is None
    assert not result.system_prompt_tokens_estimated


def test_context_restore_requires_the_same_history_prefix():
    provider = StubProvider()
    observed = []
    tracker = ContextTrackingProvider(
        provider,
        on_context=observed.append,
        context_id="chat",
        ds4_qwen=False,
        thinking=False,
        usage_origin="same-provider",
    )
    provider.usage = ModelUsage(prompt_tokens=7, completion_tokens=3)
    saved = [UserMessage("Original prompt")]
    request = ProviderRequest(saved, extra={"agentic": {"agent_context_id": "chat"}})
    response = tracker.call(request)
    usage = observed[-1]
    completed_history = [*saved, *response.history_messages()]
    tracker.invalidate_context("chat")
    tracker.restore_context_usage("chat", usage, history=[UserMessage("Edited prompt")])
    assert tracker.last_context_total(request) == 0
    tracker.restore_context_usage("chat", usage, history=completed_history)
    assert tracker.last_context_total(request) == 10


def test_openai_usage_mappers_preserve_optional_prompt_details():
    details = {
        "cached_tokens": 60,
        "cache_write_tokens": 40,
        "image_tokens": 40,
        "system_prompt_tokens": 26,
    }
    chat_usage = CompletionUsage.model_validate(
        dict(
            prompt_tokens=100,
            completion_tokens=5,
            total_tokens=105,
            prompt_tokens_details=details,
        )
    )
    expected = ModelUsage(
        100, 5, 105, cached_tokens=60, image_tokens=40, system_prompt_tokens=26
    )
    response = ChatCompletion.model_construct(usage=chat_usage)
    assert FromOpenAIChatCompletionMapper.extract_usage(response) == expected
    chunk = ChatCompletionChunk.model_construct(choices=[], usage=chat_usage)
    assert FromOpenAIChatCompletionStreamMapper.map_chunk(chunk)[0].usage == expected

    responses_usage = ResponseUsage.model_validate(
        dict(
            input_tokens=100,
            output_tokens=5,
            total_tokens=105,
            input_tokens_details=details,
            output_tokens_details={"reasoning_tokens": 0},
        )
    )
    assert (
        FromOpenAIResponseMapper.extract_usage(
            Response.model_construct(usage=responses_usage)
        )
        == expected
    )
    legacy_usage = ResponseUsage.model_construct(
        input_tokens=100, output_tokens=5, total_tokens=105
    )
    assert FromOpenAIResponseMapper.extract_usage(
        Response.model_construct(usage=legacy_usage)
    ) == ModelUsage(100, 5, 105)


def test_nested_closure_counts_are_exact_and_do_not_follow_final_answer() -> None:
    collector = TurnStreamCollector()
    session = ChatSession(
        model=config.default_model,
        messages=[ChatMessage(role="user", content="test")],
    )
    nested = SkillNode(
        name="nested", path="/skill/nested", depth=2, opening_tool_call_id="nested-call"
    )
    parent = SkillNode(
        name="skill",
        path="/skill",
        depth=1,
        opening_tool_call_id="parent-call",
        sub_skills=[nested],
    )
    collector.append_skill(parent)
    collector.set_provider_context(
        ProviderContextUsage(prompt_tokens=4500, completion_tokens=200, is_final=True)
    )
    nested.status = "completed"
    collector.append_skill(nested.model_copy(deep=True), "completed")
    collector.set_provider_context(
        ProviderContextUsage(prompt_tokens=4100, return_call_id="nested-call")
    )
    collector.append_token("Response after nested skill")
    populate_skill_closure_tokens(session, collector=collector)
    assert collector.skills[0].sub_skills[0].tokens_pending
    assert collector.skills[0].sub_skills[0].tokens_after_close is None
    collector.set_provider_context(
        ProviderContextUsage(
            prompt_tokens=4120,
            completion_tokens=100,
            return_call_id="nested-call",
            is_final=True,
        )
    )
    assert (
        collector.skills[0].sub_skills[0].tokens_before_close,
        collector.skills[0].sub_skills[0].tokens_after_close,
    ) == (4700, 4120)

    parent.status = "completed"
    collector.append_skill(parent.model_copy(deep=True), "completed")
    collector.set_provider_context(
        ProviderContextUsage(prompt_tokens=3900, return_call_id="parent-call")
    )
    collector.append_token("Final answer continues growing")
    assert collector.skills[0].tokens_pending
    collector.set_provider_context(
        ProviderContextUsage(
            prompt_tokens=3950,
            completion_tokens=300,
            return_call_id="parent-call",
            is_final=True,
        )
    )
    tree = [
        {
            "skill": "skill",
            "opening_tool_call_id": "parent-call",
            "output": "done",
            "history": [],
            "children": [
                {
                    "skill": "nested",
                    "opening_tool_call_id": "nested-call",
                    "output": "nested done",
                    "history": [],
                }
            ],
        }
    ]
    collector.set_raw_history([], tree)
    populate_skill_closure_tokens(session, collector=collector)
    assert (
        collector.skills[0].tokens_before_close,
        collector.skills[0].tokens_after_close,
    ) == (4220, 3950)
    collected_tree = collector.snapshot_message().skill_history_tree
    assert collected_tree[0]["tokens_before_close"] == 4220
    assert collected_tree[0]["children"][0]["tokens_after_close"] == 4120
    assert "tokens_before_close" not in tree[0]
    collector.append_token(" More final content")
    populate_skill_closure_tokens(session, collector=collector)
    session.messages.append(collector.build_message())
    populate_skill_closure_tokens(session)
    assert session.messages[-1].skills[0].tokens_after_close == 3950
    assert compute_session_context_usage(session).used_tokens == 4250


def test_raw_history_replacement_retains_badge_identity() -> None:
    collector = TurnStreamCollector()
    node = SkillNode(
        name="skill",
        path="/skill",
        depth=1,
        status="completed",
        opening_tool_call_id="right",
        tokens_before_close=5000,
        tokens_after_close=4000,
    )
    collector.append_skill(node, "completed")
    calls = [
        {"id": "other", "function": {"name": "other"}},
        {"id": "right", "function": {"name": "skill"}},
    ]
    collector.set_raw_history(
        [],
        [
            {
                "skill": "skill",
                "history": [{"tool_calls": json.dumps(calls)}],
                "output": "done",
            },
            {"skill": "missing", "history": [{"tool_calls": "null"}]},
        ],
    )
    assert collector.skill_history_tree[0]["tokens_after_close"] == 4000
    assert "tokens_after_close" not in collector.skill_history_tree[1]
    collector.set_provider_context(
        ProviderContextUsage(
            prompt_tokens=4100, return_call_id="missing", is_final=True
        )
    )
    assert collector.skills[0].tokens_after_close == 4000
    node.await_closure_tokens()
    assert not node.tokens_pending
    snapshot = collector.skill_snapshots()[0]
    snapshot.name = "changed"
    assert collector.skills[0].name == "skill"

    reopened = SkillNode(
        name="skill", path="/skill", depth=1, opening_tool_call_id="second"
    )
    collector.append_skill(reopened)
    assert len(collector.skills) == 2
    assert collector.skill_snapshot("/skill").opening_tool_call_id == "second"
    assert collector.skills[0].tokens_after_close == 4000
    collector.set_raw_history(
        [],
        [
            {
                "skill": "skill",
                "output": None,
                "history": [
                    {"tool_calls": [{"id": "second", "function": {"name": "skill"}}]}
                ],
            }
        ],
    )
    assert collector.skill_history_tree[0]["tokens_pending"] is False
    assert "tokens_after_close" not in collector.skill_history_tree[0]


def test_ds4_render_preserves_client_content_and_includes_tools_roles_and_dsml() -> (
    None
):
    tools = [{"function": {"name": "search", "parameters": {"type": "object"}}}]
    calls = [
        {
            "function": {
                "name": 'search&"',
                "arguments": json.dumps(
                    {
                        "q": "x </｜DSML｜parameter>",
                        "value": [1, {"text": "</｜DSML｜parameter>"}],
                    }
                ),
            }
        }
    ]
    messages = [
        {"role": "system", "content": " system "},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "", "tool_calls": json.dumps(calls)},
        {"role": "tool", "content": "result"},
        {"role": "tool", "content": "second result"},
        {"role": "assistant", "content": "<think>already wrapped</think>answer"},
        {"role": "user", "content": "follow up"},
    ]
    prompt = render_ds4_qwen_prompt(messages, tools)
    assert '"name":"search"' in prompt
    assert "<agent_runtime>" not in prompt
    assert messages[-1]["content"] == "follow up"
    assert 'name="search&amp;&quot;"' in prompt
    assert 'string="true">x &lt;/｜DSML｜parameter>' in prompt
    assert "\\u003c/｜DSML｜parameter>" in prompt
    assert prompt.count("<tool_response>") == 2
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")
    assert "<think>already wrapped</think>answer" in prompt
    without_thinking = render_ds4_qwen_prompt(messages, [], thinking=False)
    assert without_thinking.endswith("<think>\n\n</think>\n\n")
    assert render_ds4_qwen_prompt([], []) == ""
    assert "old thought" not in render_ds4_qwen_prompt(
        [
            {
                "role": "assistant",
                "content": "earlier",
                "reasoning_content": "old thought",
            },
            {"role": "user", "content": "next"},
        ],
        [],
    )
    assert "new thought" in render_ds4_qwen_prompt(
        [
            {"role": "user", "content": "next"},
            {
                "role": "assistant",
                "content": "answer",
                "reasoning_content": "new thought",
            },
        ],
        [],
    )
    tool_tail = render_ds4_qwen_prompt(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "search", "arguments": {"q": "test"}}}
                ],
            },
            {"role": "tool", "content": "result"},
        ],
        [],
    )
    assert 'string="true">test</｜DSML｜parameter>' in tool_tail
    assert "</tool_response><|im_end|>\n<|im_start|>assistant\n" in tool_tail


def test_tracking_provider_forwards_requests_and_isolates_child_context() -> None:
    provider = StubProvider()
    contexts = []
    tracker = ContextTrackingProvider(
        provider,
        on_context=contexts.append,
        context_id="root",
        ds4_qwen=True,
        thinking=True,
    )
    request = ProviderRequest(
        [SystemMessage("system"), UserMessage("question")],
        extra={
            "agentic": {
                "agent_context_id": "root",
                "allowed_tools": [],
                "allowed_skills": [],
            }
        },
    )
    response = tracker.call(request)
    assert response.usage.total_tokens == 4100
    assert provider.requests[-1] is request
    assert contexts[-1].prompt_tokens == 4000
    assert contexts[-1].completion_tokens == 100
    assert contexts[-1].is_final
    assert "agent_runtime" not in request.get_messages()[-1].get_message()
    tracker.call(request)
    child_request = ProviderRequest(
        [UserMessage("child")], extra={"agentic": {"agent_context_id": "child"}}
    )
    tracker.call(child_request)
    assert len(contexts) == 4
    changed_request = ProviderRequest([UserMessage("different")])
    tracker.call(changed_request)
    provider.usage = None
    tracker.call(changed_request)
    provider.usage = ModelUsage(completion_tokens=1)
    tracker.call(changed_request)
    assert len(contexts) == 10
    assert contexts[-1].is_final and contexts[-1].is_estimated
    structured_request = StructuredProviderRequest(
        [UserMessage("structured question")], StructuredAnswer
    )
    assert tracker.call_structured(structured_request) is provider.structured_result
    assert provider.requests[-1] is structured_request
    assert contexts[-1].is_final
    assert contexts[-1].prompt_tokens == 4000


def test_tracking_other_provider_counts_tools_and_handles_tool_choice_none() -> None:
    provider = StubProvider()
    contexts = []
    tracker = ContextTrackingProvider(
        provider,
        on_context=contexts.append,
        context_id=None,
        ds4_qwen=False,
        thinking=False,
    )
    tools = Tools([Tool(search, description="Find a result")])
    request = ProviderRequest([UserMessage("question")], tools=tools)
    tracker.call(request)
    with_tools = contexts[0].prompt_tokens
    tracker.call(
        ProviderRequest([UserMessage("question")], tools=tools, tool_choice="none")
    )
    assert contexts[2].prompt_tokens < with_tools


@pytest.mark.parametrize(
    "base_url", ["http://localhost:8080/v1", "https://inference.example.test/v1"]
)
def test_agent_runner_wires_typed_context_observer(base_url: str) -> None:
    contexts = []
    provider = StubProvider()
    with (
        patch(
            "exmekh_agent.exmekh_bridge.agents.agent_runner.LocalProvider",
            return_value=provider,
        ) as provider_factory,
        patch.dict(config.model_owners, {(base_url, "test-qwen"): "ds4.c"}),
    ):
        execute_agent_turn_sync(
            user_prompt="question",
            model="test-qwen",
            base_url=base_url,
            api_key="test",
            api_type="responses",
            reasoning_effort_str="none",
            agent_mode="quick_chat",
            capabilities_path_str="",
            name_hds="main",
            on_token=lambda _: None,
            on_reasoning=lambda _: None,
            on_tool_event=lambda _: None,
            on_context=contexts.append,
        )
    assert contexts[-1].prompt_tokens == 4000
    assert provider_factory.call_args.kwargs["base_url"] == base_url


def test_ds4_checkpoint_publishes_closure_before_the_final_response() -> None:
    provider = StubProvider()
    provider.usage = ModelUsage(4000, 100, 4100)
    call = ToolCall(id="skill-call", function=FunctionCall(name="skill", arguments={}))
    provider.tool_calls = [
        ToolCall(
            id="ordinary-call", function=FunctionCall(name="ordinary", arguments={})
        ),
        call,
    ]
    collector = TurnStreamCollector()
    contexts = []

    def collect(context):
        contexts.append(context)
        collector.set_provider_context(context)

    tracker = ContextTrackingProvider(
        provider, on_context=collect, context_id="root", ds4_qwen=True, thinking=True
    )
    user = UserMessage("question")
    scope = {
        "agent_context_id": "root",
        "allowed_tools": [],
        "allowed_skills": ["skill"],
    }
    tracker.call(ProviderRequest([user], extra={"agentic": scope}))
    collector.append_skill(
        SkillNode(
            name="skill",
            path="/skill",
            depth=1,
            status="completed",
            opening_tool_call_id="skill-call",
        ),
        "completed",
    )
    provider.tool_calls = None
    tracker.call(
        ProviderRequest(
            [
                user,
                AssistantMessage("", tool_calls=[call]),
                ToolMessage("done", "skill-call"),
            ],
            extra={
                "agentic": {
                    **scope,
                    "operation": "return",
                    "skill_call_id": "skill-call",
                }
            },
        )
    )
    start = contexts[2]
    assert start.closure_tokens_ready
    assert start.prompt_tokens > 4101
    assert collector.skills[0].tokens_before_close == 4100
    assert collector.skills[0].tokens_after_close == start.prompt_tokens
    assert not collector.skills[0].tokens_pending
    collector.append_token("The caller continues its final answer")
    collector.set_provider_context(
        ProviderContextUsage(
            prompt_tokens=start.prompt_tokens,
            completion_tokens=300,
            return_call_id="skill-call",
            is_final=True,
        )
    )
    assert collector.skills[0].tokens_after_close == start.prompt_tokens
    tracker.call(
        ProviderRequest(
            [user],
            extra={
                "agentic": {**scope, "operation": "return", "skill_call_id": "missing"}
            },
        )
    )
    assert not contexts[-2].closure_tokens_ready


def test_ds4_checkpoint_requires_completion_usage() -> None:
    provider = StubProvider()
    provider.usage = ModelUsage(prompt_tokens=4000)
    provider.tool_calls = [
        ToolCall(id="skill-call", function=FunctionCall(name="skill", arguments={}))
    ]
    contexts = []
    tracker = ContextTrackingProvider(
        provider,
        on_context=contexts.append,
        context_id="root",
        ds4_qwen=True,
        thinking=True,
    )
    scope = {
        "agent_context_id": "root",
        "allowed_tools": [],
        "allowed_skills": ["skill"],
    }
    tracker.call(ProviderRequest([UserMessage("question")], extra={"agentic": scope}))
    tracker.call(
        ProviderRequest(
            [
                UserMessage("question"),
                AssistantMessage("", tool_calls=provider.tool_calls),
                ToolMessage("done", "skill-call"),
            ],
            extra={"agentic": {**scope, "skill_call_id": "skill-call"}},
        )
    )
    assert not contexts[2].closure_tokens_ready


@pytest.mark.parametrize(("size", "positions"), [(64, 64), (1024, 1024), (2048, 1024)])
def test_ds4_image_budget_counts_visual_positions_and_wrappers(size, positions):
    tracker = ContextTrackingProvider(
        StubProvider(), on_context=None, context_id=None, ds4_qwen=True, thinking=False
    )
    text = "inspect"
    image = Image.new("RGB", (size, size))
    request = ProviderRequest([UserMessage([text, ImagesUserMessage([image, image])])])
    plain = ProviderRequest([UserMessage(text)])
    assert tracker.count_request_tokens(request) - tracker.count_request_tokens(
        plain
    ) == (2 * (positions + 2))


def test_qwen_image_budget_uses_endpoint_limit():
    tracker = ContextTrackingProvider(
        StubProvider(),
        on_context=None,
        context_id=None,
        ds4_qwen=True,
        thinking=False,
        qwen_image_max_tokens=4096,
    )
    image = Image.new("RGB", (2048, 2048))
    request = ProviderRequest([UserMessage(["inspect", ImagesUserMessage([image])])])
    plain = ProviderRequest([UserMessage("inspect")])
    assert (
        tracker.count_request_tokens(request) - tracker.count_request_tokens(plain)
        == 4098
    )


def test_unknown_provider_estimates_images_without_counting_a_hash():
    tracker = ContextTrackingProvider(
        StubProvider(), on_context=None, context_id=None, ds4_qwen=False, thinking=False
    )
    image = Image.new("RGB", (64, 64))
    request = ProviderRequest([UserMessage(["inspect", ImagesUserMessage([image])])])
    plain = ProviderRequest([UserMessage("inspect")])
    assert (
        tracker.count_request_tokens(request) - tracker.count_request_tokens(plain)
        == 1026
    )


def test_ds4_thinking_history_distinguishes_empty_calls_from_tool_context():
    messages = [
        UserMessage("one").message_dump(),
        AssistantMessage("two").message_dump(),
        UserMessage("three").message_dump(),
    ]
    plain = render_ds4_qwen_prompt(messages, [], thinking=True)
    assert plain.count("<think>") == 1
    messages[1]["tool_calls"] = []
    assert render_ds4_qwen_prompt(messages, [], thinking=True) == plain

    messages[1] = AssistantMessage(
        "two", tool_calls=[ToolCall("call", FunctionCall("lookup", {}))]
    ).message_dump()
    messages.insert(2, ToolMessage("result", "call", "lookup").message_dump())
    tool_prompt = render_ds4_qwen_prompt(messages, [], thinking=True)
    assert tool_prompt.count("<think>") == 2
    assert "<tool_response>" in tool_prompt


def test_qwen4_reasoning_effort_off_alias_and_ds4_qwen_detection(monkeypatch):
    assert normalize_reasoning_effort(" OFF ") == "none"
    assert not is_thinking_enabled("off")
    assert not is_thinking_enabled("none")
    assert is_thinking_enabled("low")
    assert parse_reasoning_effort("off") == parse_reasoning_effort("none")
    for effort in ("none", "low", "medium", "high", "xhigh"):
        assert parse_reasoning_effort(effort) is not None

    monkeypatch.setattr(config, "model_owners", {})
    config.record_provider_model(
        "qwen4-35b-a3b",
        "http://core.test/v1",
        owner="ds4.c",
        context_length=65536,
    )
    assert config.uses_ds4_qwen_prompt("qwen4-35b-a3b", "http://core.test/v1")
    off_tracker = ContextTrackingProvider.for_agent_turn(
        StubProvider(),
        model="qwen4-35b-a3b",
        base_url="http://core.test/v1",
        api_type="responses",
        reasoning_effort="off",
        context_id="root",
        agent_mode="chat",
        on_context=None,
    )
    none_tracker = ContextTrackingProvider.for_agent_turn(
        StubProvider(),
        model="qwen4-35b-a3b",
        base_url="http://core.test/v1",
        api_type="responses",
        reasoning_effort="none",
        context_id="root",
        agent_mode="chat",
        on_context=None,
    )
    low_tracker = ContextTrackingProvider.for_agent_turn(
        StubProvider(),
        model="qwen4-35b-a3b",
        base_url="http://core.test/v1",
        api_type="responses",
        reasoning_effort="low",
        context_id="root",
        agent_mode="chat",
        on_context=None,
    )
    request = ProviderRequest([UserMessage("hello")])
    assert off_tracker.count_request_tokens(
        request
    ) == none_tracker.count_request_tokens(request)
    assert off_tracker.count_request_tokens(request) > low_tracker.count_request_tokens(
        request
    )
