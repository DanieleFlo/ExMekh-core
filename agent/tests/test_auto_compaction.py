from __future__ import annotations

import base64
from unittest.mock import MagicMock
from xml.etree import ElementTree as ET

import pytest
from exmekh_lib.core.agents.deep_agent import (
    DeepAgentCompactionProgressEvent,
    DeepAgentHistoryCompactionEvent,
)
from exmekh_lib.core.history_compaction.progress import CompactionProgress
from exmekh_lib.core.history_compaction.projection import (
    compaction_spans,
    recent_tool_batch,
)
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.request_budget import (
    ContextBudgetExceededError,
    RequestBudget,
)
from exmekh_lib.core.models.structured_provider_request import StructuredProviderRequest
from exmekh_lib.core.models.system_message import SystemMessage
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.models.user_message import UserMessage
from PIL import Image

from exmekh_agent.config import AppConfig, config
from exmekh_agent.exmekh_bridge.agents import agent_runner
from exmekh_agent.exmekh_bridge.agents.auto_compaction import AutoCompactionPolicy
from exmekh_agent.exmekh_bridge.agents.collector import TurnStreamCollector
from exmekh_agent.exmekh_bridge.agents.event_handlers import DeepAgentTurnEventHandler
from exmekh_agent.exmekh_bridge.agents.sub_agents import SubAgentEventRouter
from exmekh_agent.exmekh_bridge.history.compaction import (
    CompactionActivity,
    HistoryArchive,
    ModelContextCheckpoint,
    replay_model_context,
)
from exmekh_agent.exmekh_bridge.history.conversation_search import search_conversation
from exmekh_agent.exmekh_bridge.history.converter import (
    convert_to_exmekh_messages,
    exmekh_message_to_raw_dict,
)
from exmekh_agent.exmekh_bridge.history.image_input import image_data_url, user_content
from exmekh_agent.exmekh_bridge.history.recorded_output import RecordedToolOutput
from exmekh_agent.exmekh_bridge.history.tool_calls import parse_tool_calls
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    ProviderContextUsage,
    QueuedMessage,
    SubAgentConversation,
)
from exmekh_agent.exmekh_bridge.providers.context_usage import (
    build_compacted_context_messages,
    count_text_tokens,
)
from exmekh_agent.exmekh_bridge.providers.ds4_prompt import render_ds4_qwen_prompt
from exmekh_agent.exmekh_bridge.providers.provider_context import (
    ContextTrackingProvider,
)
from exmekh_agent.state.sub_agent_conversations import apply_sub_agent_event
from exmekh_agent.ui.graph.graph_data import build_graph_data_from_session
from exmekh_agent.ui.history.raw_history_view import build_raw_history_from_session
from tests.capability_fixtures import TEST_CAPABILITIES
from tests.compaction_probe import CompactionProbeProvider
from tests.image_samples import png_bytes


@pytest.fixture
def probe(monkeypatch):
    provider = CompactionProbeProvider()
    monkeypatch.setattr(agent_runner, "LocalProvider", lambda **kwargs: provider)
    monkeypatch.setattr(config, "server_context_lengths", {})
    monkeypatch.setattr(config, "auto_compaction_threshold_percent", 80)
    config.set_model_context_length("compaction-probe", 100000)
    return provider


def run_turn(
    tmp_path,
    session,
    prompt="Start",
    *,
    collector=None,
    sub_events=None,
    image_urls=None,
    **overrides,
):
    collector = collector or TurnStreamCollector()
    options = dict(
        user_prompt=prompt,
        model="compaction-probe",
        base_url=config.base_url,
        api_key="",
        api_type="responses",
        reasoning_effort_str="none",
        agent_mode="deep_agent",
        capabilities_path_str=str(TEST_CAPABILITIES),
        name_hds="main",
        work_root=str(tmp_path),
        agent_context_id=session.id,
        on_token=collector.append_token,
        on_reasoning=collector.append_reasoning,
        on_tool_event=collector.append_tool,
        on_skill_event=collector.append_skill,
        on_context=collector.set_provider_context,
        on_raw_history=collector.set_raw_history,
        on_model_context=collector.set_model_context,
        history=list(session.messages),
        image_urls=image_urls,
        steering=collector.steering,
        sub_agent_history=session.sub_agent_conversations,
        on_sub_agent_event=lambda event: (
            sub_events.append(event) if sub_events is not None else None,
            apply_sub_agent_event(session, event),
        ),
    )
    options.update(overrides)
    result = agent_runner.execute_agent_turn_sync(**options)
    session.messages.extend(
        [
            ChatMessage(role="user", content=prompt, image_urls=image_urls or []),
            collector.build_message(fallback_content=result),
        ]
    )
    return collector


def policy_tracker():
    tracker = MagicMock()

    def budget():
        capacity = config.get_server_context_length("probe", config.base_url)
        return (
            RequestBudget(capacity, lambda request: 0) if capacity is not None else None
        )

    tracker.request_budget.side_effect = budget
    return tracker


@pytest.mark.parametrize(
    "used,expected", [(0, False), (799, False), (800, True), (801, True), (1100, True)]
)
def test_policy_boundary_and_no_repeated_attempts(monkeypatch, used, expected):
    monkeypatch.setattr(
        config, "server_context_lengths", {(config.base_url.rstrip("/"), "probe"): 1000}
    )
    monkeypatch.setattr(config, "auto_compaction_threshold_percent", 80)
    tracker = policy_tracker()
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=used)
    policy = AutoCompactionPolicy(tracker)
    request = ProviderRequest([UserMessage("task")])
    assert policy.before_inference(request) is expected
    # An attempt that raises before applying history must remain retryable.
    assert policy.before_inference(request) is expected
    policy.after_compaction(request)
    assert policy.before_inference(request) is False
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=100)
    assert not policy.before_inference(request)
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=used)
    assert policy.before_inference(request) is expected


def test_compaction_progress_is_published_before_scoring_and_ends_after_work(
    probe, tmp_path
):
    events = []

    def observe(event):
        events.append(event)

    def check_scoring():
        assert events[-1].progress.phase == "scoring"

    probe.on_score = check_scoring
    run_turn(tmp_path, ChatSession(), on_compaction_progress=observe)
    assert events
    assert events[-1].progress.phase == "completed"
    assert events[-1].progress.completed_outputs == events[-1].progress.total_outputs
    assert any(event.progress.active_summary_started_at is not None for event in events)


def test_policy_rearms_only_after_effective_compaction(monkeypatch):
    monkeypatch.setattr(
        config, "server_context_lengths", {(config.base_url.rstrip("/"), "probe"): 1000}
    )
    monkeypatch.setattr(config, "auto_compaction_threshold_percent", 80)
    tracker = policy_tracker()
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=900)
    policy = AutoCompactionPolicy(tracker)
    request = ProviderRequest([UserMessage("task")])
    assert policy.before_inference(request)
    policy.after_compaction(request)
    assert not policy.before_inference(request)
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=100)
    policy.after_compaction(request)
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=900)
    assert policy.before_inference(request)


def test_policy_uses_content_to_rearm_after_restoration_or_edits(monkeypatch):
    monkeypatch.setattr(
        config, "server_context_lengths", {(config.base_url.rstrip("/"), "probe"): 1000}
    )
    tracker = policy_tracker()
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=900)
    policy = AutoCompactionPolicy(tracker)
    parts = ["original task"]
    request = ProviderRequest([UserMessage(parts)])
    policy.after_compaction(request)
    restored = ProviderRequest([UserMessage("original task")])
    assert not policy.before_inference(restored)
    parts[0] = "edited task"
    assert policy.before_inference(request)
    policy.after_compaction(request)
    assert not policy.before_inference(request)
    assert policy.before_inference(
        ProviderRequest([*request.get_messages(), UserMessage("new evidence")])
    )


def test_unknown_endpoint_does_not_reuse_another_servers_limit(monkeypatch):
    monkeypatch.setattr(config, "server_context_lengths", {})
    tracker = policy_tracker()
    assert not AutoCompactionPolicy(tracker).before_inference(
        ProviderRequest([UserMessage("task")])
    )
    tracker.effective_context.assert_not_called()


@pytest.mark.parametrize("threshold", [0, 100, -1, 80.5, True, "80", None])
def test_invalid_threshold_is_rejected_without_partial_updates(threshold):
    with pytest.raises(ValueError):
        AppConfig(auto_compaction_threshold_percent=threshold)
    settings = AppConfig()
    previous = settings.default_model
    with pytest.raises(ValueError):
        settings._apply_updates(
            {"default_model": "changed", "auto_compaction_threshold_percent": threshold}
        )
    assert settings.default_model == previous


def test_settings_roundtrip(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    settings = AppConfig(auto_compaction_threshold_percent=65)
    assert settings.save_to_env(path)
    assert "AUTO_COMPACTION_THRESHOLD_PERCENT=65" in path.read_text()
    monkeypatch.setenv("AUTO_COMPACTION_THRESHOLD_PERCENT", "65")
    assert AppConfig().auto_compaction_threshold_percent == 65


def test_real_client_compacts_and_keeps_raw_graph_and_replay(probe, tmp_path):
    session = ChatSession()
    run_turn(tmp_path, session)
    message = session.messages[-1]
    assert message.model_context is not None
    assert probe.score_requests
    assert "ORIGINAL_1" in str(message.raw_history)
    assert "ORIGINAL_1" not in str(message.model_context.history)
    replay = [
        message.message_dump()
        for message in convert_to_exmekh_messages(session.messages)
    ]
    assert "ORIGINAL_1" not in str(replay)
    assert "compact_history" in str(replay)
    raw, _ = build_raw_history_from_session(session)
    assert "ORIGINAL_1" in str(raw)
    graph = build_graph_data_from_session(session)
    assert "ORIGINAL_1" in str(graph)
    assert "compact_history" in str(graph)
    compactions = [
        node for node in graph.histories[0].nodes if node.kind == "compaction"
    ]
    assert (
        len(compactions)
        == len(probe.score_requests)
        == len(message.model_context.compactions)
    )
    assert build_compacted_context_messages(session) == message.model_context.history
    restored = ChatSession.model_validate_json(session.model_dump_json())
    assert restored.messages[-1].model_context == message.model_context
    assert "ORIGINAL_1" in str(build_raw_history_from_session(restored))
    run_turn(tmp_path, restored, "Continue")
    assert "ORIGINAL_1" not in str(
        [m.message_dump() for m in probe.requests[-3].get_messages()]
    )
    assert "ORIGINAL_1" in str(build_graph_data_from_session(restored))
    restored_raw, _ = build_raw_history_from_session(restored)
    call_ids = [
        call.id
        for item in restored_raw
        for call in parse_tool_calls(item.get("tool_calls")) or []
        if call.get_name() == "mock-tool"
    ]
    assert len(call_ids) == len(set(call_ids)) == 4


def test_no_compaction_below_threshold(probe, tmp_path):
    probe.usage_tokens = 100
    session = ChatSession()
    run_turn(tmp_path, session)
    assert not probe.score_requests
    assert session.messages[-1].model_context is None


def test_policy_rearms_for_new_history_even_when_last_compaction_stayed_over_threshold(
    monkeypatch,
):
    monkeypatch.setattr(
        config, "server_context_lengths", {(config.base_url.rstrip("/"), "probe"): 1000}
    )
    tracker = policy_tracker()
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=900)
    policy = AutoCompactionPolicy(tracker)
    first = ProviderRequest([UserMessage("task")])
    policy.after_compaction(first)
    assert not policy.before_inference(first)
    assert policy.before_inference(
        ProviderRequest([*first.get_messages(), UserMessage("new constraint")])
    )
    assert tracker.request_budget().capacity == 1000
    monkeypatch.setattr(config, "server_context_lengths", {})
    assert tracker.request_budget() is None


def test_compaction_failure_keeps_original_and_stops_before_inference(probe, tmp_path):
    probe.summary_error = RuntimeError("mock summary failed")
    session = ChatSession()
    collector = TurnStreamCollector()
    with pytest.raises(
        RuntimeError, match="Automatic history compaction failed"
    ) as error:
        run_turn(tmp_path, session, collector=collector)
    assert str(error.value.__cause__) == "mock summary failed"
    message = collector.build_message()
    assert message.model_context is None
    assert "ORIGINAL_1" in str(message.raw_history)
    assert len(probe.requests) == 1
    assert len(probe.score_requests) == 1


def test_archive_is_independent_and_handles_repeated_compaction():
    marker = {"role": "assistant", "tool_calls": [{"id": "c1"}]}
    response = {"role": "tool", "tool_call_id": "c1", "content": "summary"}
    checkpoint = ModelContextCheckpoint(
        replacements={"c1": [{"role": "assistant", "content": "original"}]}
    )
    checkpoint.replacements["c2"] = [marker, response]
    expanded = checkpoint.expand([{"role": "assistant", "tool_calls": [{"id": "c2"}]}])
    assert expanded[0]["content"] == "original"
    expanded[0]["content"] = "changed"
    assert checkpoint.replacements["c1"][0]["content"] == "original"


def tool_call(name, arguments, call_id):
    return AssistantMessage(
        None, tool_calls=[ToolCall(call_id, FunctionCall(name, arguments))]
    )


def test_steering_received_during_compaction_precedes_resumed_inference(
    probe, tmp_path
):
    collector = TurnStreamCollector()
    probe.script = [
        tool_call("mock-tool", {"text": "original evidence " * 100}, "work"),
        AssistantMessage("DONE WITH GUIDANCE"),
    ]
    probe.on_score = lambda: collector.steering.send(
        QueuedMessage(text="STEER_PRESERVED")
    )
    session = ChatSession()
    run_turn(tmp_path, session, collector=collector)
    assert "STEER_PRESERVED" in str(
        [m.message_dump() for m in probe.requests[-1].get_messages()]
    )
    assert len(probe.requests) == 2
    assert session.messages[-1].steering_messages[0].text == "STEER_PRESERVED"
    restored = ChatSession.model_validate_json(session.model_dump_json())
    assert "STEER_PRESERVED" in str(build_graph_data_from_session(restored))


def test_child_compaction_keeps_separate_history_and_restores_it(probe, tmp_path):
    command = "printf 'CHILD_ORIGINAL " + "evidence " * 150 + "'"
    probe.script = [
        tool_call(
            "call_sub_agent",
            {"sub_agent": "coding-agent", "text": "Child task"},
            "delegate",
        ),
        tool_call(
            "bash",
            {"command": command},
            "child-work",
        ),
        AssistantMessage("CHILD_DONE"),
        AssistantMessage("ROOT_DONE"),
    ]
    session = ChatSession()
    events = []
    root_progress = []
    run_turn(
        tmp_path,
        session,
        sub_events=events,
        on_compaction_progress=root_progress.append,
        on_request_manual_approval=lambda proposed: proposed == command,
    )
    assert session.messages[-1].content == "ROOT_DONE"
    child = session.sub_agent_conversations[0]
    assert child.messages[-1].model_context is not None
    progress = [
        event.compaction_progress for event in events if event.action == "compaction"
    ]
    assert progress
    assert {event.agent_context_id for event in progress}.isdisjoint(
        event.agent_context_id for event in root_progress
    )
    assert any(
        isinstance(activity, CompactionActivity)
        for activity in child.messages[-1]
        .execution_timeline(include_stream=True)
        .root_activity()
    )
    assert "CHILD_ORIGINAL" in str(child.raw_history)
    assert "CHILD_ORIGINAL" not in str(child.replay_history())
    graph = build_graph_data_from_session(session)
    assert len(graph.histories) == 2
    assert "CHILD_ORIGINAL" in str(graph)
    assert any(node.kind == "compaction" for node in graph.histories[1].nodes)
    restored = ChatSession.model_validate_json(session.model_dump_json())
    assert (
        restored.sub_agent_conversations[0].replay_history() == child.replay_history()
    )
    probe.script = [
        tool_call(
            "call_sub_agent",
            {"sub_agent": "coding-agent", "text": "Child again"},
            "delegate2",
        ),
        AssistantMessage("CHILD_AGAIN"),
        AssistantMessage("ROOT_AGAIN"),
    ]
    run_turn(tmp_path, restored, "Continue")
    assert "CHILD_ORIGINAL" not in str(
        [m.message_dump() for m in probe.requests[-2].get_messages()]
    )
    assert "CHILD_ORIGINAL" in str(build_graph_data_from_session(restored))


def test_nested_skills_keep_original_outputs_after_compaction_and_reload(
    probe, tmp_path
):
    probe.script = [
        tool_call("mock-skill", {}, "open"),
        tool_call(
            "mock-sub-tool", {"text": "PARENT_ORIGINAL " + "evidence " * 150}, "parent"
        ),
        tool_call("nested-skill", {}, "nested-open"),
        tool_call(
            "nested-sub-tool",
            {"text": "NESTED_ORIGINAL " + "evidence " * 150},
            "nested-work",
        ),
        tool_call("exit_agent", {"text": "nested done", "items": []}, "nested-exit"),
        tool_call("exit_agent", {"text": "parent done", "items": []}, "parent-exit"),
        AssistantMessage("ROOT_DONE"),
    ]
    session = ChatSession()
    run_turn(tmp_path, session)
    assert session.messages[-1].content == "ROOT_DONE"
    restored = ChatSession.model_validate_json(session.model_dump_json())
    message = restored.messages[-1]
    assert message.model_context is not None
    timeline = message.execution_timeline(include_stream=True)
    skills = {node.path: node for root in message.skills for node in root.iter_nodes()}
    for opening_id in ("open", "nested-open"):
        prompt = message.skill_prompt_for_call(opening_id)
        opening_request = next(
            part
            for request in probe.requests
            for part in request.get_messages()
            if isinstance(part, ToolMessage) and part.get_tool_call_id() == opening_id
        )
        assert prompt == opening_request.get_message()
    nested_records = [
        record for record in message.model_context.compactions if record.depth > 0
    ]
    assert nested_records
    for record in nested_records:
        assert record.duration_seconds is not None
        assert record.completed_summaries is not None
        assert any(
            isinstance(activity, CompactionActivity) and activity.id == record.id
            for activity in timeline.skill_activity(skills[record.skill_path])
        )
    graph = build_graph_data_from_session(restored)
    raw = build_raw_history_from_session(restored)
    assert "PARENT_ORIGINAL" in str(raw)
    assert "NESTED_ORIGINAL" in str(raw)
    assert "NESTED_ORIGINAL" in str(graph)
    assert any(
        node.kind == "compaction" and node.depth > 0
        for node in graph.histories[0].nodes
    )


def test_final_provider_usage_is_restored_before_the_next_turn(probe, tmp_path):
    probe.rounds = 0
    # The next turn must have useful material to shrink, beyond wrapper overhead.
    probe.script = [AssistantMessage("Detailed evidence from the first turn. " * 80)]
    session = ChatSession()
    run_turn(tmp_path, session)
    assert session.messages[-1].model_context is None
    probe.script = [AssistantMessage("Done")]
    run_turn(tmp_path, session, "Next")
    assert probe.summary_requests
    assert session.messages[-1].model_context is not None


def test_nonshrinking_compaction_preserves_the_short_previous_answer(probe, tmp_path):
    probe.rounds = 0
    session = ChatSession()
    run_turn(tmp_path, session)
    previous_answer = session.messages[-1].content
    run_turn(tmp_path, session, "Next")
    assert not probe.summary_requests
    assert session.messages[-1].model_context is None
    assert any(
        message.get_message() == previous_answer
        for message in probe.requests[-1].get_messages()
    )


def test_original_output_is_readable_after_serialization_and_new_runtime(
    probe, tmp_path
):
    session = ChatSession()
    run_turn(tmp_path, session)
    first = next(
        item
        for item in session.messages[-1].raw_history
        if item.get("role") == "tool" and item.get("tool_call_id") == "probe-1"
    )
    output_id = RecordedToolOutput.parse(first["content"]).id
    restored = ChatSession.model_validate_json(session.model_dump_json())
    probe.usage_tokens = 0
    probe.script = [
        tool_call("read_tool_output", {"output_id": output_id}, "read-old"),
        AssistantMessage("READ_OK"),
    ]
    run_turn(tmp_path, restored, "Read original")
    assert "ORIGINAL_1" in restored.messages[-1].output_for_call("read-old")
    assert restored.messages[-1].content == "READ_OK"


def test_compaction_uses_request_estimate_without_provider_totals(probe, tmp_path):
    probe.usage_tokens = 0
    estimator = ContextTrackingProvider(
        probe, on_context=None, context_id=None, ds4_qwen=False, thinking=False
    )

    def limit_after_first_request(request):
        if len(probe.requests) == 1:
            config.set_model_context_length(
                "compaction-probe",
                estimator.estimate_context(request).prompt_tokens + 2500,
            )

    probe.on_request = limit_after_first_request
    session = ChatSession()
    run_turn(tmp_path, session)
    assert probe.score_requests


def test_threshold_change_is_applied_at_next_boundary(probe, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "auto_compaction_threshold_percent", 80)
    probe.on_request = lambda request: setattr(
        config, "auto_compaction_threshold_percent", 95
    )
    session = ChatSession()
    run_turn(tmp_path, session)
    assert not probe.score_requests


def test_scoring_failure_preserves_the_uncompacted_context(probe, tmp_path):
    def fail():
        raise ValueError("Invalid mock scores")

    probe.on_score = fail
    session = ChatSession()
    collector = TurnStreamCollector()
    with pytest.raises(
        RuntimeError, match="Automatic history compaction failed"
    ) as error:
        run_turn(tmp_path, session, collector=collector)
    assert str(error.value.__cause__) == "Invalid mock scores"
    message = collector.build_message()
    assert message.model_context is None
    assert "ORIGINAL_1" in str(message.raw_history)
    assert len(probe.requests) == 1


def test_user_image_survives_compaction_archive_and_replay(probe, tmp_path):
    image_url = "data:image/png;base64," + base64.b64encode(png_bytes()).decode()
    session = ChatSession()
    run_turn(tmp_path, session, image_urls=[image_url])
    restored = ChatSession.model_validate_json(session.model_dump_json())
    checkpoint = restored.messages[-1].model_context
    assert image_url in str(checkpoint.history)
    assert image_url in str(restored.messages[-1].raw_history)
    replay = convert_to_exmekh_messages(restored.messages)
    assert image_url in str(exmekh_message_to_raw_dict(replay[0]))


def test_checkpoint_without_raw_observer_includes_the_final_answer(probe, tmp_path):
    session = ChatSession()
    run_turn(tmp_path, session, on_raw_history=None)
    assert (
        session.messages[-1].model_context.history[-1]["content"]
        == "COMPACTION_OK: Start"
    )


def test_failing_checkpoint_observer_does_not_lose_the_raw_archive(
    probe, tmp_path, caplog
):
    def fail(context):
        raise RuntimeError("observer failed")

    session = ChatSession()
    run_turn(tmp_path, session, on_model_context=fail)
    assert session.messages[-1].content == "COMPACTION_OK: Start"
    assert "ORIGINAL_1" in str(session.messages[-1].raw_history)
    assert "Unable to publish model context" in caplog.text


def test_explicit_compaction_without_a_tracking_provider(probe, tmp_path, monkeypatch):
    constructor = agent_runner.DeepAgent

    def explicit_policy_agent(**kwargs):
        agent = constructor(**kwargs)
        agent.root_node.set_history_compaction_policy(
            MagicMock(before_inference=lambda request: True)
        )
        return agent

    monkeypatch.setattr(config, "server_context_lengths", {})
    monkeypatch.setattr(agent_runner, "DeepAgent", explicit_policy_agent)
    session = ChatSession()
    run_turn(tmp_path, session, on_context=None, steering=None)
    assert session.messages[-1].model_context is not None
    assert "ORIGINAL_1" in str(session.messages[-1].raw_history)


def test_context_count_includes_new_messages_after_a_saved_checkpoint():
    checkpoint = ModelContextCheckpoint(
        history=[
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "old"},
        ]
    )
    session = ChatSession(
        messages=[
            ChatMessage(role="assistant", model_context=checkpoint),
            ChatMessage(role="user", content="new input"),
            ChatMessage(role="assistant", content="new answer"),
            ChatMessage(role="system", content="display metadata"),
        ]
    )
    result = build_compacted_context_messages(session)
    assert result[:2] == checkpoint.history
    assert result[2]["content"] == "new input"
    assert result[3]["content"] == "new answer"
    assert "display metadata" not in str(result)

    result[0]["content"] = "mutated view"
    assert checkpoint.history[0]["content"] == "instructions"


def test_child_replay_keeps_the_suffix_after_a_saved_checkpoint():
    checkpoint = ModelContextCheckpoint(
        history=[{"role": "user", "content": "earlier compact context"}]
    )
    child = SubAgentConversation(
        path="/child",
        messages=[
            ChatMessage(role="assistant", model_context=checkpoint),
            ChatMessage(role="user", content="new question"),
            ChatMessage(role="assistant", content="new answer"),
        ],
    )
    replay = child.replay_history()
    assert [m.get_message() for m in convert_to_exmekh_messages(replay)] == [
        "earlier compact context",
        "new question",
        "new answer",
    ]
    replay[0]["content"] = "changed"
    assert (
        child.messages[0].model_context.history[0]["content"]
        == "earlier compact context"
    )


def test_archive_owns_replacement_data_and_turn_boundaries():
    archive = HistoryArchive()
    assert archive.checkpoint() is None
    archive.begin_turn([{"role": "user", "content": "earlier question"}])
    assert archive.update([]) == []
    originals = {"summary": [{"role": "assistant", "content": "original body"}]}
    archive.record_compaction(originals)
    originals["summary"][0]["content"] = "external mutation"
    compact = [
        {"role": "user", "content": "earlier question"},
        {"role": "user", "content": "new question"},
        {"role": "assistant", "tool_calls": [{"id": "summary"}]},
    ]
    expanded = archive.update(compact)
    assert expanded[2]["content"] == "original body"
    assert archive.checkpoint().turn_start == 2
    compact[1]["content"] = "mutated input"
    snapshot = archive.checkpoint()
    assert snapshot.history[1]["content"] == "new question"
    snapshot.history.clear()
    assert archive.checkpoint().history
    archive.begin_turn()
    assert archive.checkpoint().turn_start is None
    assert replay_model_context([]) is None


def test_collector_owns_the_checkpoint_received_from_the_runtime():
    collector = TurnStreamCollector()
    checkpoint = ModelContextCheckpoint(history=[{"role": "user", "content": "task"}])
    collector.set_model_context(checkpoint)
    checkpoint.history.clear()
    assert collector.snapshot_message().model_context.history[0]["content"] == "task"


@pytest.mark.parametrize("context_id", ["root", "child"])
@pytest.mark.parametrize("observe", [False, True])
def test_ds4_tracks_scope_checkpoints_independently_of_ui(probe, context_id, observe):
    observations = []
    probe.script = [tool_call("some-skill", {}, "open"), AssistantMessage("done")]
    tracker = ContextTrackingProvider(
        probe,
        on_context=observations.append if observe else None,
        context_id="root",
        ds4_qwen=True,
        thinking=False,
    )
    messages = [SystemMessage("instructions"), UserMessage("task")]
    response = tracker.call(
        ProviderRequest(
            messages,
            extra={
                "agentic": {
                    "agent_context_id": context_id,
                    "allowed_skills": ["some-skill"],
                }
            },
        )
    )
    returning = ProviderRequest(
        [*messages, response, ToolMessage("closed", "open", "some-skill")],
        extra={
            "agentic": {
                "agent_context_id": context_id,
                "skill_call_id": "open",
                "operation": "return",
                "allowed_skills": [],
            }
        },
    )
    assert tracker.estimate_context(returning).closure_tokens_ready
    if not observe or context_id == "child":
        assert not observations


def test_legacy_skill_archive_without_transcript_keeps_its_metadata():
    tree = [{"skill": "legacy", "children": [{"skill": "nested", "history": []}]}]
    assert ModelContextCheckpoint().expand_tree(tree) == tree


def test_estimated_saved_usage_does_not_become_authoritative(probe):
    tracker = ContextTrackingProvider(
        probe, on_context=None, context_id="root", ds4_qwen=False, thinking=False
    )
    tracker.restore_context_usage("root", ProviderContextUsage(prompt_tokens=123))
    request = ProviderRequest(
        [UserMessage("task")], extra={"agentic": {"agent_context_id": "root"}}
    )
    assert tracker.last_context_total(request) == 0


def test_compaction_event_is_optional_for_event_observers():
    on_tool = MagicMock()
    handler = DeepAgentTurnEventHandler(
        SubAgentEventRouter(None), lambda _: None, lambda *_: None, on_tool, None, None
    )
    handler.handle(
        DeepAgentCompactionProgressEvent(
            depth=0,
            skill_path="/",
            agent_context_id="root",
            progress=CompactionProgress("op", 0),
        )
    )
    handler.handle(
        DeepAgentHistoryCompactionEvent(
            depth=0, skill_path="/", history=[], history_tree=[], replaced_history={}
        )
    )
    on_tool.assert_not_called()


@pytest.mark.parametrize("context_id", ["root", "child"])
@pytest.mark.parametrize("with_user", [True, False])
def test_ds4_preflight_is_stable_and_does_not_change_the_sent_prompt(
    probe, context_id, with_user
):
    observations = []
    tracker = ContextTrackingProvider(
        probe,
        on_context=observations.append,
        context_id="root",
        ds4_qwen=True,
        thinking=False,
    )
    messages = [SystemMessage("instructions")]
    if with_user:
        messages.append(UserMessage("task"))
    request = ProviderRequest(
        messages,
        extra={
            "agentic": {
                "agent_context_id": context_id,
                "allowed_tools": [],
                "allowed_skills": [],
            }
        },
    )
    first = tracker.estimate_context(request).prompt_tokens
    assert first == count_text_tokens(
        render_ds4_qwen_prompt(
            [message.message_dump() for message in messages], [], thinking=False
        )
    )
    assert tracker.estimate_context(request).prompt_tokens == first
    if with_user:
        tracker.call(request)
        assert tracker.estimate_context(request).prompt_tokens == first
        if context_id == "root":
            assert observations[0].prompt_tokens == first
        else:
            assert not observations


def test_compaction_publishes_preflight_context_before_scoring(
    probe, tmp_path, monkeypatch
):
    observed_during_scoring = []
    contexts = []
    probe.usage_tokens = 100
    probe.script = [
        tool_call("mock-tool", {"text": "large evidence " * 400}, "work"),
        AssistantMessage("DONE"),
    ]

    def record_before_score():
        observed_during_scoring.append(contexts[-1].prompt_tokens)

    probe.on_score = record_before_score
    estimator = ContextTrackingProvider(
        probe, on_context=None, context_id=None, ds4_qwen=False, thinking=False
    )

    def tighten_limit(request):
        if len(probe.requests) == 1:
            config.set_model_context_length(
                "compaction-probe",
                estimator.estimate_context(request).prompt_tokens + 3700,
            )

    probe.on_request = tighten_limit
    session = ChatSession()
    collector = TurnStreamCollector()
    run_turn(
        tmp_path,
        session,
        collector=collector,
        on_context=lambda usage: (
            contexts.append(usage),
            collector.set_provider_context(usage),
        ),
    )
    assert observed_during_scoring
    assert observed_during_scoring[0] * 100 >= (
        config.get_server_context_length("compaction-probe", config.base_url)
        * config.auto_compaction_threshold_percent
    )


def test_policy_publishes_higher_last_context_total_and_clears_closure_flag(
    probe, monkeypatch
):
    monkeypatch.setattr(
        config, "server_context_lengths", {(config.base_url.rstrip("/"), "probe"): 1000}
    )
    monkeypatch.setattr(config, "auto_compaction_threshold_percent", 80)
    observations = []
    tracker = ContextTrackingProvider(
        probe,
        on_context=observations.append,
        context_id="root",
        ds4_qwen=False,
        thinking=False,
        request_capacity=lambda: config.get_server_context_length(
            "probe", config.base_url
        ),
    )
    tracker.restore_context_usage(
        "root", ProviderContextUsage(prompt_tokens=800, completion_tokens=50)
    )
    policy = AutoCompactionPolicy(tracker)
    request = ProviderRequest(
        [UserMessage("task")],
        extra={"agentic": {"agent_context_id": "root"}},
    )
    assert policy.before_inference(request)
    assert observations[-1].prompt_tokens == 850

    tracker.publish_context(
        request,
        ProviderContextUsage(
            prompt_tokens=900, return_call_id="open", closure_tokens_ready=True
        ),
    )
    assert observations[-1].prompt_tokens == 900
    assert not observations[-1].closure_tokens_ready

    child_request = ProviderRequest(
        [UserMessage("task")],
        extra={"agentic": {"agent_context_id": "child"}},
    )
    before_count = len(observations)
    tracker.publish_context(child_request, ProviderContextUsage(prompt_tokens=900))
    assert len(observations) == before_count


def test_skill_return_does_not_inherit_inner_skill_context_total(probe, monkeypatch):
    monkeypatch.setattr(
        config, "server_context_lengths", {(config.base_url.rstrip("/"), "probe"): 1000}
    )
    monkeypatch.setattr(config, "auto_compaction_threshold_percent", 80)
    tracker = ContextTrackingProvider(
        probe,
        on_context=None,
        context_id="root",
        ds4_qwen=False,
        thinking=False,
        request_capacity=lambda: config.get_server_context_length(
            "probe", config.base_url
        ),
    )
    tracker.restore_context_usage(
        "root", ProviderContextUsage(prompt_tokens=850, completion_tokens=50)
    )
    policy = AutoCompactionPolicy(tracker)
    returning = ProviderRequest(
        [UserMessage("short return")],
        extra={
            "agentic": {
                "agent_context_id": "root",
                "operation": "return",
                "skill_call_id": "open",
            }
        },
    )
    assert tracker.last_context_total(returning) == 0
    assert not policy.before_inference(returning)

    # Even if the provider omits usage on the return call, the stale inner-skill
    # total must be cleared before the following outer-scope request.
    monkeypatch.setattr(
        probe,
        "call",
        lambda _request: ProviderResponse(AssistantMessage("outer reply"), usage=None),
    )
    tracker.call(returning)
    outer_next = ProviderRequest(
        [UserMessage("next outer turn")],
        extra={"agentic": {"agent_context_id": "root"}},
    )
    assert tracker.last_context_total(outer_next) == 0
    assert not policy.before_inference(outer_next)


def test_optional_scoring_budget_failure_admits_original_prompt(
    probe, tmp_path, monkeypatch
):
    original_count = ContextTrackingProvider.count_request_tokens

    def count(tracker, request):
        if isinstance(request, StructuredProviderRequest):
            return 100000
        return original_count(tracker, request)

    monkeypatch.setattr(ContextTrackingProvider, "count_request_tokens", count)
    probe.script = [
        tool_call("mock-tool", {"text": "evidence " * 200}, "work"),
        AssistantMessage("DONE"),
    ]
    session = ChatSession()
    run_turn(tmp_path, session)
    assert session.messages[-1].content == "DONE"
    assert len(probe.requests) == 2
    assert not probe.score_requests
    assert session.messages[-1].model_context is None
    assert any(
        "evidence" in str(message.get_message())
        for message in probe.requests[-1].get_messages()
    )


@pytest.mark.parametrize("change_during_scoring", [False, True])
def test_capacity_drop_cannot_send_an_oversized_continuation(
    probe, tmp_path, change_during_scoring
):
    probe.script = [
        tool_call("mock-tool", {"text": "original evidence " * 1000}, "work"),
        AssistantMessage("DONE"),
    ]

    def tighten():
        config.set_model_context_length("compaction-probe", 5500)

    if change_during_scoring:
        probe.on_score = tighten
    else:
        probe.on_request = lambda request: (
            tighten() if len(probe.requests) == 1 else None
        )
    session = ChatSession()
    with pytest.raises(RuntimeError) as error:
        run_turn(tmp_path, session)
    assert isinstance(error.value, ContextBudgetExceededError) or isinstance(
        error.value.__cause__, ContextBudgetExceededError
    )
    assert len(probe.requests) == 1
    tracker = ContextTrackingProvider(
        probe, on_context=None, context_id=None, ds4_qwen=False, thinking=False
    )
    budget = RequestBudget(5500, tracker.count_request_tokens)
    assert all(budget.fits(request) for request in probe.summary_requests)


def test_switching_model_does_not_restore_the_previous_usage(probe, tmp_path):
    probe.script = [AssistantMessage("Long previous evidence. " * 80)]
    session = ChatSession()
    run_turn(tmp_path, session)
    saved = ChatSession.model_validate_json(session.model_dump_json())
    assert saved.messages[-1].context_usage.authoritative_total == 85020
    config.set_model_context_length("other-model", 16384)
    probe.usage_tokens = 100
    probe.script = [AssistantMessage("DONE")]
    run_turn(tmp_path, saved, "Continue", model="other-model")
    assert not probe.summary_requests
    assert saved.messages[-1].model_context is None


def _provider_image_sizes(messages):
    return [
        part.size
        for message in messages
        if isinstance(message, UserMessage)
        for part in message.iter_content_parts()
        if isinstance(part, Image.Image)
    ]


def test_steering_image_replays_from_the_compaction_checkpoint(probe, tmp_path):
    url = image_data_url(Image.new("RGB", (9, 17), "red"))
    collector = TurnStreamCollector()
    probe.script = [
        tool_call("mock-tool", {"text": "original evidence " * 600}, "work"),
        AssistantMessage("DONE"),
    ]
    accepted = []
    probe.on_score = lambda: accepted.append(
        collector.steering.send(QueuedMessage(text="Look at this", image_urls=[url]))
    )
    session = ChatSession()
    run_turn(tmp_path, session, collector=collector)
    restored = ChatSession.model_validate_json(session.model_dump_json())
    saved = restored.messages[-1]
    assert accepted == [True]
    assert url in str(saved.model_context.history)
    assert url in str(saved.raw_history)
    assert _provider_image_sizes(probe.requests[-1].get_messages()) == [(9, 17)]
    assert _provider_image_sizes(convert_to_exmekh_messages(restored.messages)) == [
        (9, 17)
    ]


@pytest.mark.parametrize("legacy_checkpoint", [False, True])
def test_same_rgb_bytes_replay_with_original_geometry(
    probe, tmp_path, legacy_checkpoint
):
    pixels = bytes(range(192)) * 2
    shapes = [(8, 16), (16, 8)]
    urls = [image_data_url(Image.frombytes("RGB", shape, pixels)) for shape in shapes]
    session = ChatSession()
    for url in urls:
        run_turn(tmp_path, session, "same", image_urls=[url])
    assert _provider_image_sizes(probe.requests[-1].get_messages()) == shapes
    checkpoint = session.messages[-1].model_context
    if legacy_checkpoint:
        checkpoint.format_version = 1
        for item in checkpoint.history:
            if item["role"] == "user":
                item["content"] = [
                    {"type": "text", "text": "same"},
                    {"type": "image_url", "image_url": {"url": urls[-1]}},
                ]
    restored = ChatSession.model_validate_json(session.model_dump_json())
    assert (
        _provider_image_sizes(convert_to_exmekh_messages(restored.messages)) == shapes
    )


def test_different_image_geometries_have_distinct_compact_identities():
    rgb_bytes = bytes(384)
    urls = [
        image_data_url(Image.frombytes("RGB", shape, rgb_bytes))
        for shape in ((8, 16), (16, 8))
    ]
    identities = [
        UserMessage(user_content("same", [url])).message_dump() for url in urls
    ]
    assert identities[0] != identities[1]


def test_tool_reserve_is_soft_bounded_and_scoped_to_current_turn(monkeypatch):
    monkeypatch.setattr(config, "auto_compaction_threshold_percent", 90)
    tracker = MagicMock()
    tracker.request_budget.return_value = RequestBudget(8192, lambda request: 0)
    policy = AutoCompactionPolicy(tracker)
    task = UserMessage("Write the file")
    call = tool_call("mock-tool", {"text": "line\n" * 2048}, "large")
    result = ToolMessage("done", "large", "mock-tool")
    request = ProviderRequest([task, call, result])
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=6143)
    assert not policy.before_inference(request)
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=6144)
    assert policy.before_inference(request)
    policy.after_compaction(request)
    assert not policy.before_inference(request)
    assert not policy.before_inference(
        ProviderRequest([task, call, result, UserMessage("new")])
    )
    assert tracker.request_budget().prompt_limit == 7168


def test_recent_parallel_tool_batch_survives_as_a_unit():
    history = [
        UserMessage("task"),
        tool_call("mock-tool", {"text": "old"}, "older"),
        ToolMessage("prior evidence", "older", "mock-tool"),
        AssistantMessage(
            None,
            tool_calls=[
                ToolCall("first", FunctionCall("mock-tool", {"text": "a"})),
                ToolCall("second", FunctionCall("mock-tool", {"text": "b"})),
            ],
        ),
        ToolMessage("b", "second", "mock-tool"),
        ToolMessage("a", "first", "mock-tool"),
        UserMessage("steering"),
    ]
    protected = recent_tool_batch(history, ())
    assert [
        (span.start, span.end) for span in compaction_spans(history, protected)
    ] == [(1, 3)]
    assert not recent_tool_batch(history, (1,))
    assert not recent_tool_batch(history, (3,))
    with pytest.raises(ValueError):
        recent_tool_batch(history[:5], ())


def test_history_tool_finds_original_call_after_compaction_and_restore(probe, tmp_path):
    session = ChatSession()
    run_turn(tmp_path, session)
    restored = ChatSession.model_validate_json(session.model_dump_json())
    probe.usage_tokens = 0
    probe.script = [
        tool_call("get_execution_history", {"query": "PRobe-1"}, "recall"),
        tool_call("get_execution_history", {}, "overview"),
        AssistantMessage("RECALLED"),
    ]
    run_turn(tmp_path, restored, "Find the earlier invocation")
    answer = restored.messages[-1]
    result = answer.output_for_call("recall")
    assert "conversation-matches" in result
    assert "mock-tool probe-1" in result
    assert "ORIGINAL_1" not in result
    assert "execution-history" in answer.output_for_call("overview")


def test_conversation_search_stops_at_lookahead_and_ignores_recursive_marker():
    marker = tool_call("compact_history", {}, "saved")
    archive = HistoryArchive(
        ModelContextCheckpoint(
            replacements={
                "saved": [
                    marker.message_dump(),
                    {"role": "assistant", "content": "needle one"},
                    {"role": "assistant", "content": "needle two"},
                ]
            }
        )
    )

    class Unreachable(UserMessage):
        def iter_content_parts(self):
            raise AssertionError("search consumed a later page")

    page = ET.fromstring(
        search_conversation(
            archive, [marker, Unreachable(["later"])], "needle", None, 1
        ).content
    )
    assert page.findtext("match/excerpt") == "needle one"
    assert page.findtext("next-position") == "2"


def test_conversation_search_filters_private_content_and_pages_literal_matches():
    archive = HistoryArchive(
        ModelContextCheckpoint(
            replacements={
                "saved": [
                    {
                        "role": "assistant",
                        "content": "first <x> & [needle]",
                        "reasoning_content": "private [needle]",
                    },
                    {"role": "tool", "content": "secret result [needle]"},
                ],
                "unreachable": [{"role": "assistant", "content": "unrelated [needle]"}],
            }
        )
    )
    messages = [
        SystemMessage("system [needle]"),
        UserMessage(["hello [NEEDLE]"]),
        tool_call("compact_history", {}, "saved"),
        tool_call("bash", {"command": "echo [needle]\n" + "x" * 150 + "secret"}, "cmd"),
        ToolMessage("private [needle]", "cmd", "bash"),
        tool_call("get_execution_history", {"query": "[needle]"}, "search"),
    ]
    page = ET.fromstring(
        search_conversation(archive, messages, "[needle]", None, 2).content
    )
    assert [item.get("role") for item in page.findall("match")] == ["user", "assistant"]
    assert page.findall("match")[1].findtext("excerpt") == "first <x> & [needle]"
    assert page.findtext("next-position") == "3"
    last = ET.fromstring(
        search_conversation(archive, messages, "[needle]", 3, 2).content
    )
    assert len(last.findall("match")) == 1
    assert last.findtext("match/excerpt").startswith("bash cmd echo [needle]")
    assert "secret" not in last.findtext("match/excerpt")
    assert last.find("next-position") is None


def test_small_and_synthetic_calls_do_not_trigger_early_compaction(monkeypatch):
    monkeypatch.setattr(config, "auto_compaction_threshold_percent", 90)
    tracker = MagicMock()
    tracker.request_budget.return_value = RequestBudget(8192, lambda request: 0)
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=6200)
    policy = AutoCompactionPolicy(tracker)
    request = ProviderRequest(
        [
            UserMessage("task"),
            AssistantMessage("short note"),
            tool_call("mock-tool", {}, "tiny"),
            ToolMessage("ok", "tiny", "mock-tool"),
            tool_call("compact_history", {"text": "line\n" * 2048}, "saved"),
            ToolMessage("handoff", "saved", "compact_history"),
        ]
    )
    assert not policy.before_inference(request)


def test_child_search_does_not_read_the_parent_log(probe, tmp_path):
    probe.usage_tokens = 0
    probe.script = [
        tool_call(
            "call_sub_agent",
            {"sub_agent": "coding-agent", "text": "child keyword"},
            "child",
        ),
        tool_call("get_execution_history", {"query": "keyword"}, "lookup"),
        AssistantMessage("child reply"),
        AssistantMessage("done"),
    ]
    session = ChatSession()
    run_turn(tmp_path, session, "parent keyword")
    observed = next(
        message.get_message()
        for request in probe.requests
        for message in request.get_messages()
        if isinstance(message, ToolMessage) and message.get_tool_call_id() == "lookup"
    )
    assert "child keyword" in observed
    assert "parent keyword" not in observed


def test_search_handles_missing_command_and_no_matches():
    messages = [tool_call("bash", {}, "missing")]
    result = search_conversation(HistoryArchive(), messages, "absent", None, 2)
    assert ET.fromstring(result.content).find("match") is None


def test_context_before_first_user_keeps_original_threshold(monkeypatch):
    monkeypatch.setattr(config, "auto_compaction_threshold_percent", 90)
    tracker = MagicMock()
    tracker.request_budget.return_value = RequestBudget(8192, lambda request: 0)
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=7372)
    policy = AutoCompactionPolicy(tracker)
    request = ProviderRequest([SystemMessage("initial context")])
    assert not policy.before_inference(request)
    tracker.effective_context.return_value = ProviderContextUsage(prompt_tokens=7373)
    assert policy.before_inference(request)


def test_threshold_protects_latest_round_in_model_request(probe, tmp_path):
    probe.usage_tokens = 100

    def reach_threshold(request):
        if len(probe.requests) == 2:
            probe.usage_tokens = 85000

    probe.on_request = reach_threshold
    session = ChatSession()
    run_turn(tmp_path, session)
    assert len(probe.requests) == 3
    visible = str([msg.message_dump() for msg in probe.requests[-1].get_messages()])
    assert "ORIGINAL_2" in visible
    assert "ORIGINAL_1" not in visible
    assert "ORIGINAL_1" in session.model_dump_json()
