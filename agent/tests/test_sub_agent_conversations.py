from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from exmekh_lib.config.file_editing import FILE_EDIT_FORMAT
from exmekh_lib.core.agents.deep_agent import (
    DeepAgentExecutionEvent,
    DeepAgentExecutionEventType,
)
from exmekh_lib.core.agents.node import Node
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.provider_stream_event import (
    ProviderStreamEvent,
    ProviderStreamEventType,
)

from exmekh_agent.exmekh_bridge.agents.agent_runner import execute_agent_turn_sync
from exmekh_agent.exmekh_bridge.agents.collector import TurnStreamCollector
from exmekh_agent.exmekh_bridge.agents.sub_agents import (
    ObservedNode,
    SubAgentEvent,
    SubAgentEventRouter,
)
from exmekh_agent.exmekh_bridge.history.compaction import ModelContextCheckpoint
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    ContentBlock,
    SkillNode,
    SubAgentConversation,
    ToolEvent,
)
from exmekh_agent.exmekh_bridge.models.inference_timing import InferenceTiming
from exmekh_agent.state.sub_agent_conversations import apply_sub_agent_event
from exmekh_agent.ui.chat.chat_view import ChatViewComponent
from tests.mock_client import MockProvider


def test_out_of_order_sub_agent_exit_preserves_the_active_routing_stack() -> None:
    router = SubAgentEventRouter(None)
    parent = MagicMock(spec=ObservedNode)
    child = MagicMock(spec=ObservedNode)
    event = MagicMock()
    router.enter(parent)
    router.enter(child)
    with pytest.raises(RuntimeError, match="out of order"):
        router.leave(parent)
    assert router.route(event)
    child.forward_stream_event.assert_called_once_with(event)
    parent.forward_stream_event.assert_not_called()

    router.leave(child)
    assert router.route(event)
    parent.forward_stream_event.assert_called_once_with(event)
    router.leave(parent)
    assert not router.route(event)
    with pytest.raises(RuntimeError, match="out of order"):
        router.leave(child)


@pytest.mark.parametrize("observe_root", [True, False])
def test_inference_timing_follows_the_active_conversation(observe_root: bool) -> None:
    session = ChatSession()
    states = []

    def record(event: SubAgentEvent) -> None:
        conversation = apply_sub_agent_event(session, event)
        latest = conversation.latest_message()
        if event.action == "timing":
            assert latest is not None
            assert latest.inference_timing == event.timing
            assert "inference_timing" not in latest.model_dump()
            states.append((event.path, latest.inference_timing))

    root_timings = []
    router = SubAgentEventRouter(
        record, on_root_timing=root_timings.append if observe_root else None
    )
    observe = router.observe_timing
    prefill = InferenceTiming("prefill", 125.0, 25)
    decode = InferenceTiming("decode", 42.0)
    parent = ObservedNode(path="/worker", event_router=router, name_hds="worker")
    child = ObservedNode(path="/worker/nested", event_router=router, name_hds="nested")

    def run(node, _prompt):
        if node is parent:
            observe(prefill)
            child.run("Nested request")
            observe(decode)
        else:
            observe(prefill)
            observe(None)
        return MagicMock(history=[], get_message=lambda: "Done")

    observe(prefill)
    with patch.object(Node, "run", autospec=True, side_effect=run):
        parent.run("Worker request")
    observe(decode)
    assert states == [
        ("/worker", prefill),
        ("/worker/nested", prefill),
        ("/worker/nested", None),
        ("/worker", decode),
    ]
    assert root_timings == ([prefill, decode] if observe_root else [])
    assert all(
        conversation.messages[-1].inference_timing is None
        for conversation in session.sub_agent_conversations
    )


def test_tool_timing_ends_at_the_start_of_a_new_invocation() -> None:
    message = ChatMessage(role="assistant", timestamp=10, is_streaming=True)
    running = ToolEvent(tool_name="lookup", tool_call_id="first", status="running")
    message.add_tool_event(running)
    message.append_reasoning("Choose a tool", timestamp=10)
    preparing = InferenceTiming("tool", 20)
    message.observe_inference_timing(preparing, now=12)
    assert message.reasoning_blocks[-1].end_time == 12

    waiting = InferenceTiming("tool", None, awaiting_tool=True)
    message.observe_inference_timing(waiting, now=13)
    message.add_tool_event(running)
    assert message.inference_timing == waiting
    assert message.reasoning_blocks[-1].end_time == 12

    message.add_tool_event(
        ToolEvent(tool_name="lookup", tool_call_id="second", status="running")
    )
    assert message.inference_timing is None

    message.finish("completed", now=15)
    assert message.elapsed_seconds(now=20) == 5


def test_repeated_and_nested_tool_ids_keep_their_own_delegations():
    router = SubAgentEventRouter(None)
    child = MagicMock(spec=ObservedNode)
    start = DeepAgentExecutionEvent(
        DeepAgentExecutionEventType.TOOL_START,
        0,
        "/",
        [],
        [],
        "call_sub_agent",
        "scope-id",
    )
    parent = router.observe_tool(start)
    duplicate = router.observe_tool(start)
    assert parent.delegation_id and duplicate.delegation_id == parent.delegation_id
    assert router.enter(child) == parent.delegation_id
    nested = router.observe_tool(start)
    assert nested.delegation_id and nested.delegation_id != parent.delegation_id
    router.leave(child)
    end = DeepAgentExecutionEvent(
        DeepAgentExecutionEventType.TOOL_END,
        0,
        "/",
        [],
        [],
        "call_sub_agent",
        "scope-id",
    )
    assert router.observe_tool(end).delegation_id == parent.delegation_id
    assert router.observe_tool(end).delegation_id is None


def test_persistent_and_fresh_calls_create_the_right_blocks() -> None:
    session = ChatSession()
    for action, call_id, persistent, text in (
        ("started", "stable", True, "first"),
        ("completed", "stable", True, "answer 1"),
        ("started", "stable", True, "second"),
        ("completed", "stable", True, "answer 2"),
        ("started", "fresh-1", False, "third"),
        ("completed", "fresh-1", False, "answer 3"),
        ("started", "fresh-2", False, "fourth"),
        ("completed", "fresh-2", False, "answer 4"),
    ):
        apply_sub_agent_event(
            session,
            SubAgentEvent(
                action=action,
                id=call_id,
                path="main/coding-agent",
                persistent_history=persistent,
                user_message=text if action == "started" else "",
                response=text if action == "completed" else "",
            ),
        )

    assert len(session.sub_agent_conversations) == 3
    assert [item.order for item in session.sub_agent_conversations] == [1, 2, 3]
    assert [len(item.messages) for item in session.sub_agent_conversations] == [4, 2, 2]
    assert session.sub_agent_conversations[0].persistent_history is True
    assert all(
        not item.persistent_history for item in session.sub_agent_conversations[1:]
    )
    restored = ChatSession.model_validate_json(session.model_dump_json())
    assert len(restored.sub_agent_conversations) == 3
    assert restored.sub_agent_conversations[0].messages[-1].content == "answer 2"


def test_child_stream_updates_the_active_chat_block() -> None:
    session = ChatSession()
    base = {"id": "live", "path": "main/sub/sub-sub", "persistent_history": False}
    apply_sub_agent_event(
        session, SubAgentEvent(action="started", user_message="Write code", **base)
    )
    apply_sub_agent_event(
        session, SubAgentEvent(action="reasoning", token="Inspecting", **base)
    )
    apply_sub_agent_event(session, SubAgentEvent(action="token", token="Done", **base))
    apply_sub_agent_event(
        session,
        SubAgentEvent(
            action="tool", tool_event=ToolEvent(tool_name="read_file"), **base
        ),
    )
    child = session.sub_agent_conversations[0]
    assert child.status == "active"
    assert child.messages[-1].is_streaming is True
    assert child.messages[-1].content == "Done"
    assert child.messages[-1].reasoning_content == "Inspecting"
    assert child.messages[-1].tool_events[0].tool_name == "read_file"
    apply_sub_agent_event(
        session, SubAgentEvent(action="completed", response="Done", **base)
    )
    assert child.messages[-1].is_streaming is False


@pytest.mark.parametrize(
    ("partial", "response", "final_block"),
    [
        ("Partial answer", "Final answer", "Final answer"),
        ("", "Final answer", "Final answer"),
        ("", "Between tools.", None),
        ("", "", None),
    ],
)
def test_child_content_stays_between_tools_after_reload(
    partial: str, response: str, final_block: str | None
) -> None:
    session = ChatSession()
    base = {"id": "live", "path": "main/child", "persistent_history": False}
    child = apply_sub_agent_event(session, SubAgentEvent(action="started", **base))
    first = ToolEvent(
        tool_name="read",
        tool_call_id="read-1",
        event_type="tool_start",
        timestamp=10,
    )
    second = ToolEvent(tool_name="write", tool_call_id="write-1", timestamp=30)
    for event in (
        SubAgentEvent(action="token", token="Preparing. ", timestamp=5, **base),
        SubAgentEvent(action="tool", tool_event=first, **base),
        SubAgentEvent(action="token", token="Between ", timestamp=20, **base),
        SubAgentEvent(
            action="tool",
            tool_event=first.model_copy(
                update={"event_type": "tool_end", "timestamp": 22}
            ),
            **base,
        ),
        SubAgentEvent(action="token", token="tools.", timestamp=25, **base),
        SubAgentEvent(action="tool", tool_event=second, **base),
        SubAgentEvent(action="token", token=partial, timestamp=40, **base),
    ):
        apply_sub_agent_event(session, event)

    live = child.messages[-1].model_copy(deep=True)
    apply_sub_agent_event(
        session, SubAgentEvent(action="completed", response=response, **base)
    )
    restored = ChatSession.model_validate_json(session.model_dump_json())
    finished = restored.sub_agent_conversations[0].messages[-1]
    for message, tail in [(live, partial or None), (finished, final_block)]:
        activities = message.execution_timeline(include_stream=True).root_activity()
        expected = ["Preparing. ", "read", "Between tools.", "write"]
        if tail is not None:
            expected.append(tail)
        assert [
            activity.tool_name if isinstance(activity, ToolEvent) else activity.content
            for activity in activities
        ] == expected
    assert finished.content == (response or "Preparing. Between tools.")
    before_answer = finished.execution_timeline(
        include_stream=True, omit_answer=True
    ).root_activity()
    assert [
        activity.tool_name if isinstance(activity, ToolEvent) else activity.content
        for activity in before_answer
    ] == ["Preparing. ", "read", "Between tools.", "write"]


def test_delegation_resolution_requires_a_unique_legacy_match():
    event = ToolEvent(
        tool_name="call_sub_agent",
        arguments={"sub_agent": "review", "text": "Check"},
        timestamp=1,
        end_time=3,
    )
    session = ChatSession()
    child = session.start_sub_agent_conversation("child", "main/review", False, "Check")
    child.complete_call("Done", [])
    answer = child.message_history()[-1]
    answer.timestamp = 2
    assert session.delegated_call_for(event, None) == (child, answer)
    assert (
        session.delegated_call_for(event.model_copy(update={"tool_name": "read"}), None)
        is None
    )
    assert list(child.legacy_answers("Another prompt", 1, 3)) == []
    assert (
        session.delegated_call_for(event.model_copy(update={"end_time": None}), None)
        is None
    )
    malformed = event.model_copy(update={"arguments": {"sub_agent": "review"}})
    assert session.delegated_call_for(malformed, None) is None
    other = session.start_sub_agent_conversation(
        "other", "other/review", False, "Check"
    )
    other.complete_call("Other", [])
    other.message_history()[-1].timestamp = 2
    assert session.delegated_call_for(event, None) is None
    answer.delegation_id = "specific"
    assert session.delegated_call_for(
        event.model_copy(update={"delegation_id": "specific"}), None
    ) == (child, answer)
    assert (
        session.delegated_call_for(
            event.model_copy(update={"delegation_id": "missing"}), None
        )
        is None
    )


def test_legacy_answer_can_move_into_output_without_hiding_earlier_text():
    message = ChatMessage(
        role="assistant",
        content="Done",
        content_blocks=[
            ContentBlock(content="Preparing", timestamp=1),
            ContentBlock(content="Done", timestamp=3),
        ],
        tool_events=[ToolEvent(tool_name="read", timestamp=2)],
    )
    before_answer = message.execution_timeline(
        include_stream=True, omit_answer=True
    ).root_activity()
    assert [
        activity.content
        for activity in before_answer
        if isinstance(activity, ContentBlock)
    ] == ["Preparing"]
    empty = ChatMessage(role="assistant")
    assert (
        empty.execution_timeline(include_stream=True, omit_answer=True).root_activity()
        == []
    )


def test_sub_agent_call_rejects_out_of_order_events() -> None:
    session = ChatSession()
    base = {"id": "child", "path": "main/child", "persistent_history": True}
    with pytest.raises(ValueError, match="Unknown sub-agent conversation"):
        apply_sub_agent_event(
            session, SubAgentEvent(action="token", token="early", **base)
        )

    apply_sub_agent_event(session, SubAgentEvent(action="started", **base))
    with pytest.raises(ValueError, match="already active"):
        apply_sub_agent_event(session, SubAgentEvent(action="started", **base))

    apply_sub_agent_event(session, SubAgentEvent(action="error", **base))
    with pytest.raises(ValueError, match="no active call"):
        apply_sub_agent_event(
            session, SubAgentEvent(action="token", token="late", **base)
        )


@pytest.mark.parametrize("terminal", ["completed", "error"])
def test_child_snapshot_and_duration_use_the_event_boundary(terminal) -> None:
    session = ChatSession()
    scope = {"id": "child", "path": "main/child", "persistent_history": True}
    child = apply_sub_agent_event(
        session, SubAgentEvent(action="started", timestamp=10, **scope)
    )
    live_history = [{"role": "user", "content": "input"}]
    apply_sub_agent_event(
        session,
        SubAgentEvent(
            action="history",
            raw_history=live_history,
            model_context=ModelContextCheckpoint(history=live_history, turn_start=0),
            timestamp=11,
            **scope,
        ),
    )
    history = [*live_history, {"role": "assistant", "content": "answer"}]
    event = (
        SubAgentEvent(
            action="completed",
            response="answer",
            raw_history=history,
            model_context=ModelContextCheckpoint(history=history, turn_start=1),
            timestamp=15,
            **scope,
        )
        if terminal == "completed"
        else SubAgentEvent(action="error", timestamp=15, **scope)
    )
    apply_sub_agent_event(session, event)
    assert child.status == terminal
    message = child.latest_message()
    assert message.timestamp == 10
    assert message.duration_seconds == 5
    assert message.model_context is not None
    if terminal == "completed":
        assert message.content_blocks[-1].timestamp == 15
        assert message.raw_history_start == 1
        assert child.raw_history == message.raw_history == history
        history[-1]["content"] = "mutated event"
        assert message.model_context.history[-1]["content"] == "answer"
        assert child.raw_history[-1]["content"] == "answer"
    else:
        assert message.raw_history_start == 0
        assert child.raw_history == message.raw_history == live_history


def test_child_reasoning_blocks_follow_skill_boundaries() -> None:
    session = ChatSession()
    base = {"id": "child", "path": "main/child", "persistent_history": False}
    apply_sub_agent_event(session, SubAgentEvent(action="started", **base))
    for token, path, depth in (
        ("a", "/", 0),
        ("b", "/", 0),
        ("c", "/skill", 1),
    ):
        apply_sub_agent_event(
            session,
            SubAgentEvent(
                action="reasoning", token=token, skill_path=path, depth=depth, **base
            ),
        )

    child = session.sub_agent_conversations[0]
    child.append_reasoning("d", "/", 0)
    blocks = child.messages[-1].reasoning_blocks
    assert [(block.content, block.skill_path, block.depth) for block in blocks] == [
        ("ab", "/", 0),
        ("c", "/skill", 1),
        ("d", "/", 0),
    ]


def test_persistent_child_reuses_identity_after_call_without_raw_history() -> None:
    events: list[SubAgentEvent] = []
    node = ObservedNode(
        name_hds="child",
        path="main/child",
        persistent_history=True,
        event_router=SubAgentEventRouter(events.append),
    )
    node.restore_conversation(
        SubAgentConversation(id="previous-call", path="main/child"),
        prior_exmekh=[],
    )
    response = MagicMock()
    response.get_message.return_value = "done"
    response.history = []

    with patch.object(Node, "run", return_value=response):
        node.run("continue")

    assert [event.id for event in events] == ["previous-call", "previous-call"]


class TwoCallProvider(MockProvider):
    def __init__(self) -> None:
        super().__init__()
        self.root_calls = 0
        self.child_user_counts: list[int] = []

    def call(self, request):
        messages = request.get_messages()
        system = str(messages[0].get_message() or "")
        if "You are a coding agent" in system:
            self.child_user_counts.append(
                sum(message.get_role_name() == "user" for message in messages)
            )
            if request.on_event:
                request.on_event.handle(
                    ProviderStreamEvent(
                        type=ProviderStreamEventType.RESPONSE,
                        content="Child answer",
                    )
                )
            return ProviderResponse(AssistantMessage("Child answer"))

        self.root_calls += 1
        if self.root_calls <= 2:
            call = ToolCall(
                id=f"call_child_{self.root_calls}",
                function=FunctionCall(
                    name="call_sub_agent",
                    arguments={
                        "sub_agent": "coding-agent",
                        "text": f"Task {self.root_calls}",
                    },
                ),
            )
            return ProviderResponse(AssistantMessage(None, tool_calls=[call]))
        return ProviderResponse(AssistantMessage("Main answer"))


class OneCallProvider(TwoCallProvider):
    def call(self, request):
        messages = request.get_messages()
        system = str(messages[0].get_message() or "")
        if "You are a coding agent" in system:
            self.child_user_counts.append(
                sum(message.get_role_name() == "user" for message in messages)
            )
            return ProviderResponse(AssistantMessage("Child answer"))
        self.root_calls += 1
        if self.root_calls == 1:
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        ToolCall(
                            id="call_child_once",
                            function=FunctionCall(
                                name="call_sub_agent",
                                arguments={
                                    "sub_agent": "coding-agent",
                                    "text": "Continue work",
                                },
                            ),
                        )
                    ],
                )
            )
        return ProviderResponse(AssistantMessage("Main answer"))


@pytest.mark.parametrize(
    ("persistent", "expected_counts"),
    [(True, [1, 2]), (False, [1, 1])],
)
def test_live_child_calls_follow_history_policy(
    persistent: bool,
    expected_counts: list[int],
    tmp_path: Path,
) -> None:
    """Exercise the real ExMekh-Lib node tree and call_sub_agent with a scripted provider."""
    provider = TwoCallProvider()
    events: list[SubAgentEvent] = []
    tools: list[ToolEvent] = []
    with (
        patch(
            "exmekh_agent.exmekh_bridge.agents.agent_runner.LocalProvider",
            return_value=provider,
        ),
        patch(
            "exmekh_agent.exmekh_bridge.agents.agent_runner.config.coding_agent_persistent_history",
            persistent,
        ),
    ):
        answer = execute_agent_turn_sync(
            user_prompt="Delegate twice",
            model="scripted",
            base_url="http://localhost:8080/v1",
            api_key="",
            api_type="responses",
            reasoning_effort_str="none",
            agent_mode="deep_agent",
            capabilities_path_str="",
            name_hds="main",
            on_token=lambda _: None,
            on_reasoning=lambda _: None,
            on_tool_event=tools.append,
            on_sub_agent_event=events.append,
            output_archive_scope="test-delegation-history-policy",
            work_root=str(tmp_path),
        )

    assert answer == "Main answer"
    assert provider.child_user_counts == expected_counts
    started = [event for event in events if event.action == "started"]
    assert len(started) == 2
    assert all(event.path == "main/coding-agent" for event in started)
    assert (started[0].id == started[1].id) is persistent
    assert len({event.delegation_id for event in started}) == 2
    assert [tool.delegation_id for tool in tools if tool.is_running] == [
        event.delegation_id for event in started
    ]
    assert len([event for event in events if event.action == "completed"]) == 2
    assert len([event for event in events if event.action == "token"]) == 2


@pytest.mark.parametrize("legacy_history", [False, True])
def test_live_persistent_child_reuses_block_and_history_across_root_turns(
    legacy_history: bool,
) -> None:
    session = ChatSession()
    for turn in (1, 2):
        if turn == 2 and legacy_history:
            for child in session.sub_agent_conversations:
                child.raw_history = []
                for message in child.messages:
                    message.raw_history = []
        provider = OneCallProvider()
        raw_history: list[dict] = []
        with (
            patch(
                "exmekh_agent.exmekh_bridge.agents.agent_runner.LocalProvider",
                return_value=provider,
            ),
            patch(
                "exmekh_agent.exmekh_bridge.agents.agent_runner.config.coding_agent_persistent_history",
                True,
            ),
        ):
            answer = execute_agent_turn_sync(
                user_prompt=f"Turn {turn}",
                model="scripted",
                base_url="http://localhost:8080/v1",
                api_key="",
                api_type="responses",
                reasoning_effort_str="none",
                agent_mode="deep_agent",
                capabilities_path_str="",
                name_hds="main",
                on_token=lambda _: None,
                on_reasoning=lambda _: None,
                on_tool_event=lambda _: None,
                on_sub_agent_event=lambda event: apply_sub_agent_event(session, event),
                on_raw_history=lambda history, _: raw_history.extend(history),
                history=list(session.messages),
                sub_agent_history=[
                    *session.sub_agent_conversations,
                    SubAgentConversation(path="main/removed-agent"),
                ],
                agent_context_id=session.id,
            )
        session.messages.extend(
            [
                ChatMessage(role="user", content=f"Turn {turn}"),
                ChatMessage(role="assistant", content=answer, raw_history=raw_history),
            ]
        )
        assert provider.child_user_counts == [turn]

    assert len(session.sub_agent_conversations) == 1
    child = session.sub_agent_conversations[0]
    assert child.order == 1
    assert [message.content for message in child.messages] == [
        "Continue work",
        "Child answer",
        "Continue work",
        "Child answer",
    ]


@pytest.mark.parametrize("profile", ["generic", "programmer"])
def test_coding_agent_creates_edits_and_deletes_files_in_its_root_scope(
    tmp_path: Path, profile: str
) -> None:
    obsolete = tmp_path / "obsolete.txt"
    obsolete.write_text("Remove this file.\n", encoding="utf-8")
    delegated = FunctionCall(
        "call_sub_agent", {"sub_agent": "coding-agent", "text": "Update workspace files"}
    )
    child_calls = iter(
        [
            FunctionCall(
                "new-file", {"document": '<new-exmekh-file path="note.txt"/>Draft\n'}
            ),
            FunctionCall("inspect-file", {"path": "note.txt"}),
            FunctionCall(
                "read-file", {"path": "note.txt", "start_index": 1, "end_index": 1}
            ),
            FunctionCall(
                "edit-file",
                {
                    "edits": (
                        '<exmekh_edit path="note.txt" id="123"/>Draft\n'
                        '<exmekh_new_text id="123"/>Final\n'
                    )
                },
            ),
            FunctionCall("delete-file", {"paths": ["obsolete.txt"]}),
        ]
    )
    parent_calls = iter([delegated])
    edit_results: list[object] = []

    class WorkspaceProvider(MockProvider):
        def call(self, request):
            system = str(request.get_messages()[0].get_message() or "")
            is_child = "You are a coding agent" in system
            if is_child:
                assert {"edit-file", "new-file", "delete-file"} <= set(
                    request.get_tools().list_tools()
                )
            call = next(child_calls if is_child else parent_calls, None)
            if call and call.name == "delete-file":
                edit_results.append(request.get_messages()[-1].get_message())
            if call is None:
                return ProviderResponse(AssistantMessage("Done"))
            tool_call = ToolCall(call.name, call)
            if call.name == "edit-file":
                handler = request.interactive_handler
                assert handler is not None
                handler.begin()
                reply = handler.prepare(
                    {
                        "call_id": tool_call.get_id(),
                        "request": {"edit_index": 1, "values": {"path": "note.txt"}},
                    },
                    {"behavior": FILE_EDIT_FORMAT.behavior},
                )
                assert reply["status"] == "provide", reply
                handler.validate_completed([tool_call])
            return ProviderResponse(AssistantMessage(None, tool_calls=[tool_call]))

    events: list[SubAgentEvent] = []
    with patch(
        "exmekh_agent.exmekh_bridge.agents.agent_runner.LocalProvider",
        return_value=WorkspaceProvider(),
    ):
        result = execute_agent_turn_sync(
            user_prompt="Delegate creation, editing and deletion to the coding agent",
            model="scripted",
            base_url="http://localhost:8080/v1",
            api_key="",
            api_type="responses",
            reasoning_effort_str="none",
            agent_mode="deep_agent",
            capabilities_path_str="",
            name_hds="main",
            agent_profile=profile,
            work_root=str(tmp_path),
            on_token=lambda _: None,
            on_reasoning=lambda _: None,
            on_tool_event=lambda _: None,
            on_sub_agent_event=events.append,
        )

    assert result == "Done"
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "Final\n", edit_results
    assert not obsolete.exists()
    assert [
        (event.tool_event.tool_name, event.tool_event.skill_path)
        for event in events
        if event.tool_event is not None and not event.tool_event.is_running
    ] == [
        ("new-file", "/"),
        ("inspect-file", "/"),
        ("read-file", "/"),
        ("edit-file", "/"),
        ("delete-file", "/"),
    ]


class SubAgentSkillProvider(MockProvider):
    """Scripted provider where coding-agent enters file-processing, runs tools, and exits."""

    def __init__(self) -> None:
        super().__init__()
        self.root_step = 0
        self.child_step = 0

    def call(self, request):
        messages = request.get_messages()
        system = str(messages[0].get_message() or "")
        if "You are a coding agent" in system:
            self.child_step += 1
            if self.child_step == 1:
                request.execute_on_stream_event(
                    ProviderStreamEvent(
                        ProviderStreamEventType.REASONING, "Opening file skill"
                    )
                )
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            ToolCall(
                                id="call_open_fp",
                                function=FunctionCall("file-processing", {}),
                            )
                        ],
                    )
                )
            if self.child_step == 2:
                request.execute_on_stream_event(
                    ProviderStreamEvent(
                        ProviderStreamEventType.REASONING, "Creating greeting file"
                    )
                )
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            ToolCall(
                                id="call_new_file",
                                function=FunctionCall(
                                    "new-file",
                                    {
                                        "document": (
                                            '<new-exmekh-file path="greeting.txt"/>'
                                            "Ciao mondo\n"
                                        )
                                    },
                                ),
                            )
                        ],
                    )
                )
            if self.child_step == 3:
                request.execute_on_stream_event(
                    ProviderStreamEvent(
                        ProviderStreamEventType.REASONING, "Closing file skill"
                    )
                )
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            ToolCall(
                                id="call_exit_fp",
                                function=FunctionCall(
                                    "exit_agent",
                                    {"text": "Created greeting.txt", "items": []},
                                ),
                            )
                        ],
                    )
                )
            if self.child_step == 4:
                request.execute_on_stream_event(
                    ProviderStreamEvent(
                        ProviderStreamEventType.REASONING, "Inspecting created file"
                    )
                )
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            ToolCall(
                                id="call_inspect_root",
                                function=FunctionCall(
                                    "inspect-file", {"path": "greeting.txt"}
                                ),
                            )
                        ],
                    )
                )
            request.execute_on_stream_event(
                ProviderStreamEvent(
                    ProviderStreamEventType.RESPONSE, "Created and verified greeting."
                )
            )
            return ProviderResponse(AssistantMessage("Created and verified greeting."))

        self.root_step += 1
        if self.root_step == 1:
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        ToolCall(
                            id="call_sub_coding",
                            function=FunctionCall(
                                "call_sub_agent",
                                {
                                    "sub_agent": "coding-agent",
                                    "text": "Create greeting.txt",
                                },
                            ),
                        )
                    ],
                )
            )
        return ProviderResponse(AssistantMessage("Main finished."))


def test_sub_agent_skill_recognition_and_live_tool_outputs(tmp_path: Path) -> None:
    session = ChatSession()
    live_outputs_seen: dict[str, str | None] = {}
    live_skill_statuses: list[tuple[str, str]] = []

    def observe_sub_agent(event: SubAgentEvent) -> None:
        child = apply_sub_agent_event(session, event)
        if event.action == "tool" and event.tool_event is not None:
            if (
                event.tool_event.tool_call_id == "call_new_file"
                and not event.tool_event.is_running
            ):
                active_msg = child.messages[-1]
                live_outputs_seen["new-file"] = active_msg.output_for_call(
                    "call_new_file"
                )
                live_skill_statuses.extend(
                    (skill.name, skill.status) for skill in active_msg.skills
                )
            if (
                event.tool_event.tool_call_id == "call_inspect_root"
                and not event.tool_event.is_running
            ):
                active_msg = child.messages[-1]
                live_outputs_seen["inspect-file"] = active_msg.output_for_call(
                    "call_inspect_root"
                )

    provider = SubAgentSkillProvider()
    with (
        patch(
            "exmekh_agent.exmekh_bridge.agents.agent_runner.LocalProvider",
            return_value=provider,
        ),
        patch(
            "exmekh_agent.exmekh_bridge.agents.agent_runner.config.work_root",
            str(tmp_path),
        ),
    ):
        answer = execute_agent_turn_sync(
            user_prompt="Create greeting.txt via coding-agent",
            model="scripted",
            base_url="http://localhost:8080/v1",
            api_key="",
            api_type="responses",
            reasoning_effort_str="none",
            agent_mode="deep_agent",
            capabilities_path_str="",
            name_hds="main",
            on_token=lambda _: None,
            on_reasoning=lambda _: None,
            on_tool_event=lambda _: None,
            on_sub_agent_event=observe_sub_agent,
        )

    assert answer == "Main finished."
    # Tool outputs must be inspectable LIVE while the sub-agent is still running.
    assert live_outputs_seen["new-file"] is not None
    assert "greeting.txt" in live_outputs_seen["new-file"]
    assert live_outputs_seen["inspect-file"] is not None
    assert "greeting.txt" in live_outputs_seen["inspect-file"]
    assert live_skill_statuses == [("file-processing", "active")]

    restored = ChatSession.model_validate_json(session.model_dump_json())
    child = restored.sub_agent_conversations[0]
    finished = child.messages[-1]
    assert len(finished.skills) == 1
    skill = finished.skills[0]
    assert skill.name == "file-processing"
    assert skill.path == "/file-processing"
    assert skill.status == "completed"
    assert skill.opening_tool_call_id == "call_open_fp"

    # Root sub-agent activity contains the skill and inspect-file, with no duplicate
    # opening file-processing or echoed exit_agent tool cards.
    root_activity = finished.ordered_activity()
    assert [
        item.name if isinstance(item, SkillNode) else item.tool_name
        for item in root_activity
    ] == ["file-processing", "inspect-file"]
    assert [
        item.tool_name if isinstance(item, ToolEvent) else item.name
        for item in skill.ordered_activity()
    ] == ["new-file", "exit_agent"]
    assert all(
        event.status == "completed"
        for event in skill.ordered_activity()
        if isinstance(event, ToolEvent)
    )

    # Recorded outputs survive skill closure and JSON persistence.
    assert finished.skill_history_tree
    assert child.skill_history_tree
    new_file_output = finished.output_for_call("call_new_file")
    skill_output = finished.output_for_call("call_open_fp")
    inspect_output = finished.output_for_call("call_inspect_root")
    assert new_file_output is not None and "greeting.txt" in new_file_output
    assert skill_output is not None and "Created greeting.txt" in skill_output
    assert inspect_output is not None and "greeting.txt" in inspect_output
    assert finished.skill_prompt_for_call("call_open_fp") is not None

    view = ChatViewComponent(lambda _: None)
    view.selected_sub_agent_id = child.id
    with patch.object(view.sessions, "get_current_session", return_value=restored):
        raw_session = view._raw_display_session()
    assert raw_session.messages[0].skill_history_tree == child.skill_history_tree


class FailAfterSkillExitProvider(MockProvider):
    """Open deep-thinking, exit cleanly via exit_agent, then fail on the return call."""

    def __init__(self) -> None:
        super().__init__()
        self.step = 0

    def call(self, request):
        self.step += 1
        if self.step == 1:
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        ToolCall(
                            id="call_open_dt",
                            function=FunctionCall("deep-thinking", {}),
                        )
                    ],
                )
            )
        if self.step == 2:
            request.execute_on_stream_event(
                ProviderStreamEvent(
                    ProviderStreamEventType.REASONING, "Reasoning inside deep-thinking"
                )
            )
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        ToolCall(
                            id="call_exit_dt",
                            function=FunctionCall(
                                "exit_agent",
                                {"text": "Finished reasoning", "items": []},
                            ),
                        )
                    ],
                )
            )
        raise RuntimeError("Local provider request failed")


def test_skill_exit_preserves_completed_status_when_return_request_fails() -> None:
    collector = TurnStreamCollector()
    provider = FailAfterSkillExitProvider()
    with (
        patch(
            "exmekh_agent.exmekh_bridge.agents.agent_runner.LocalProvider",
            return_value=provider,
        ),
        pytest.raises(RuntimeError, match="Local provider request failed"),
    ):
        execute_agent_turn_sync(
            user_prompt="Think then answer",
            model="scripted",
            base_url="http://localhost:8080/v1",
            api_key="",
            api_type="responses",
            reasoning_effort_str="none",
            agent_mode="deep_agent",
            capabilities_path_str="",
            name_hds="main",
            on_token=collector.append_token,
            on_reasoning=collector.append_reasoning,
            on_tool_event=collector.append_tool,
            on_skill_event=collector.append_skill,
            on_raw_history=collector.set_raw_history,
        )

    assert len(collector.skills) == 1
    skill = collector.skills[0]
    assert skill.name == "deep-thinking"
    assert skill.status == "completed"
    # Opening deep-thinking tool must not be duplicated inside itself or marked error.
    assert [tool.tool_name for tool in skill.tool_events] == ["exit_agent"]
    assert skill.tool_events[0].status == "completed"
    # Root opening tool and exit_agent must both stay completed (not flipped to error).
    by_call_id = {
        (tool.tool_call_id, tool.skill_path): tool for tool in collector.tools
    }
    assert by_call_id[("call_open_dt", "/")].status == "completed"
    assert by_call_id[("call_exit_dt", "/deep-thinking")].status == "completed"


def test_sub_agent_inference_timing_does_not_rebuild_root_activity() -> None:
    running_sub_agent = ToolEvent(
        tool_name="call_sub_agent",
        tool_call_id="call_sub_1",
        event_type="tool_start",
        status="running",
    )
    collector = TurnStreamCollector()
    collector.append_tool(running_sub_agent)
    preparing = InferenceTiming(phase="tool", tokens_per_second=42.0)
    assert collector.observe_inference_timing(preparing) is False

    view = ChatViewComponent(lambda _: None)
    view.current_activity_container = MagicMock()
    view.streaming_tools = [running_sub_agent]
    with patch.object(view, "_refresh_streaming_activity") as refresh:
        view.update_inference_timing(preparing)
        view.update_inference_timing(
            InferenceTiming(phase="decode", tokens_per_second=42.0)
        )
    refresh.assert_not_called()


class FailInsideSubAgentAfterClosedSkillProvider(MockProvider):
    """Child closes file-processing cleanly, then fails on a later root inference."""

    def __init__(self) -> None:
        super().__init__()
        self.root_step = 0
        self.child_step = 0

    def call(self, request):
        messages = request.get_messages()
        system = str(messages[0].get_message() or "")
        if "You are a coding agent" in system:
            self.child_step += 1
            if self.child_step == 1:
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            ToolCall(
                                id="call_fp_open",
                                function=FunctionCall("file-processing", {}),
                            )
                        ],
                    )
                )
            if self.child_step == 2:
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            ToolCall(
                                id="call_fp_file",
                                function=FunctionCall(
                                    "new-file",
                                    {
                                        "document": (
                                            '<new-exmekh-file path="kept.txt"/>'
                                            "saved\n"
                                        )
                                    },
                                ),
                            )
                        ],
                    )
                )
            if self.child_step == 3:
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            ToolCall(
                                id="call_fp_exit",
                                function=FunctionCall(
                                    "exit_agent",
                                    {"text": "Saved kept.txt", "items": []},
                                ),
                            )
                        ],
                    )
                )
            raise RuntimeError("Sub-agent provider failed after skill exit")

        self.root_step += 1
        if self.root_step == 1:
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        ToolCall(
                            id="call_sub_fail",
                            function=FunctionCall(
                                "call_sub_agent",
                                {
                                    "sub_agent": "coding-agent",
                                    "text": "Create kept.txt",
                                },
                            ),
                        )
                    ],
                )
            )
        return ProviderResponse(AssistantMessage("Recovered after child error."))


def test_sub_agent_failure_after_skill_exit_preserves_completed_skill_and_outputs(
    tmp_path: Path,
) -> None:
    session = ChatSession()
    provider = FailInsideSubAgentAfterClosedSkillProvider()
    with (
        patch(
            "exmekh_agent.exmekh_bridge.agents.agent_runner.LocalProvider",
            return_value=provider,
        ),
        patch(
            "exmekh_agent.exmekh_bridge.agents.agent_runner.config.work_root",
            str(tmp_path),
        ),
    ):
        answer = execute_agent_turn_sync(
            user_prompt="Run failing child",
            model="scripted",
            base_url="http://localhost:8080/v1",
            api_key="",
            api_type="responses",
            reasoning_effort_str="none",
            agent_mode="deep_agent",
            capabilities_path_str="",
            name_hds="main",
            on_token=lambda _: None,
            on_reasoning=lambda _: None,
            on_tool_event=lambda _: None,
            on_sub_agent_event=lambda event: apply_sub_agent_event(session, event),
        )

    assert answer == "Recovered after child error."
    child = session.sub_agent_conversations[0]
    assert child.status == "error"
    msg = child.messages[-1]
    assert len(msg.skills) == 1
    assert msg.skills[0].name == "file-processing"
    assert msg.skills[0].status == "completed"
    assert [tool.tool_name for tool in msg.skills[0].ordered_activity()] == [
        "new-file",
        "exit_agent",
    ]
    assert all(
        tool.status == "completed" for tool in msg.skills[0].ordered_activity()
    )
    saved_output = msg.output_for_call("call_fp_file")
    assert saved_output is not None and "kept.txt" in saved_output
