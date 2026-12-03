from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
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
from exmekh_agent.exmekh_bridge.agents.sub_agents import (
    ObservedNode,
    SubAgentEvent,
    SubAgentEventRouter,
)
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    ContentBlock,
    SubAgentConversation,
    ToolEvent,
)
from exmekh_agent.state.sub_agent_conversations import apply_sub_agent_event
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
    persistent: bool, expected_counts: list[int]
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
