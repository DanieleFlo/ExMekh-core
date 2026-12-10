"""Unit tests for mid-turn and in-skill steering rewind and related state fixes."""

from __future__ import annotations

import base64
import time
from typing import Any

import pytest
from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.tool_message import ToolMessage

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.agents import agent_runner
from exmekh_agent.exmekh_bridge.agents.collector import TurnStreamCollector
from exmekh_agent.exmekh_bridge.history.compaction import ModelContextCheckpoint
from exmekh_agent.exmekh_bridge.history.converter import exmekh_message_to_raw_dict
from exmekh_agent.exmekh_bridge.history.steering_rewind import (
    build_steering_turn_rewind,
)
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    ContentBlock,
    QueuedMessage,
    ReasoningBlock,
    SkillNode,
    SteeringInsertion,
    SubAgentConversation,
    ToolEvent,
)
from exmekh_agent.exmekh_bridge.models.sessions import SteeredTurnCheckpoint
from exmekh_agent.state.active_turns import active_turns
from exmekh_agent.state.session_manager import SessionManager
from exmekh_agent.ui.history.raw_history_view import build_raw_history_from_session
from tests.capability_fixtures import TEST_CAPABILITIES
from tests.image_samples import png_bytes
from tests.mock_client import MockClient, MockProvider


def _png_data_url(color: str = "red") -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(color)).decode("ascii")


def _tc_json(call_id: str, name: str, args: dict[str, Any] | None = None) -> list[dict]:
    return [
        {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": args or {}},
        }
    ]


def _make_call(call_id: str, name: str, args: dict[str, Any] | None = None) -> ToolCall:
    return ToolCall(id=call_id, function=FunctionCall(name=name, arguments=args or {}))


class _ScriptedProvider(MockProvider):
    def __init__(self, replies: list[AssistantMessage]) -> None:
        super().__init__()
        self._replies = list(replies)
        self.requests: list[ProviderRequest] = []

    def call(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        return ProviderResponse(self._replies.pop(0))


def _build_completed_skill_session(
    *,
    steering_text: str = "Old guidance",
    second_steering_text: str | None = None,
) -> tuple[ChatSession, str, str | None]:
    user = ChatMessage(id="u-1", role="user", content="Analyze project", timestamp=10.0)
    steer1 = QueuedMessage(id="s-1", text=steering_text, created_at=13.0)
    steering_messages = [steer1]
    insertions = [
        SteeringInsertion(
            message_id="s-1",
            after_tool_call_id="c-sub-1",
            tool_name="mock-sub-tool",
            skill_path="/mock-skill",
            timestamp=14.0,
        )
    ]
    steer2_id = None
    if second_steering_text is not None:
        steer2 = QueuedMessage(id="s-2", text=second_steering_text, created_at=16.0)
        steer2_id = steer2.id
        steering_messages.append(steer2)
        insertions.append(
            SteeringInsertion(
                message_id="s-2",
                after_tool_call_id="c-sub-2",
                tool_name="mock-sub-tool",
                skill_path="/mock-skill",
                timestamp=17.0,
            )
        )

    steering_name = RUNTIME.steering_output_name
    skill_output = (
        "<header><type>DeepSkill</type><name>mock-skill</name>"
        '<id>out-skill-1</id><used-tools type="array">'
        "<item><name>mock-sub-tool</name><id>out-sub-1</id></item>"
        f"<item><name>{steering_name}</name><id>out-steer-1</id></item>"
        + (
            "<item><name>mock-sub-tool</name><id>out-sub-2</id></item>"
            f"<item><name>{steering_name}</name><id>out-steer-2</id></item>"
            if second_steering_text is not None
            else "<item><name>mock-sub-tool</name><id>out-sub-2</id></item>"
        )
        + "</used-tools></header>\nOld skill summary"
    )
    skill_history: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _tc_json("c-open", "mock-skill"),
        },
        {
            "role": "tool",
            "name": "mock-skill",
            "tool_call_id": "c-open",
            "content": "Mock skill instructions",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _tc_json("c-sub-1", "mock-sub-tool", {"text": "before"}),
        },
        {
            "role": "tool",
            "name": "mock-sub-tool",
            "tool_call_id": "c-sub-1",
            "content": "<header><type>Tool</type><name>mock-sub-tool</name><id>out-sub-1</id></header>\nMock sub-tool result: before",
        },
        {"role": "user", "content": steering_text},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _tc_json("c-sub-2", "mock-sub-tool", {"text": "after"}),
        },
        {
            "role": "tool",
            "name": "mock-sub-tool",
            "tool_call_id": "c-sub-2",
            "content": "<header><type>Tool</type><name>mock-sub-tool</name><id>out-sub-2</id></header>\nMock sub-tool result: after",
        },
    ]
    if second_steering_text is not None:
        skill_history.append({"role": "user", "content": second_steering_text})
    skill_history.extend(
        [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": _tc_json(
                    "c-exit", "exit_agent", {"text": "Old skill summary", "items": []}
                ),
            },
            {
                "role": "tool",
                "name": "exit_agent",
                "tool_call_id": "c-exit",
                "content": "ok",
            },
        ]
    )

    skill_node = SkillNode(
        id="sk-1",
        name="mock-skill",
        path="/mock-skill",
        depth=1,
        status="completed",
        start_time=12.0,
        end_time=20.0,
        duration_seconds=8.0,
        is_collapsed=True,
        opening_tool_call_id="c-open",
        reasoning_blocks=[
            ReasoningBlock(
                id="r-pre",
                skill_path="/mock-skill",
                depth=1,
                content="Pre-steering thought",
                timestamp=12.5,
                end_time=12.8,
                duration_seconds=0.3,
            ),
            ReasoningBlock(
                id="r-post",
                skill_path="/mock-skill",
                depth=1,
                content="Post-steering thought",
                timestamp=15.0,
                end_time=15.5,
                duration_seconds=0.5,
            ),
        ],
        tool_events=[
            ToolEvent(
                tool_call_id="c-sub-1",
                event_type="tool_end",
                status="completed",
                tool_name="mock-sub-tool",
                arguments={"text": "before"},
                depth=1,
                skill_path="/mock-skill",
                timestamp=13.0,
                end_time=13.5,
            ),
            ToolEvent(
                tool_call_id="c-sub-2",
                event_type="tool_end",
                status="completed",
                tool_name="mock-sub-tool",
                arguments={"text": "after"},
                depth=1,
                skill_path="/mock-skill",
                timestamp=15.5,
                end_time=16.0,
            ),
            ToolEvent(
                tool_call_id="c-exit",
                event_type="tool_end",
                status="completed",
                tool_name="exit_agent",
                depth=1,
                skill_path="/mock-skill",
                timestamp=19.0,
                end_time=19.5,
            ),
        ],
    )
    root_tool = ToolEvent(
        tool_call_id="c-root-1",
        event_type="tool_end",
        status="completed",
        tool_name="mock-tool",
        arguments={"text": "root-before"},
        depth=0,
        skill_path="/",
        timestamp=11.0,
        end_time=11.5,
    )
    assistant = ChatMessage(
        id="a-1",
        role="assistant",
        content="Old final answer",
        reasoning_blocks=list(skill_node.reasoning_blocks),
        content_blocks=[
            ContentBlock(id="cb-final", content="Old final answer", timestamp=21.0)
        ],
        final_content_block_id="cb-final",
        tool_events=[root_tool, *skill_node.tool_events],
        skills=[skill_node],
        steering_messages=steering_messages,
        steering_insertions=insertions,
        raw_history=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Analyze project"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": _tc_json(
                    "c-root-1", "mock-tool", {"text": "root-before"}
                ),
            },
            {
                "role": "tool",
                "name": "mock-tool",
                "tool_call_id": "c-root-1",
                "content": "<header><type>Tool</type><name>mock-tool</name><id>out-root-1</id></header>\nroot-before",
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": _tc_json("c-open", "mock-skill"),
            },
            {
                "role": "tool",
                "name": "mock-skill",
                "tool_call_id": "c-open",
                "content": skill_output,
            },
            {"role": "assistant", "content": "Old final answer"},
        ],
        raw_history_start=2,
        skill_history_tree=[
            {
                "skill": "mock-skill",
                "opening_tool_call_id": "c-open",
                "output": skill_output,
                "history": skill_history,
                "children": [],
            }
        ],
        timestamp=10.5,
    )
    session = ChatSession(messages=[user, assistant])
    return session, steer1.id, steer2_id


def test_rewind_inside_completed_skill_preserves_prior_tools_and_resumes_in_skill(
    monkeypatch, tmp_path
):
    session, steer_id, _ = _build_completed_skill_session()
    replacement = ChatMessage(role="user", content="New guidance inside skill")
    resume = build_steering_turn_rewind(session, steer_id, replacement)
    assert resume is not None
    assert resume.turn_index == 1
    assert len(resume.active_skills) == 1
    assert resume.active_skills[0].name == "mock-skill"
    assert resume.active_skills[0].opening_tool_call_id == "c-open"
    assert resume.active_skills[0].start_index == 3
    assert [ref.id for ref in resume.active_skills[0].used_tools] == ["out-sub-1"]
    assert resume.preserved_turn.skills[0].status == "active"
    assert not resume.preserved_turn.skills[0].is_collapsed
    assert [e.tool_call_id for e in resume.preserved_turn.skills[0].tool_events] == [
        "c-sub-1"
    ]
    assert [e.tool_call_id for e in resume.preserved_turn.tool_events] == [
        "c-root-1",
        "c-sub-1",
    ]
    assert [b.id for b in resume.preserved_turn.reasoning_blocks] == ["r-pre"]

    provider = _ScriptedProvider(
        [
            AssistantMessage(
                None,
                tool_calls=[
                    _make_call("c-sub-new", "mock-sub-tool", {"text": "after-rewind"})
                ],
            ),
            AssistantMessage(
                None,
                tool_calls=[
                    _make_call(
                        "c-exit-new",
                        "exit_agent",
                        {"text": "Resumed with {{out-sub-1}}", "items": ["out-sub-1"]},
                    )
                ],
            ),
            AssistantMessage("Final resumed reply"),
        ]
    )
    monkeypatch.setattr(agent_runner, "LocalProvider", lambda *a, **k: provider)
    monkeypatch.setattr(agent_runner, "Client", MockClient)

    collector = TurnStreamCollector()
    collector.seed_from_message(
        resume.preserved_turn,
        history_start=resume.raw_history_start,
        image_content=resume.steering_image_content,
    )
    reply = agent_runner.execute_agent_turn_sync(
        user_prompt=resume.edited_steering.content,
        model="mock-model",
        base_url="http://localhost:8000",
        api_key="test",
        api_type="chat_completions",
        reasoning_effort_str="none",
        agent_mode="deep_agent",
        capabilities_path_str=str(TEST_CAPABILITIES),
        name_hds="main",
        on_token=collector.append_token,
        on_reasoning=collector.append_reasoning,
        on_tool_event=collector.append_tool,
        on_skill_event=collector.append_skill,
        on_raw_history=collector.set_raw_history,
        history=[],
        work_root=str(tmp_path),
        steering=collector.steering,
        history_excludes_current=True,
        resume=resume,
    )

    assert reply == "Final resumed reply"
    first_req = provider.requests[0]
    assert first_req.get_tool_choice() == "required"
    assert "mock-sub-tool" in first_req.get_extra()["agentic"]["allowed_tools"]
    assert "exit_agent" in first_req.get_extra()["agentic"]["allowed_tools"]
    assert [m.get_role_name() for m in first_req.get_messages()] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "user",
    ]
    assert first_req.get_messages()[-1].get_message() == "New guidance inside skill"

    final_msg = collector.build_message(response=reply)
    assert final_msg.content == "Final resumed reply"
    assert len(final_msg.skills) == 1
    assert final_msg.skills[0].status == "completed"
    assert [e.tool_call_id for e in final_msg.skills[0].tool_events] == [
        "c-sub-1",
        "c-sub-new",
        "c-exit-new",
    ]
    assert [m.text for m in final_msg.steering_messages] == [
        "New guidance inside skill"
    ]
    assert final_msg.steering_messages[0].id == steer_id
    # Skill output embedded the pre-rewind tool output {{out-sub-1}}!
    skill_tool_reply = next(
        m
        for m in provider.requests[-1].get_messages()
        if isinstance(m, ToolMessage) and m.get_tool_call_id() == "c-open"
    )
    assert "Mock sub-tool result: before" in skill_tool_reply.get_message()


def test_rewind_inside_nested_skill_preserves_outer_and_inner_prefix(
    monkeypatch, tmp_path
):
    user = ChatMessage(id="u-1", role="user", content="Nested task", timestamp=1.0)
    steer = QueuedMessage(id="s-nested", text="Old nested steer", created_at=6.0)
    inner_out = (
        "<header><type>DeepSkill</type><name>nested-skill</name>"
        "<id>out-inner</id></header>\nOld inner"
    )
    outer_out = (
        "<header><type>DeepSkill</type><name>mock-skill</name>"
        "<id>out-outer</id></header>\nOld outer"
    )
    inner_hist = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _tc_json("c-in-open", "nested-skill"),
        },
        {
            "role": "tool",
            "name": "nested-skill",
            "tool_call_id": "c-in-open",
            "content": "Inner instr",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _tc_json("c-in-1", "nested-sub-tool", {"text": "in-before"}),
        },
        {
            "role": "tool",
            "name": "nested-sub-tool",
            "tool_call_id": "c-in-1",
            "content": "<header><type>Tool</type><name>nested-sub-tool</name><id>out-in-1</id></header>\nin-before",
        },
        {"role": "user", "content": "Old nested steer"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _tc_json(
                "c-in-exit", "exit_agent", {"text": "Old inner", "items": []}
            ),
        },
        {
            "role": "tool",
            "name": "exit_agent",
            "tool_call_id": "c-in-exit",
            "content": "ok",
        },
    ]
    outer_hist = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _tc_json("c-out-open", "mock-skill"),
        },
        {
            "role": "tool",
            "name": "mock-skill",
            "tool_call_id": "c-out-open",
            "content": "Outer instr",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _tc_json("c-out-1", "mock-sub-tool", {"text": "out-before"}),
        },
        {
            "role": "tool",
            "name": "mock-sub-tool",
            "tool_call_id": "c-out-1",
            "content": "<header><type>Tool</type><name>mock-sub-tool</name><id>out-out-1</id></header>\nout-before",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _tc_json("c-in-open", "nested-skill"),
        },
        {
            "role": "tool",
            "name": "nested-skill",
            "tool_call_id": "c-in-open",
            "content": inner_out,
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": _tc_json(
                "c-out-exit", "exit_agent", {"text": "Old outer", "items": []}
            ),
        },
        {
            "role": "tool",
            "name": "exit_agent",
            "tool_call_id": "c-out-exit",
            "content": "ok",
        },
    ]
    inner_node = SkillNode(
        id="sk-in",
        name="nested-skill",
        path="/mock-skill/nested-skill",
        depth=2,
        status="completed",
        start_time=4.0,
        end_time=8.0,
        opening_tool_call_id="c-in-open",
        tool_events=[
            ToolEvent(
                tool_call_id="c-in-1",
                tool_name="nested-sub-tool",
                depth=2,
                skill_path="/mock-skill/nested-skill",
                timestamp=5.0,
                end_time=5.5,
            )
        ],
    )
    outer_node = SkillNode(
        id="sk-out",
        name="mock-skill",
        path="/mock-skill",
        depth=1,
        status="completed",
        start_time=2.0,
        end_time=9.0,
        opening_tool_call_id="c-out-open",
        tool_events=[
            ToolEvent(
                tool_call_id="c-out-1",
                tool_name="mock-sub-tool",
                depth=1,
                skill_path="/mock-skill",
                timestamp=3.0,
                end_time=3.5,
            )
        ],
        sub_skills=[inner_node],
    )
    assistant = ChatMessage(
        id="a-nested",
        role="assistant",
        content="Old nested reply",
        skills=[outer_node],
        tool_events=[*outer_node.tool_events, *inner_node.tool_events],
        steering_messages=[steer],
        steering_insertions=[
            SteeringInsertion(
                message_id=steer.id,
                after_tool_call_id="c-in-1",
                tool_name="nested-sub-tool",
                skill_path="/mock-skill/nested-skill",
                timestamp=6.5,
            )
        ],
        raw_history=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Nested task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": _tc_json("c-out-open", "mock-skill"),
            },
            {
                "role": "tool",
                "name": "mock-skill",
                "tool_call_id": "c-out-open",
                "content": outer_out,
            },
            {"role": "assistant", "content": "Old nested reply"},
        ],
        raw_history_start=2,
        skill_history_tree=[
            {
                "skill": "mock-skill",
                "opening_tool_call_id": "c-out-open",
                "output": outer_out,
                "history": outer_hist,
                "children": [
                    {
                        "skill": "nested-skill",
                        "opening_tool_call_id": "c-in-open",
                        "output": inner_out,
                        "history": inner_hist,
                        "children": [],
                    }
                ],
            }
        ],
        timestamp=1.5,
    )
    session = ChatSession(messages=[user, assistant])

    resume = build_steering_turn_rewind(
        session, steer.id, ChatMessage(role="user", content="Edited nested steer")
    )
    assert resume is not None
    assert [f.name for f in resume.active_skills] == ["mock-skill", "nested-skill"]
    assert [f.start_index for f in resume.active_skills] == [1, 5]
    assert [n.status for n in resume.active_skill_nodes] == ["active", "active"]

    provider = _ScriptedProvider(
        [
            AssistantMessage(
                None,
                tool_calls=[
                    _make_call("c-in-new", "nested-sub-tool", {"text": "in-after"})
                ],
            ),
            AssistantMessage(
                None,
                tool_calls=[
                    _make_call(
                        "c-exit-in", "exit_agent", {"text": "inner ok", "items": []}
                    )
                ],
            ),
            AssistantMessage(
                None,
                tool_calls=[
                    _make_call(
                        "c-exit-out", "exit_agent", {"text": "outer ok", "items": []}
                    )
                ],
            ),
            AssistantMessage("Nested resumed reply"),
        ]
    )
    monkeypatch.setattr(agent_runner, "LocalProvider", lambda *a, **k: provider)
    monkeypatch.setattr(agent_runner, "Client", MockClient)

    collector = TurnStreamCollector()
    collector.seed_from_message(
        resume.preserved_turn, history_start=resume.raw_history_start
    )
    reply = agent_runner.execute_agent_turn_sync(
        user_prompt=resume.edited_steering.content,
        model="mock-model",
        base_url="http://localhost:8000",
        api_key="test",
        api_type="chat_completions",
        reasoning_effort_str="none",
        agent_mode="deep_agent",
        capabilities_path_str=str(TEST_CAPABILITIES),
        name_hds="main",
        on_token=collector.append_token,
        on_reasoning=collector.append_reasoning,
        on_tool_event=collector.append_tool,
        on_skill_event=collector.append_skill,
        on_raw_history=collector.set_raw_history,
        history=[],
        work_root=str(tmp_path),
        steering=collector.steering,
        history_excludes_current=True,
        resume=resume,
    )
    assert reply == "Nested resumed reply"
    assert (
        "nested-sub-tool"
        in provider.requests[0].get_extra()["agentic"]["allowed_tools"]
    )
    assert (
        "mock-sub-tool" in provider.requests[2].get_extra()["agentic"]["allowed_tools"]
    )
    final_msg = collector.build_message(response=reply)
    assert len(final_msg.skills) == 1
    assert final_msg.skills[0].status == "completed"
    assert final_msg.skills[0].sub_skills[0].status == "completed"
    assert [e.tool_call_id for e in final_msg.skills[0].sub_skills[0].tool_events] == [
        "c-in-1",
        "c-in-new",
        "c-exit-in",
    ]


def test_rewind_inside_repeated_skill_invocation_targets_second_call():
    user = ChatMessage(id="u-1", role="user", content="Run twice", timestamp=1.0)
    steer = QueuedMessage(id="s-2", text="Steer second", created_at=8.0)
    first_out = "<header><type>DeepSkill</type><name>mock-skill</name><id>out-first</id></header>\nFirst"
    second_out = "<header><type>DeepSkill</type><name>mock-skill</name><id>out-second</id></header>\nSecond"
    sk1 = SkillNode(
        id="sk-1",
        name="mock-skill",
        path="/mock-skill",
        depth=1,
        status="completed",
        start_time=2.0,
        end_time=4.0,
        opening_tool_call_id="c-open-1",
    )
    sk2 = SkillNode(
        id="sk-2",
        name="mock-skill",
        path="/mock-skill",
        depth=1,
        status="completed",
        start_time=5.0,
        end_time=10.0,
        opening_tool_call_id="c-open-2",
        tool_events=[
            ToolEvent(
                tool_call_id="c-sub-2",
                tool_name="mock-sub-tool",
                depth=1,
                skill_path="/mock-skill",
                timestamp=6.0,
                end_time=7.0,
            )
        ],
    )
    assistant = ChatMessage(
        id="a-1",
        role="assistant",
        content="Done twice",
        skills=[sk1, sk2],
        tool_events=list(sk2.tool_events),
        steering_messages=[steer],
        steering_insertions=[
            SteeringInsertion(
                message_id=steer.id,
                after_tool_call_id="c-sub-2",
                tool_name="mock-sub-tool",
                skill_path="/mock-skill",
                timestamp=8.5,
            )
        ],
        raw_history=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Run twice"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": _tc_json("c-open-1", "mock-skill"),
            },
            {
                "role": "tool",
                "name": "mock-skill",
                "tool_call_id": "c-open-1",
                "content": first_out,
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": _tc_json("c-open-2", "mock-skill"),
            },
            {
                "role": "tool",
                "name": "mock-skill",
                "tool_call_id": "c-open-2",
                "content": second_out,
            },
            {"role": "assistant", "content": "Done twice"},
        ],
        raw_history_start=2,
        skill_history_tree=[
            {
                "skill": "mock-skill",
                "opening_tool_call_id": "c-open-1",
                "output": first_out,
                "history": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": _tc_json("c-open-1", "mock-skill"),
                    },
                    {
                        "role": "tool",
                        "name": "mock-skill",
                        "tool_call_id": "c-open-1",
                        "content": "Instr",
                    },
                ],
                "children": [],
            },
            {
                "skill": "mock-skill",
                "opening_tool_call_id": "c-open-2",
                "output": second_out,
                "history": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": _tc_json("c-open-2", "mock-skill"),
                    },
                    {
                        "role": "tool",
                        "name": "mock-skill",
                        "tool_call_id": "c-open-2",
                        "content": "Instr",
                    },
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": _tc_json(
                            "c-sub-2", "mock-sub-tool", {"text": "x"}
                        ),
                    },
                    {
                        "role": "tool",
                        "name": "mock-sub-tool",
                        "tool_call_id": "c-sub-2",
                        "content": "<header><type>Tool</type><name>mock-sub-tool</name><id>out-s2</id></header>\nx",
                    },
                    {"role": "user", "content": "Steer second"},
                ],
                "children": [],
            },
        ],
        timestamp=1.5,
    )
    session = ChatSession(messages=[user, assistant])
    resume = build_steering_turn_rewind(
        session, steer.id, ChatMessage(role="user", content="Edited second")
    )
    assert resume is not None
    assert [c.opening_tool_call_id for c in resume.completed_skills] == ["c-open-1"]
    assert [a.opening_tool_call_id for a in resume.active_skills] == ["c-open-2"]
    assert [s.status for s in resume.preserved_turn.skills] == ["completed", "active"]


def test_rewind_live_unclosed_skill_before_next_tool_snapshot():
    """Live/cancelled turn right after STEERING_ADDED before User(S) enters history_tree."""
    user = ChatMessage(id="u-1", role="user", content="Live task", timestamp=1.0)
    steer = QueuedMessage(id="s-live", text="Stop and pivot", created_at=4.0)
    # Note: ExMekh-Lib live snapshot_message dumps ToolMessage without tool_call_id/name!
    live_skill_hist = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": _tc_json("c-open", "mock-skill"),
        },
        {"role": "tool", "content": "Mock skill instructions"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": _tc_json("c-sub-1", "mock-sub-tool", {"text": "a"}),
        },
        {
            "role": "tool",
            "content": "<header><type>Tool</type><name>mock-sub-tool</name><id>out-a</id></header>\na",
        },
    ]
    sk = SkillNode(
        id="sk-live",
        name="mock-skill",
        path="/mock-skill",
        depth=1,
        status="error",
        start_time=2.0,
        end_time=6.0,
        opening_tool_call_id="c-open",
        tool_events=[
            ToolEvent(
                tool_call_id="c-sub-1",
                tool_name="mock-sub-tool",
                depth=1,
                skill_path="/mock-skill",
                timestamp=3.0,
                end_time=3.5,
            )
        ],
    )
    assistant = ChatMessage(
        id="a-live",
        role="assistant",
        content="[Stopped by user]",
        error="cancelled",
        skills=[sk],
        tool_events=list(sk.tool_events),
        steering_messages=[steer],
        steering_insertions=[
            SteeringInsertion(
                message_id=steer.id,
                after_tool_call_id="c-sub-1",
                tool_name="mock-sub-tool",
                skill_path="/mock-skill",
                timestamp=4.5,
            )
        ],
        raw_history=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Live task"},
            *live_skill_hist,
        ],
        raw_history_start=2,
        skill_history_tree=[
            {
                "skill": "mock-skill",
                "output": None,
                "history": live_skill_hist,
                "children": [],
            }
        ],
        timestamp=1.5,
    )
    session = ChatSession(messages=[user, assistant])
    resume = build_steering_turn_rewind(
        session, steer.id, ChatMessage(role="user", content="Edited live pivot")
    )
    assert resume is not None
    assert len(resume.active_skills) == 1
    assert resume.active_skills[0].start_index == 1
    assert [ref.id for ref in resume.active_skills[0].used_tools] == ["out-a"]
    assert resume.preserved_turn.skills[0].status == "active"
    assert resume.preserved_turn.error is None


def test_rewind_mid_turn_at_root_preserves_prior_tools_and_completed_skill():
    user = ChatMessage(id="u-1", role="user", content="Root task", timestamp=1.0)
    steer = QueuedMessage(id="s-root", text="Root steer old", created_at=6.0)
    sk_out = "<header><type>DeepSkill</type><name>mock-skill</name><id>out-sk</id></header>\nDone"
    sk = SkillNode(
        id="sk-1",
        name="mock-skill",
        path="/mock-skill",
        depth=1,
        status="completed",
        start_time=2.0,
        end_time=4.0,
        opening_tool_call_id="c-sk",
    )
    assistant = ChatMessage(
        id="a-1",
        role="assistant",
        content="Old root reply",
        skills=[sk],
        tool_events=[
            ToolEvent(
                tool_call_id="c-t1",
                tool_name="mock-tool",
                depth=0,
                skill_path="/",
                timestamp=4.5,
                end_time=5.0,
            ),
            ToolEvent(
                tool_call_id="c-t2",
                tool_name="mock-tool",
                depth=0,
                skill_path="/",
                timestamp=7.0,
                end_time=7.5,
            ),
        ],
        steering_messages=[steer],
        steering_insertions=[
            SteeringInsertion(
                message_id=steer.id,
                after_tool_call_id="c-t1",
                tool_name="mock-tool",
                skill_path="/",
                timestamp=6.5,
            )
        ],
        raw_history=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Root task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": _tc_json("c-sk", "mock-skill"),
            },
            {
                "role": "tool",
                "name": "mock-skill",
                "tool_call_id": "c-sk",
                "content": sk_out,
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": _tc_json("c-t1", "mock-tool", {"text": "keep"}),
            },
            {
                "role": "tool",
                "name": "mock-tool",
                "tool_call_id": "c-t1",
                "content": "<header><type>Tool</type><name>mock-tool</name><id>out-t1</id></header>\nkeep",
            },
            {"role": "user", "content": "Root steer old"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": _tc_json("c-t2", "mock-tool", {"text": "drop"}),
            },
            {
                "role": "tool",
                "name": "mock-tool",
                "tool_call_id": "c-t2",
                "content": "<header><type>Tool</type><name>mock-tool</name><id>out-t2</id></header>\ndrop",
            },
            {"role": "assistant", "content": "Old root reply"},
        ],
        raw_history_start=2,
        skill_history_tree=[
            {
                "skill": "mock-skill",
                "opening_tool_call_id": "c-sk",
                "output": sk_out,
                "history": [
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": _tc_json("c-sk", "mock-skill"),
                    },
                    {
                        "role": "tool",
                        "name": "mock-skill",
                        "tool_call_id": "c-sk",
                        "content": "Instr",
                    },
                ],
                "children": [],
            }
        ],
        timestamp=1.5,
    )
    session = ChatSession(messages=[user, assistant])
    resume = build_steering_turn_rewind(
        session, steer.id, ChatMessage(role="user", content="Root steer new")
    )
    assert resume is not None
    assert resume.active_skills == ()
    assert [c.opening_tool_call_id for c in resume.completed_skills] == ["c-sk"]
    assert [e.tool_call_id for e in resume.preserved_turn.tool_events] == ["c-t1"]
    assert [s.id for s in resume.preserved_turn.skills] == ["sk-1"]
    assert len(resume.prior_messages) == 5  # U, Asst(sk), Tool(sk), Asst(t1), Tool(t1)


def test_rewind_multiple_steerings_edit_first_vs_second():
    session, s1_id, s2_id = _build_completed_skill_session(
        steering_text="First steer", second_steering_text="Second steer"
    )
    assert s2_id is not None

    # Editing second steering keeps first steering and its output ID!
    res2 = build_steering_turn_rewind(
        session, s2_id, ChatMessage(role="user", content="Second edited")
    )
    assert res2 is not None
    assert [m.text for m in res2.preserved_turn.steering_messages] == [
        "First steer",
        "Second edited",
    ]
    assert [e.tool_call_id for e in res2.preserved_turn.skills[0].tool_events] == [
        "c-sub-1",
        "c-sub-2",
    ]
    assert (RUNTIME.steering_output_name, "out-steer-1") in [
        (r.name, r.id) for r in res2.active_skills[0].used_tools
    ]
    assert res2.open_skill_steering_ids == {"c-open": ("out-steer-1",)}

    # Editing first steering drops second steering and c-sub-2!
    res1 = build_steering_turn_rewind(
        session, s1_id, ChatMessage(role="user", content="First edited")
    )
    assert res1 is not None
    assert [m.text for m in res1.preserved_turn.steering_messages] == ["First edited"]
    assert [e.tool_call_id for e in res1.preserved_turn.skills[0].tool_events] == [
        "c-sub-1"
    ]


@pytest.mark.parametrize("with_delegation_ids", [False, True])
def test_rewind_preserves_sub_agents_before_steering_and_discards_after(
    with_delegation_ids: bool,
):
    session, steer_id, _ = _build_completed_skill_session()
    sub = SubAgentConversation(
        id="sub-coding",
        path="main/coding-agent",
        status="completed",
        messages=[
            ChatMessage(role="user", content="Before steer call", timestamp=12.6),
            ChatMessage(role="assistant", content="Before steer reply", timestamp=12.9),
            ChatMessage(role="user", content="After steer call", timestamp=15.1),
            ChatMessage(role="assistant", content="After steer reply", timestamp=15.4),
        ],
    )
    session.sub_agent_conversations = [sub]
    if with_delegation_ids:
        # A wall-clock correction can put a later child call before the boundary.
        delegations = {"c-sub-1": "kept", "c-sub-2": "discarded"}
        for event in session.messages[-1].iter_tool_events():
            event.delegation_id = delegations.get(event.tool_call_id or "")
        sub.messages[1].delegation_id = "kept"
        sub.messages[3].delegation_id = "discarded"
        sub.messages[2].timestamp = 13.1
        sub.messages[3].timestamp = 13.2

    resume = build_steering_turn_rewind(
        session, steer_id, ChatMessage(role="user", content="Edited steer")
    )
    assert resume is not None
    revised = session.with_rewound_turn(
        turn_index=resume.turn_index,
        preserved_response=resume.preserved_turn,
        cutoff_timestamp=resume.cutoff_timestamp,
    )
    assert revised is not None
    assert len(revised.sub_agent_conversations) == 1
    assert [m.content for m in revised.sub_agent_conversations[0].messages] == [
        "Before steer call",
        "Before steer reply",
    ]
    assert revised.steered_turn_checkpoint is not None
    assert revised.steered_turn_checkpoint.user_message_id == "u-1"


def test_rewind_with_multimodal_images_and_prior_compaction():
    img_url = _png_data_url("red")
    prev_user = ChatMessage(id="u-0", role="user", content="Turn 0", timestamp=1.0)
    prev_asst = ChatMessage(
        id="a-0",
        role="assistant",
        content="Reply 0",
        model_context=ModelContextCheckpoint(
            format_version=2,
            history=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Turn 0"},
                {"role": "assistant", "content": "Compacted reply 0"},
            ],
            replacements={"c-old": [{"role": "assistant", "content": "orig"}]},
            turn_start=2,
        ),
        timestamp=2.0,
    )
    base_session, steer_id, _ = _build_completed_skill_session()
    base_session.messages = [prev_user, prev_asst, *base_session.messages]

    replacement = ChatMessage(
        role="user",
        content="Inspect edited image",
        image_urls=[img_url],
    )
    resume = build_steering_turn_rewind(base_session, steer_id, replacement)
    assert resume is not None
    assert resume.turn_index == 3
    assert resume.base_prefix_count == 2  # Turn 0 + Compacted reply 0
    assert resume.prior_user_count == 1  # Turn 0 before U
    assert resume.steering_image_content
    assert resume.edited_steering.image_urls == [img_url]


def test_rewind_returns_none_for_unconfirmed_steering_or_missing_raw_history():
    session, steer_id, _ = _build_completed_skill_session()
    session.messages[1].steering_insertions = []  # unconfirmed
    assert (
        build_steering_turn_rewind(
            session, steer_id, ChatMessage(role="user", content="New")
        )
        is None
    )

    session2, steer_id2, _ = _build_completed_skill_session()
    session2.messages[1].raw_history = []  # synthetic/legacy
    assert (
        build_steering_turn_rewind(
            session2, steer_id2, ChatMessage(role="user", content="New")
        )
        is None
    )


def test_session_manager_find_user_message_checks_pending_and_checkpoint(tmp_path):
    manager = SessionManager(tmp_path / "chats")
    session = manager.create_session()
    user = ChatMessage(id="u-main", role="user", content="Start")
    assert manager.add_message(session, user)

    cp_steer = QueuedMessage(id="s-cp", text="From checkpoint")
    cp_resp = ChatMessage(id="a-cp", role="assistant", steering_messages=[cp_steer])
    session.steered_turn_checkpoint = SteeredTurnCheckpoint(
        user_message_id=user.id, revision=1, response=cp_resp
    )
    found_cp = manager.find_user_message(session, "s-cp")
    assert found_cp is not None
    assert found_cp.content == "From checkpoint"

    pending_steer = QueuedMessage(id="s-pending", text="From pending response")
    pending_resp = ChatMessage(
        id="a-pending", role="assistant", steering_messages=[pending_steer]
    )
    active_turns.retain_response(session.id, pending_resp)
    try:
        found_pending = manager.find_user_message(session, "s-pending")
        assert found_pending is not None
        assert found_pending.content == "From pending response"
    finally:
        active_turns.discard_pending_response(session.id)


def test_raw_history_view_no_duplicate_on_consecutive_multimodal_user_messages():
    img_url = _png_data_url("blue")
    u1 = ChatMessage(role="user", content="Look at image", image_urls=[img_url])
    u2 = ChatMessage(role="user", content="Follow-up steering")
    multimodal_content = [
        {"type": "text", "text": "Look at image"},
        {"type": "image_url", "image_url": {"url": img_url}},
    ]
    asst = ChatMessage(
        role="assistant",
        content="Done",
        raw_history=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": multimodal_content},
            {"role": "user", "content": "Follow-up steering"},
            {"role": "assistant", "content": "Done"},
        ],
    )
    session = ChatSession(messages=[u1, u2, asst])
    raw_messages, _ = build_raw_history_from_session(session)
    user_entries = [m for m in raw_messages if m["role"] == "user"]
    assert len(user_entries) == 2
    assert user_entries[0]["content"] == multimodal_content
    assert user_entries[1]["content"] == "Follow-up steering"


def test_same_text_steering_edit_keeps_initiating_user_prompt(monkeypatch, tmp_path):
    provider = _ScriptedProvider([AssistantMessage("Same text reply")])
    monkeypatch.setattr(agent_runner, "LocalProvider", lambda *a, **k: provider)
    monkeypatch.setattr(agent_runner, "Client", MockClient)

    prior = [ChatMessage(role="user", content="REPEAT-ME")]
    collector = TurnStreamCollector()
    reply = agent_runner.execute_agent_turn_sync(
        user_prompt="REPEAT-ME",
        model="mock-model",
        base_url="http://localhost:8000",
        api_key="test",
        api_type="chat_completions",
        reasoning_effort_str="none",
        agent_mode="quick_chat",
        capabilities_path_str=str(TEST_CAPABILITIES),
        name_hds="main",
        on_token=collector.append_token,
        on_reasoning=collector.append_reasoning,
        on_tool_event=collector.append_tool,
        history=prior,
        work_root=str(tmp_path),
        history_excludes_current=True,
    )
    assert reply == "Same text reply"
    user_msgs = [
        exmekh_message_to_raw_dict(m)["content"]
        for m in provider.requests[0].get_messages()
        if m.get_role_name() == "user"
    ]
    assert user_msgs == ["REPEAT-ME", "REPEAT-ME"]


def test_session_manager_rewind_persists_checkpoint_atomically(tmp_path, monkeypatch):
    manager = SessionManager(tmp_path / "chats")
    base, steer_id, _ = _build_completed_skill_session()
    session = manager.create_session()
    for msg in base.messages:
        assert manager.add_message(session, msg)

    replacement = ChatMessage(
        role="user", content="Atomic rewind", attachment_paths=["tmp/report.txt"]
    )
    saved = session.model_dump()
    attempts = []

    def fail_first_write(updated):
        attempts.append(updated)
        return len(attempts) > 1

    with monkeypatch.context() as patch:
        patch.setattr(manager, "save_session", fail_first_write)
        assert manager.revise_message(session, steer_id, replacement) is None
    assert len(attempts) == 1
    assert session.model_dump() == saved

    revision = manager.revise_message(session, steer_id, replacement)
    assert revision is not None and revision.resume is not None
    assert len(session.messages) == 1
    assert session.messages[0].id == "u-1"
    assert session.steered_turn_checkpoint is not None
    assert session.steered_turn_checkpoint.user_message_id == "u-1"
    assert session.steered_turn_checkpoint.response.steering_messages[0].text == (
        "Atomic rewind"
    )
    assert any(
        message.id == steer_id and message.attachment_paths == ["tmp/report.txt"]
        for message in session.retained_inputs()
    )

    # On disk before restart, the checkpoint is stored atomically; restarting
    # SessionManager automatically recovers it as an interrupted steered turn!
    reloaded = SessionManager(tmp_path / "chats").get_session(session.id)
    assert reloaded is not None
    assert reloaded.steered_turn_checkpoint is None
    assert len(reloaded.messages) == 2
    assert reloaded.messages[1].error == "interrupted"
    assert reloaded.messages[1].steering_messages[0].text == "Atomic rewind"
    assert reloaded.messages[1].skills[0].name == "mock-skill"
    assert time.time() >= reloaded.updated_at


@pytest.mark.live
def test_restored_skill_closes_with_live_qwen4(tmp_path) -> None:
    if "qwen4-35b" not in config.default_model.lower():
        pytest.skip("This replay regression requires a configured Qwen4-35B server")

    session, steering_id, _ = _build_completed_skill_session()
    token = "Q8_REWIND_VERIFIED"
    guidance = (
        "Change of plan in the active mock skill. First call mock-sub-tool once "
        f"with text exactly {token}. Then call exit_agent with text "
        f"exactly {token} and items []. In the final root answer repeat {token}."
    )
    resume = build_steering_turn_rewind(
        session, steering_id, ChatMessage(role="user", content=guidance)
    )
    assert resume is not None
    collector = TurnStreamCollector()
    collector.seed_from_message(
        resume.preserved_turn,
        history_start=resume.raw_history_start,
        image_content=resume.steering_image_content,
    )
    reply = agent_runner.execute_agent_turn_sync(
        user_prompt=resume.edited_steering.content,
        model=config.default_model,
        base_url=config.base_url,
        api_key=config.api_key,
        api_type="responses",
        reasoning_effort_str="none",
        agent_mode="deep_agent",
        capabilities_path_str=str(TEST_CAPABILITIES),
        name_hds="main",
        on_token=collector.append_token,
        on_reasoning=collector.append_reasoning,
        on_tool_event=collector.append_tool,
        on_skill_event=collector.append_skill,
        on_raw_history=collector.set_raw_history,
        history=[],
        work_root=str(tmp_path),
        steering=collector.steering,
        history_excludes_current=True,
        resume=resume,
    )
    final = collector.build_message(response=reply)
    assert len(final.skills) == 1
    skill = final.skills[0]
    assert skill.status == "completed"
    assert [
        (event.tool_name, event.arguments.get("text")) for event in skill.tool_events
    ] == [
        ("mock-sub-tool", "before"),
        ("mock-sub-tool", token),
        ("exit_agent", token),
    ]
    assert skill.tool_events[0].tool_call_id == "c-sub-1"
    assert token in reply
    assert [(item.id, item.text) for item in final.steering_messages] == [
        (steering_id, guidance)
    ]
