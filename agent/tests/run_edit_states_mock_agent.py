"""Deterministic offline mock-tool server for testing message editing from every state."""

from __future__ import annotations

import asyncio
import os
import time
from threading import Event
from typing import Any

from exmekh_lib.config.runtime import RUNTIME
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.provider_stream_event import (
    ProviderStreamEvent,
    ProviderStreamEventType,
)
from nicegui import app

from exmekh_agent.config import config
from exmekh_agent.config.execution import DEFAULTS as EXECUTION_DEFAULTS
from exmekh_agent.exmekh_bridge.agents import agent_runner
from exmekh_agent.exmekh_bridge.history.converter import exmekh_message_to_raw_dict
from exmekh_agent.exmekh_bridge.history.image_input import content_text
from exmekh_agent.exmekh_bridge.history.recorded_output import RecordedToolOutput
from exmekh_agent.exmekh_bridge.models import ChatSession
from exmekh_agent.exmekh_bridge.models.sessions import SteeredTurnCheckpoint
from exmekh_agent.main import main
from exmekh_agent.state.active_turns import active_turns
from exmekh_agent.state.json_store import JsonRecordStore
from exmekh_agent.state.session_manager import session_manager
from tests.capability_fixtures import TEST_CAPABILITIES
from tests.mock_client import MockClient, MockProvider


def _tc(call_id: str, name: str, args: dict[str, Any] | None = None) -> ToolCall:
    return ToolCall(id=call_id, function=FunctionCall(name=name, arguments=args or {}))


def _skill_summary(tools: list[tuple[str, str]], name: str, prefix: str) -> str | None:
    for tool_name, output in reversed(tools):
        if tool_name == name and (saved := RecordedToolOutput.parse(output)):
            if saved.source == "DeepSkill":
                return saved.body.strip().removeprefix(prefix)
    return None


class EditStatesMockProvider(MockProvider):
    """Drives real ExMekh-Lib tools, skills, nested skills and sub-agents offline."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []
        self._call_seq = 0
        self.gates: dict[str, Event] = {
            "before_steer": Event(),
            "after_steer": Event(),
            "second_steer": Event(),
            "slow_root": Event(),
        }
        self.entered_gates: list[str] = []

    def reset_gates(self) -> None:
        for gate in self.gates.values():
            gate.clear()
        self.entered_gates.clear()

    def _next_id(self, prefix: str) -> str:
        self._call_seq += 1
        return f"{prefix}-{self._call_seq}"

    def _wait_gate(
        self,
        name: str,
        request: ProviderRequest,
        call_record: dict[str, Any],
        timeout: float = 20.0,
    ) -> None:
        gate = self.gates[name]
        if name not in self.entered_gates:
            self.entered_gates.append(name)
        deadline = time.monotonic() + timeout
        try:
            while not gate.wait(0.05):
                # Pump empty stream events so CancellableProvider cancels promptly.
                request.execute_on_stream_event(
                    ProviderStreamEvent(ProviderStreamEventType.RESPONSE, "")
                )
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Gate '{name}' was not released in time")
        except asyncio.CancelledError:
            call_record["cancelled"] = True
            raise

    @staticmethod
    def _agentic_scope(request: ProviderRequest) -> tuple[list[str], list[str]]:
        extra = request.get_extra() or {}
        agentic = extra.get("agentic") or {}
        return (
            list(agentic.get("allowed_tools") or []),
            list(agentic.get("allowed_skills") or []),
        )

    @staticmethod
    def _all_tool_names(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
        names: list[tuple[str, str]] = []
        for msg in messages:
            if msg.get("role") == "tool":
                names.append(
                    (str(msg.get("name") or ""), str(msg.get("content") or ""))
                )
        return names

    @staticmethod
    def _user_texts(messages: list[dict[str, Any]]) -> list[str]:
        return [
            content_text(msg.get("content"))
            for msg in messages
            if msg.get("role") == "user"
        ]

    @staticmethod
    def _image_counts(messages: list[dict[str, Any]]) -> list[int]:
        counts: list[int] = []
        for msg in messages:
            if msg.get("role") == "user":
                raw = msg.get("content")
                counts.append(
                    sum(
                        1
                        for p in raw
                        if isinstance(p, dict) and p.get("type") == "image_url"
                    )
                    if isinstance(raw, list)
                    else 0
                )
        return counts

    def call(self, request: ProviderRequest) -> ProviderResponse:
        messages = [exmekh_message_to_raw_dict(item) for item in request.get_messages()]
        allowed_tools, allowed_skills = self._agentic_scope(request)
        users = self._user_texts(messages)
        image_counts = self._image_counts(messages)
        extra = request.get_extra() or {}
        agent_ctx = str((extra.get("agentic") or {}).get("agent_context_id") or "")

        call_record: dict[str, Any] = {
            "agent_context_id": agent_ctx,
            "allowed_tools": allowed_tools,
            "allowed_skills": allowed_skills,
            "tool_choice": request.get_tool_choice(),
            "users": users,
            "image_counts": image_counts,
            "messages": messages,
            "cancelled": False,
        }
        self.calls.append(call_record)

        # Sub-agent node (`coding-agent`): reply deterministically right away.
        if "/coding-agent" in agent_ctx:
            prompt = users[-1] if users else ""
            reply = f"Sub reply: {prompt}"
            request.execute_on_stream_event(
                ProviderStreamEvent(ProviderStreamEventType.RESPONSE, reply)
            )
            return ProviderResponse(AssistantMessage(reply))

        # Follow-up turn requesting recovery of saved steering via read_tool_output.
        if users and users[-1] == "READ-STEERING-OUTPUT":
            if (
                messages[-1]["role"] == "tool"
                and messages[-1].get("name") == "read_tool_output"
            ):
                reply = f"Recovered steering: {messages[-1]['content']}"
                request.execute_on_stream_event(
                    ProviderStreamEvent(ProviderStreamEventType.RESPONSE, reply)
                )
                return ProviderResponse(AssistantMessage(reply))
            steering_id = self._find_latest_steering_output_id(messages)
            if steering_id:
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("read"),
                                "read_tool_output",
                                {"output_id": steering_id},
                            )
                        ],
                    )
                )
            return ProviderResponse(AssistantMessage("No steering output id found"))

        turn_messages = self._current_turn(messages)
        turn_users = self._user_texts(turn_messages)
        scenario = turn_users[0] if turn_users else ""
        steerings = turn_users[1:]
        tools_seen = self._all_tool_names(turn_messages)

        if scenario == "SCENARIO-SKILL":
            return self._handle_skill_scenario(
                request, allowed_tools, steerings, tools_seen, call_record
            )
        if scenario == "SCENARIO-NESTED":
            return self._handle_nested_scenario(
                request, allowed_tools, steerings, tools_seen, call_record
            )
        if scenario == "SCENARIO-SUBAGENT":
            return self._handle_subagent_scenario(
                request, allowed_tools, steerings, tools_seen, call_record
            )
        if scenario == "SCENARIO-ROOT-MID":
            return self._handle_root_mid_scenario(
                request, steerings, tools_seen, call_record
            )
        if scenario == "SCENARIO-SLOW-ROOT":
            return self._handle_slow_root(request, users, call_record)

        # Default direct reply (e.g., normal turns, quick chat, edited root messages).
        prompt = users[-1] if users else ""
        reply = f"Reply: {prompt}"
        request.execute_on_stream_event(
            ProviderStreamEvent(ProviderStreamEventType.RESPONSE, reply)
        )
        return ProviderResponse(AssistantMessage(reply))

    @staticmethod
    def _current_turn(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # This provider emits a standalone assistant message only to end a turn.
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if (
                message.get("role") == "assistant"
                and message.get("content")
                and not message.get("tool_calls")
            ):
                return messages[index + 1 :]
        return messages

    @staticmethod
    def _find_latest_steering_output_id(messages: list[dict[str, Any]]) -> str | None:
        for msg in reversed(messages):
            if msg.get("role") != "tool":
                continue
            saved = RecordedToolOutput.parse(msg.get("content"))
            if saved is not None:
                for reference in reversed(saved.used_tools or ()):
                    if reference.name == RUNTIME.steering_output_name:
                        return reference.id
        return None

    def _handle_skill_scenario(
        self,
        request: ProviderRequest,
        allowed_tools: list[str],
        steerings: list[str],
        tools_seen: list[tuple[str, str]],
        call_record: dict[str, Any],
    ) -> ProviderResponse:
        in_skill = "mock-sub-tool" in allowed_tools
        sub_outputs = [c for n, c in tools_seen if n == "mock-sub-tool"]
        summary_label = _skill_summary(tools_seen, "mock-skill", "Skill summary: ")

        if not in_skill and summary_label is None:
            request.execute_on_stream_event(
                ProviderStreamEvent(
                    ProviderStreamEventType.REASONING, "Opening mock skill"
                )
            )
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        _tc(self._next_id("root"), "mock-tool", {"text": "pre-root"}),
                        _tc(self._next_id("skill"), "mock-skill"),
                    ],
                )
            )

        if in_skill:
            if not any("pre-steer-work" in out for out in sub_outputs):
                request.execute_on_stream_event(
                    ProviderStreamEvent(
                        ProviderStreamEventType.REASONING, "Running pre-steer tool"
                    )
                )
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("sub"),
                                "mock-sub-tool",
                                {"text": "pre-steer-work"},
                            )
                        ],
                    )
                )

            if not steerings:
                # Wait inside skill so the test can submit steering cleanly.
                request.execute_on_stream_event(
                    ProviderStreamEvent(
                        ProviderStreamEventType.REASONING, "Waiting for steering"
                    )
                )
                self._wait_gate("before_steer", request, call_record)
                # After gate opens without steering (e.g., pending steering race),
                # run a quick tool so ExMekh-Lib confirms pending steering at batch end!
                if not any("probe-sync" in out for out in sub_outputs):
                    return ProviderResponse(
                        AssistantMessage(
                            None,
                            tool_calls=[
                                _tc(
                                    self._next_id("sync"),
                                    "mock-sub-tool",
                                    {"text": "probe-sync"},
                                )
                            ],
                        )
                    )
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("exit"),
                                "exit_agent",
                                {"text": "Closed without steering", "items": []},
                            )
                        ],
                    )
                )

            latest = steerings[-1]
            if latest.startswith("FAIL-AFTER"):
                raise RuntimeError("Simulated mid-skill failure after steering")

            if latest.startswith("APPROVE-AFTER"):
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("bash"),
                                "bash",
                                {
                                    "command": "echo APPROVAL-MARKER-EXECUTED",
                                    "wait_seconds": 30,
                                },
                            )
                        ],
                    )
                )

            if latest.startswith("LIVE-WAIT"):
                if not any("after-live-steer" in out for out in sub_outputs):
                    return ProviderResponse(
                        AssistantMessage(
                            None,
                            tool_calls=[
                                _tc(
                                    self._next_id("live"),
                                    "mock-sub-tool",
                                    {"text": "after-live-steer"},
                                )
                            ],
                        )
                    )
                request.execute_on_stream_event(
                    ProviderStreamEvent(
                        ProviderStreamEventType.REASONING, "Holding live skill open"
                    )
                )
                self._wait_gate("after_steer", request, call_record)
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("exit"),
                                "exit_agent",
                                {"text": f"Live skill done: {latest}", "items": []},
                            )
                        ],
                    )
                )

            if latest.startswith("SECOND-STEER-WAIT") and len(steerings) == 1:
                if not any("mid-steer-work" in out for out in sub_outputs):
                    return ProviderResponse(
                        AssistantMessage(
                            None,
                            tool_calls=[
                                _tc(
                                    self._next_id("mid"),
                                    "mock-sub-tool",
                                    {"text": "mid-steer-work"},
                                )
                            ],
                        )
                    )
                self._wait_gate("second_steer", request, call_record)
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("sync2"),
                                "mock-sub-tool",
                                {"text": "sync-second"},
                            )
                        ],
                    )
                )

            marker = f"post-edit-{latest[:24]}"
            if not any(marker in out for out in sub_outputs):
                request.execute_on_stream_event(
                    ProviderStreamEvent(
                        ProviderStreamEventType.REASONING, f"Working on {latest}"
                    )
                )
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("post"),
                                "mock-sub-tool",
                                {"text": marker},
                            )
                        ],
                    )
                )
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        _tc(
                            self._next_id("exit"),
                            "exit_agent",
                            {"text": f"Skill summary: {latest}", "items": []},
                        )
                    ],
                )
            )

        # Skill closed at root!
        assert summary_label is not None
        if summary_label.startswith("UNCONFIRMED-RACE"):
            self._wait_gate("after_steer", request, call_record)
        reply = f"Final skill reply: {summary_label}"
        request.execute_on_stream_event(
            ProviderStreamEvent(ProviderStreamEventType.RESPONSE, reply)
        )
        return ProviderResponse(AssistantMessage(reply))

    def _handle_nested_scenario(
        self,
        request: ProviderRequest,
        allowed_tools: list[str],
        steerings: list[str],
        tools_seen: list[tuple[str, str]],
        call_record: dict[str, Any],
    ) -> ProviderResponse:
        in_inner = "nested-sub-tool" in allowed_tools
        in_outer = "mock-sub-tool" in allowed_tools and not in_inner
        outer_result = _skill_summary(tools_seen, "mock-skill", "Outer done: ")
        inner_result = _skill_summary(tools_seen, "nested-skill", "Inner done: ")
        outer_subs = [c for n, c in tools_seen if n == "mock-sub-tool"]
        inner_subs = [c for n, c in tools_seen if n == "nested-sub-tool"]

        if not in_outer and not in_inner and outer_result is None:
            return ProviderResponse(
                AssistantMessage(
                    None, tool_calls=[_tc(self._next_id("outer"), "mock-skill")]
                )
            )
        if in_outer and inner_result is None:
            if not any("outer-pre" in out for out in outer_subs):
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("osub"),
                                "mock-sub-tool",
                                {"text": "outer-pre"},
                            )
                        ],
                    )
                )
            return ProviderResponse(
                AssistantMessage(
                    None, tool_calls=[_tc(self._next_id("inner"), "nested-skill")]
                )
            )
        if in_inner:
            if not any("inner-pre" in out for out in inner_subs):
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("isub"),
                                "nested-sub-tool",
                                {"text": "inner-pre"},
                            )
                        ],
                    )
                )
            if not steerings:
                self._wait_gate("before_steer", request, call_record)
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("isync"),
                                "nested-sub-tool",
                                {"text": "inner-sync"},
                            )
                        ],
                    )
                )
            latest = steerings[-1]
            marker = f"inner-post-{latest[:20]}"
            if not any(marker in out for out in inner_subs):
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("ipost"),
                                "nested-sub-tool",
                                {"text": marker},
                            )
                        ],
                    )
                )
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        _tc(
                            self._next_id("iexit"),
                            "exit_agent",
                            {"text": f"Inner done: {latest}", "items": []},
                        )
                    ],
                )
            )
        if in_outer:
            if not any("outer-post" in out for out in outer_subs):
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("opost"),
                                "mock-sub-tool",
                                {"text": "outer-post"},
                            )
                        ],
                    )
                )
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        _tc(
                            self._next_id("oexit"),
                            "exit_agent",
                            {"text": f"Outer done: {inner_result}", "items": []},
                        )
                    ],
                )
            )
        reply = f"Final nested reply: {outer_result}"
        request.execute_on_stream_event(
            ProviderStreamEvent(ProviderStreamEventType.RESPONSE, reply)
        )
        return ProviderResponse(AssistantMessage(reply))

    def _handle_subagent_scenario(
        self,
        request: ProviderRequest,
        allowed_tools: list[str],
        steerings: list[str],
        tools_seen: list[tuple[str, str]],
        call_record: dict[str, Any],
    ) -> ProviderResponse:
        in_skill = "mock-sub-tool" in allowed_tools
        sub_agent_calls = [c for n, c in tools_seen if n == "call_sub_agent"]
        sub_tools = [c for n, c in tools_seen if n == "mock-sub-tool"]
        summary = _skill_summary(tools_seen, "mock-skill", "Subagent skill done: ")

        if not in_skill and summary is None:
            return ProviderResponse(
                AssistantMessage(
                    None, tool_calls=[_tc(self._next_id("sk"), "mock-skill")]
                )
            )
        if in_skill:
            if not any("SUB-BEFORE-STEER" in out for out in sub_agent_calls):
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("sub1"),
                                "call_sub_agent",
                                {
                                    "sub_agent": "coding-agent",
                                    "text": "SUB-BEFORE-STEER",
                                },
                            )
                        ],
                    )
                )
            if not steerings:
                self._wait_gate("before_steer", request, call_record)
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("ssync"),
                                "mock-sub-tool",
                                {"text": "sub-sync"},
                            )
                        ],
                    )
                )
            latest = steerings[-1]
            if latest.startswith("TRIGGER-SECOND-SUB") and not any(
                "SUB-AFTER-STEER" in out for out in sub_agent_calls
            ):
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("sub2"),
                                "call_sub_agent",
                                {
                                    "sub_agent": "coding-agent",
                                    "text": "SUB-AFTER-STEER",
                                },
                            )
                        ],
                    )
                )
            if not latest.startswith("TRIGGER-SECOND-SUB") and not any(
                "kept-first-sub-only" in out for out in sub_tools
            ):
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            _tc(
                                self._next_id("skeep"),
                                "mock-sub-tool",
                                {"text": "kept-first-sub-only"},
                            )
                        ],
                    )
                )
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        _tc(
                            self._next_id("sexit"),
                            "exit_agent",
                            {"text": f"Subagent skill done: {latest}", "items": []},
                        )
                    ],
                )
            )
        reply = f"Final subagent reply: {summary}"
        request.execute_on_stream_event(
            ProviderStreamEvent(ProviderStreamEventType.RESPONSE, reply)
        )
        return ProviderResponse(AssistantMessage(reply))

    def _handle_root_mid_scenario(
        self,
        request: ProviderRequest,
        steerings: list[str],
        tools_seen: list[tuple[str, str]],
        call_record: dict[str, Any],
    ) -> ProviderResponse:
        root_tools = [c for n, c in tools_seen if n == "mock-tool"]
        if not any("root-pre-steer" in out for out in root_tools):
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        _tc(
                            self._next_id("rpre"),
                            "mock-tool",
                            {"text": "root-pre-steer"},
                        )
                    ],
                )
            )
        if not steerings:
            self._wait_gate("before_steer", request, call_record)
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        _tc(self._next_id("rsync"), "mock-tool", {"text": "root-sync"})
                    ],
                )
            )
        latest = steerings[-1]
        marker = f"root-post-{latest[:20]}"
        if not any(marker in out for out in root_tools):
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        _tc(self._next_id("rpost"), "mock-tool", {"text": marker})
                    ],
                )
            )
        reply = f"Final root-mid reply: {latest}"
        request.execute_on_stream_event(
            ProviderStreamEvent(ProviderStreamEventType.RESPONSE, reply)
        )
        return ProviderResponse(AssistantMessage(reply))

    def _handle_slow_root(
        self,
        request: ProviderRequest,
        users: list[str],
        call_record: dict[str, Any],
    ) -> ProviderResponse:
        request.execute_on_stream_event(
            ProviderStreamEvent(ProviderStreamEventType.RESPONSE, "Streaming slow root")
        )
        self._wait_gate("slow_root", request, call_record)
        reply = f"Slow root done: {users[-1]}"
        request.execute_on_stream_event(
            ProviderStreamEvent(ProviderStreamEventType.RESPONSE, f" | {reply}")
        )
        return ProviderResponse(AssistantMessage(reply))


provider = EditStatesMockProvider()
agent_runner.LocalProvider = lambda *args, **kwargs: provider
agent_runner.Client = MockClient
config.default_model = "edit-states-mock"
config.reasoning_effort = "none"
config.capabilities_path = str(TEST_CAPABILITIES)
config.work_root = str(config.data_dir / "work")

fail_chat_save = "off"
_orig_save = JsonRecordStore.save


def _save_for_test(store: JsonRecordStore, record_id: str, record: Any) -> None:
    if isinstance(record, ChatSession):
        role = record.messages[-1].role if record.messages else "empty"
        if role == fail_chat_save:
            raise OSError("Simulated write failure for edit-states test")
    _orig_save(store, record_id, record)


JsonRecordStore.save = _save_for_test
if interval := os.getenv("EXMEKH_AGENT_TEST_TURN_SYNC"):
    EXECUTION_DEFAULTS["turn_sync_interval_seconds"] = float(interval)


@app.post("/test/reset-gates")
def reset_gates() -> dict[str, bool]:
    global fail_chat_save
    fail_chat_save = "off"
    provider.reset_gates()
    return {"ok": True}


@app.post("/test/gate/{name}/{action}")
def control_gate(name: str, action: str) -> dict[str, Any]:
    gate = provider.gates[name]
    if action == "open":
        gate.set()
    elif action == "close":
        gate.clear()
    return {"gate": name, "is_set": gate.is_set()}


@app.post("/test/fail-chat-save/{role}")
def set_fail_chat_save(role: str) -> dict[str, str]:
    global fail_chat_save
    fail_chat_save = role
    return {"fail_chat_save": fail_chat_save}


@app.post("/test/convert-last-to-checkpoint")
def convert_last_to_checkpoint() -> dict[str, Any]:
    """Simulate an interrupted steered turn saved only in steered_turn_checkpoint."""
    session = session_manager.get_current_session()
    if len(session.messages) < 2 or session.messages[-1].role != "assistant":
        return {"ok": False}
    last_assistant = session.messages.pop()
    last_user = session.messages[-1]
    session.steered_turn_checkpoint = SteeredTurnCheckpoint(
        user_message_id=last_user.id,
        revision=1,
        response=last_assistant,
    )
    session_manager.save_session(session)
    return {"ok": True, "user_message_id": last_user.id}


@app.get("/test/state")
def get_state() -> dict[str, Any]:
    session = session_manager.get_current_session()
    pending = active_turns.pending_response(session.id)
    return {
        "session": session.model_dump(mode="json"),
        "calls": provider.calls,
        "entered_gates": list(provider.entered_gates),
        "is_running": active_turns.is_running(session.id),
        "has_pending_response": pending is not None,
    }


if __name__ == "__main__":
    config.data_dir.joinpath("work").mkdir(parents=True, exist_ok=True)
    project = session_manager.create_project(config.work_root)
    session_manager.create_session(project_id=project.id)
    main()
