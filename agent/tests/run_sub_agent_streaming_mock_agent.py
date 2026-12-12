"""Scripted deep-agent server for offline Playwright sub-agent streaming E2E tests."""

from __future__ import annotations

import base64
import io
import json
import os
import time
from threading import Event
from uuid import uuid4

import httpx2
from exmekh_lib.config.native_suite import NATIVE_SUITE
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.native_suite import NativeSuiteClient
from exmekh_lib.core.models.provider_response import ProviderResponse
from exmekh_lib.core.models.provider_stream_event import (
    ProviderStreamEvent,
    ProviderStreamEventType,
)
from exmekh_lib.interfaces.provider import ProviderRequestRejectedError
from nicegui import app
from openai import OpenAI
from PIL import Image

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.agents import agent_runner
from exmekh_agent.exmekh_bridge.models.inference_timing import (
    InferenceTiming,
    TimingObserver,
)
from exmekh_agent.exmekh_bridge.providers.stream_timing import timing_client
from exmekh_agent.main import main
from exmekh_agent.state.session_manager import session_manager
from tests.mock_client import MockProvider

GATES: dict[str, Event] = {
    "reasoning_1": Event(),
    "tool_arguments": Event(),
    "open_skill": Event(),
    "skill_reasoning": Event(),
    "skill_exit": Event(),
    "root_resume": Event(),
    "turn2_reasoning": Event(),
    "turn2_answer": Event(),
}


def _wait_gate(name: str) -> None:
    if not GATES[name].wait(30):
        raise TimeoutError(f"Mock gate {name!r} was not released")


@app.post("/test/release/{gate}")
def release_gate(gate: str) -> dict[str, bool]:
    GATES[gate].set()
    return {"released": True}


def _native_image_response(request: httpx2.Request) -> httpx2.Response:
    if request.url.path.endswith("/models"):
        return httpx2.Response(
            200,
            json={
                "data": [
                    {
                        "id": NATIVE_SUITE.image_model,
                        "ds4": {
                            "version": 1,
                            "revision": "test",
                            "profile": "bf16-native-v1",
                            "operations": ["image_generate", "image_edit"],
                            "input_modalities": ["text", "image"],
                            "configured": True,
                            "resident": False,
                            "ready": True,
                        },
                    }
                ]
            },
        )
    body = json.loads(request.content)
    width, height = map(int, body["size"].split("x"))
    outputs = []
    for index in range(body["n"]):
        buffer = io.BytesIO()
        Image.new("RGB", (width, height), "crimson" if index == 0 else "navy").save(
            buffer, "PNG"
        )
        outputs.append(
            {
                "b64_json": base64.b64encode(buffer.getvalue()).decode(),
                "ds4": {
                    "file_id": uuid4().hex,
                    "seed": index,
                    "width": width,
                    "height": height,
                    "recipe": {},
                },
            }
        )
    return httpx2.Response(200, json={"created": 1, "ds4": {}, "data": outputs})


class ScriptedSubAgentStreamingProvider(MockProvider):
    """Drive root image generation + coding-agent streaming across skills and turns."""

    def __init__(self) -> None:
        super().__init__()
        self.transport = OpenAI(
            api_key="test",
            base_url="http://native/v1",
            max_retries=0,
            http_client=httpx2.Client(
                transport=httpx2.MockTransport(_native_image_response)
            ),
        )
        self.root_turn = 0
        self.root_step = 0
        self.child_step = 0
        self.observe_timing: TimingObserver = lambda _: None

    def native_suite(self) -> NativeSuiteClient:
        return NativeSuiteClient(self.transport)

    def _call_child(self, request) -> ProviderResponse:
        self.child_step += 1
        if self.child_step == 1:
            self.observe_timing(InferenceTiming("prefill", 125, 25))
            request.execute_on_stream_event(
                ProviderStreamEvent(
                    ProviderStreamEventType.REASONING, "Planning file creation."
                )
            )
            _wait_gate("reasoning_1")
            self.observe_timing(InferenceTiming("reasoning", 42))
            for chunk in (
                " Checking workspace.",
                " Preparing file-processing.",
                " Ready to open skill.",
            ):
                request.execute_on_stream_event(
                    ProviderStreamEvent(ProviderStreamEventType.REASONING, chunk)
                )
                time.sleep(0.15)
            _wait_gate("tool_arguments")
            self.observe_timing(InferenceTiming("tool", 20))
            _wait_gate("open_skill")
            self.observe_timing(InferenceTiming("tool", None, awaiting_tool=True))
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
                    ProviderStreamEventType.REASONING,
                    "Inside file-processing skill.",
                )
            )
            _wait_gate("skill_reasoning")
            request.execute_on_stream_event(
                ProviderStreamEvent(
                    ProviderStreamEventType.REASONING, " Writing greeting.txt now."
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
                    ProviderStreamEventType.REASONING,
                    "File created, ready to close skill.",
                )
            )
            _wait_gate("skill_exit")
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        ToolCall(
                            id="call_exit_fp",
                            function=FunctionCall(
                                "exit_agent",
                                {
                                    "text": "Created greeting.txt cleanly",
                                    "items": [],
                                },
                            ),
                        )
                    ],
                )
            )

        if self.child_step == 4:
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

        if self.child_step == 5:
            answer = "Sub-agent finished greeting.txt."
            request.execute_on_stream_event(
                ProviderStreamEvent(ProviderStreamEventType.RESPONSE, answer)
            )
            return ProviderResponse(AssistantMessage(answer))

        # Turn 2 child call (dedicated child_chat_container streaming check)
        self.observe_timing(InferenceTiming("prefill", 250, 50))
        request.execute_on_stream_event(
            ProviderStreamEvent(
                ProviderStreamEventType.REASONING, "Second turn chunk A"
            )
        )
        _wait_gate("turn2_reasoning")
        self.observe_timing(InferenceTiming("decode", 60))
        for chunk in (" + chunk B", " + chunk C"):
            request.execute_on_stream_event(
                ProviderStreamEvent(ProviderStreamEventType.REASONING, chunk)
            )
            time.sleep(0.15)
        _wait_gate("turn2_answer")
        self.observe_timing(None)
        answer = "Second child reply."
        request.execute_on_stream_event(
            ProviderStreamEvent(ProviderStreamEventType.RESPONSE, answer)
        )
        return ProviderResponse(AssistantMessage(answer))

    def _call_root(self, request) -> ProviderResponse:
        messages = request.get_messages()
        user_count = sum(
            message.get_role_name() == "user"
            and NATIVE_SUITE.image_result_context not in str(message.get_message())
            for message in messages
        )
        if user_count != self.root_turn:
            self.root_turn = user_count
            self.root_step = 0

        self.root_step += 1
        if self.root_turn == 1:
            if self.root_step == 1:
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            ToolCall(
                                id="call_gen_img",
                                function=FunctionCall(
                                    "generate-image",
                                    {
                                        "prompt": "crimson banner",
                                        "n": 1,
                                        "width": 640,
                                        "height": 320,
                                    },
                                ),
                            )
                        ],
                    )
                )
            if self.root_step == 2:
                return ProviderResponse(
                    AssistantMessage(
                        None,
                        tool_calls=[
                            ToolCall(
                                id="call_sub_1",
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
            self.observe_timing(InferenceTiming("preparing", None))
            _wait_gate("root_resume")
            self.observe_timing(None)
            answer = "All done with image and sub-agent."
            request.execute_on_stream_event(
                ProviderStreamEvent(ProviderStreamEventType.RESPONSE, answer)
            )
            return ProviderResponse(AssistantMessage(answer))

        if self.root_step == 1:
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        ToolCall(
                            id="call_sub_2",
                            function=FunctionCall(
                                "call_sub_agent",
                                {
                                    "sub_agent": "coding-agent",
                                    "text": "Follow-up task",
                                },
                            ),
                        )
                    ],
                )
            )
        answer = "Second root turn complete."
        request.execute_on_stream_event(
            ProviderStreamEvent(ProviderStreamEventType.RESPONSE, answer)
        )
        return ProviderResponse(AssistantMessage(answer))

    def _call_root_fail_after_skill_exit(self, request) -> ProviderResponse:
        self.root_step += 1
        if self.root_step == 1:
            return ProviderResponse(
                AssistantMessage(
                    None,
                    tool_calls=[
                        ToolCall(
                            id="call_gen_img_dt",
                            function=FunctionCall(
                                "generate-image",
                                {
                                    "prompt": "crimson banner",
                                    "n": 1,
                                    "width": 640,
                                    "height": 320,
                                },
                            ),
                        )
                    ],
                )
            )
        if self.root_step == 2:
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
        if self.root_step == 3:
            request.execute_on_stream_event(
                ProviderStreamEvent(
                    ProviderStreamEventType.REASONING,
                    "Analyzing inside deep-thinking.",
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
                                {
                                    "text": "Deep thinking summary ready",
                                    "items": [],
                                },
                            ),
                        )
                    ],
                )
            )
        raise ProviderRequestRejectedError(
            "Controlled skill-return rejection after exit_agent"
        )

    def call(self, request) -> ProviderResponse:
        messages = request.get_messages()
        system = str(messages[0].get_message() or "")
        if "You are a coding agent" in system:
            return self._call_child(request)
        if os.getenv("EXMEKH_AGENT_TEST_FAIL_AFTER_SKILL_EXIT") == "1":
            return self._call_root_fail_after_skill_exit(request)
        return self._call_root(request)


PROVIDER = ScriptedSubAgentStreamingProvider()


def observe_mock_timing(observe: TimingObserver, **kwargs):
    PROVIDER.observe_timing = observe
    return timing_client(observe, **kwargs)


agent_runner.timing_client = observe_mock_timing
agent_runner.LocalProvider = lambda *args, **kwargs: PROVIDER
agent_runner.generate_chat_title_sync = lambda *args, **kwargs: "Sub-agent stream test"
config.default_model = "mock-sub-agent-stream"
config.agent_mode = "deep_agent"
config.coding_agent_persistent_history = True
config.work_root = str(config.data_dir / "work")


async def _healthy(*args, **kwargs):
    return True, ["mock-sub-agent-stream"]


agent_runner.check_provider_health = _healthy

if __name__ == "__main__":
    config.data_dir.joinpath("work").mkdir(parents=True, exist_ok=True)
    project = session_manager.create_project(config.work_root)
    session_manager.create_session(project_id=project.id)
    main()
