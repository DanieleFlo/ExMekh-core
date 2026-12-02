"""Isolated NiceGUI application with the real node runtime and mock inference."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from threading import Event
from typing import Any, Literal

from exmekh_lib.core.history_compaction.models import CompactionDecision
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.providers.to_openai_chat_completion_request_mapper import (
    ToOpenAIChatCompletionRequestMapper,
)
from exmekh_lib.core.providers.to_openai_response_request_mapper import (
    ToOpenAIResponseRequestMapper,
)
from nicegui import app

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.agents import agent_runner
from exmekh_agent.main import main
from exmekh_agent.state.session_manager import session_manager
from exmekh_agent.ui.graph.graph_data import build_graph_data_from_session
from tests.capability_fixtures import TEST_CAPABILITIES
from tests.compaction_probe import CompactionProbeProvider
from tests.image_samples import png_bytes

provider = CompactionProbeProvider(rounds=3)
compaction_gate = Event()
compaction_gate.set()
compaction_waiting = Event()
IMAGE_PATH = "compaction-photo.png"
TEXT_EVIDENCE = "CHECKPOINT-REREAD-204 confirmed the restored file"
image_request_start = 0


def pause_summary() -> None:
    compaction_waiting.set()
    try:
        if not compaction_gate.wait(20):
            raise TimeoutError("Compaction test did not release the summary")
    finally:
        compaction_waiting.clear()


provider.on_score = pause_summary
agent_runner.LocalProvider = lambda **kwargs: provider
agent_runner.generate_chat_title_sync = lambda *args, **kwargs: "Compaction mock"
config.default_model = "compaction-probe"
config.reasoning_effort = "none"
config.capabilities_path = str(TEST_CAPABILITIES)
config.work_root = str(config.data_dir / "work")
config.base_url = f"http://{config.host}:{config.port}/provider/v1"
config.auto_compaction_threshold_percent = 80


@app.get("/provider/v1/models")
def models() -> dict[str, Any]:
    return {"data": [{"id": "compaction-probe", "context_length": 100000}]}


@app.get("/test/state")
def state() -> dict[str, Any]:
    session = session_manager.get_current_session()
    return {
        "sessions": [
            item.model_dump(mode="json") for item in session_manager.sessions.values()
        ],
        "session": session.model_dump(mode="json"),
        "graph": build_graph_data_from_session(session).model_dump(mode="json"),
        "calls": [
            [m.message_dump() for m in request.get_messages()]
            for request in provider.requests
        ],
        "compactions": len(provider.score_requests),
        "threshold": config.auto_compaction_threshold_percent,
        "compaction_waiting": compaction_waiting.is_set(),
    }


@app.post("/test/pause-compaction")
def pause_compaction() -> None:
    compaction_gate.clear()


@app.post("/test/resume-compaction")
def resume_compaction() -> None:
    compaction_gate.set()


@app.post("/test/summary-error/{enabled}")
def summary_error(enabled: bool) -> None:
    provider.summary_error = (
        RuntimeError("Mock compaction unavailable") if enabled else None
    )


def tool_script_step(name: str, arguments: dict, call_id: str, text: str | None = None):
    return AssistantMessage(
        text, tool_calls=[ToolCall(call_id, FunctionCall(name, arguments))]
    )


@app.post("/test/prepare-image-compaction/{choice}")
def prepare_image_compaction(choice: CompactionDecision) -> None:
    global image_request_start
    (Path(config.work_root) / IMAGE_PATH).write_bytes(png_bytes(size=(16, 8)))
    image_request_start = len(provider.requests)
    provider.decision = choice
    provider.script = [
        tool_script_step(
            "read-file",
            {"path": IMAGE_PATH, "start_index": 0, "end_index": 0},
            "read-initial-image",
            "Previous assistant evidence. " * 900,
        ),
        AssistantMessage("Image compaction finished"),
    ]


@app.post("/test/follow-up-image-compaction/{mode}")
def follow_up_image_compaction(
    mode: Literal["path", "cache", "inline"], output_id: str = "", path: str = ""
) -> None:
    provider.script = [AssistantMessage("Image follow-up finished")]
    if mode == "path":
        (Path(config.work_root) / IMAGE_PATH).write_bytes(
            png_bytes("green", size=(16, 8))
        )
        provider.script.insert(
            0,
            tool_script_step(
                "read-file",
                {"path": path, "start_index": 0, "end_index": 0},
                "read-compacted-image-path",
            ),
        )
    elif mode == "cache":
        provider.script.insert(
            0,
            tool_script_step(
                "read_tool_output",
                {"output_id": output_id},
                "read-compacted-image-cache",
            ),
        )


@app.post("/test/prepare-text-compaction")
def prepare_text_compaction() -> None:
    provider.decision = "one_sentence"
    provider.summary = "The checkpoint was verified."
    provider.script = [
        tool_script_step(
            "mock-tool",
            {"text": TEXT_EVIDENCE + "\nRoutine verification complete." * 800},
            "source-text",
            "The original assistant retained an additional pending step. " * 80,
        ),
        AssistantMessage("Text compaction finished"),
    ]


@app.post("/test/read-compacted-original")
def read_compacted_original(path: str) -> None:
    provider.decision = "reference_only"
    provider.script = [
        tool_script_step("inspect-file", {"path": path}, "inspect-original-text"),
        tool_script_step(
            "read-file",
            {"path": path, "start_index": 1, "end_index": 1},
            "read-original-text",
        ),
        AssistantMessage("Original text reread finished"),
    ]


def mapped_images(messages: list[dict[str, Any]]) -> list[str]:
    images = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "image_url":
                images.append(part["image_url"]["url"])
            elif part.get("type") == "input_image":
                images.append(part["image_url"])
    return images


@app.get("/test/image-compaction-requests")
def image_compaction_requests() -> list[dict[str, Any]]:
    requests = []
    for request in provider.requests[image_request_start:]:
        responses = ToOpenAIResponseRequestMapper.map_request(
            request, model=config.default_model
        )
        chat = ToOpenAIChatCompletionRequestMapper.map_request(
            request, model=config.default_model
        )
        requests.append(
            {
                "responses": mapped_images(responses["input"]),
                "chat_completions": mapped_images(chat["messages"]),
            }
        )
    return requests


if __name__ == "__main__":
    if os.getenv("EXMEKH_AGENT_TEST_COMPACTION_IMAGES") == "1":
        fixtures = config.data_dir / "capabilities"
        shutil.copytree(TEST_CAPABILITIES, fixtures, dirs_exist_ok=True)
        preset = fixtures / "hds" / "main.md"
        text = preset.read_text(encoding="utf-8")
        preset.write_text(
            text.replace(
                "sub-tools:\n", "sub-tools:\n  - read-file\n  - inspect-file\n", 1
            ),
            encoding="utf-8",
        )
        config.capabilities_path = str(fixtures)
    config.data_dir.joinpath("work").mkdir(parents=True, exist_ok=True)
    project = session_manager.create_project(config.work_root)
    session_manager.create_session(project_id=project.id)
    main()
