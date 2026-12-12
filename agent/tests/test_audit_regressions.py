"""Verify the Agent audit against persisted records and simulated providers."""

import asyncio
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import httpx2
import pytest
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from nicegui import ui
from nicegui.client import Client
from nicegui.page import page
from openai import DefaultHttpxClient
from PIL import Image

from exmekh_agent.config import AppConfig, config
from exmekh_agent.exmekh_bridge.agents import agent_runner
from exmekh_agent.exmekh_bridge.agents.cancellation import TurnCancellation
from exmekh_agent.exmekh_bridge.agents.collector import TurnStreamCollector
from exmekh_agent.exmekh_bridge.capabilities import capability_repository
from exmekh_agent.exmekh_bridge.capabilities.capability_repository import (
    CapabilityRepository,
)
from exmekh_agent.exmekh_bridge.history.converter import (
    exmekh_messages_to_chat_messages,
    exmekh_messages_to_session,
    session_to_exmekh_messages,
)
from exmekh_agent.exmekh_bridge.history.pasted_input import (
    create_staged_attachment_from_file,
    create_staged_attachments_from_text,
    prepare_user_input,
)
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    ProjectSettings,
    QueuedMessage,
)
from exmekh_agent.exmekh_bridge.providers.turn_transport import TurnTransport
from exmekh_agent.state.active_turns import ActiveTurnRegistry, active_turns
from exmekh_agent.state.json_store import JsonRecordStore
from exmekh_agent.state.session_manager import SessionManager
from exmekh_agent.state.temp_storage import TempStorage
from exmekh_agent.ui.chat import page_controller
from exmekh_agent.ui.chat.chat_export import export_chat
from exmekh_agent.ui.chat.input_bar import InputBarComponent
from exmekh_agent.ui.chat.message_text import message_display_text
from exmekh_agent.ui.chat.page_controller import ChatPageController
from exmekh_agent.ui.settings import system_pages
from exmekh_agent.ui.shared import folder_picker


@pytest.mark.parametrize("operation", ["delete", "edit"])
def test_slow_profile_save_preserves_newer_chat_state(tmp_path, monkeypatch, operation):
    sessions = SessionManager(tmp_path / "chats")
    chat = sessions.get_current_session()
    original = ChatMessage(role="user", content="Prima versione")
    assert sessions.add_message(chat, original)
    pending, resume = Event(), Event()
    save_session = sessions.save_session

    def delayed_save(snapshot):
        pending.set()
        if not resume.wait(10):
            raise TimeoutError("La prova non ha sbloccato la scrittura")
        return save_session(snapshot)

    def change():
        if operation == "delete":
            sessions.delete_session(chat.id)
        else:
            assert sessions.edit_message(
                chat, original.id, ChatMessage(role="user", content="Versione corretta")
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            with monkeypatch.context() as patch:
                patch.setattr(sessions, "save_session", delayed_save)
                saving = pool.submit(sessions.save_chat_agent, chat.id, "creative")
                assert pending.wait(5)
            changed = pool.submit(change)
            # The edit/delete must wait for the full profile transaction.
            with pytest.raises(FutureTimeout):
                changed.result(timeout=0.1)
        finally:
            resume.set()
        assert saving.result(timeout=5)
        changed.result(timeout=5)

    restored = SessionManager(tmp_path / "chats").get_session(chat.id)
    if operation == "delete":
        assert restored is None
    else:
        assert (
            restored is not None and restored.messages[0].content == "Versione corretta"
        )


def test_restarting_during_child_call_allows_next_call(tmp_path):
    sessions = SessionManager(tmp_path / "chats")
    project = sessions.create_project(tmp_path)
    chat = sessions.create_session(project_id=project.id)
    child = chat.start_sub_agent_conversation(
        "child", "main/worker", True, "Prima domanda"
    )
    assert sessions.save_session(chat)
    restored = SessionManager(tmp_path / "chats").get_session(chat.id)
    assert restored.sub_agent_conversations[0].status == "error"
    saved = sessions.read_conversation_record(chat.id)
    assert '"is_streaming": false' in saved
    restored.start_sub_agent_conversation(child.id, child.path, True, "Seconda domanda")
    assert restored.sub_agent_conversations[0].messages[-2].content == "Seconda domanda"


@pytest.mark.asyncio
async def test_stop_before_first_step_releases_chat():
    registry = ActiveTurnRegistry()
    task = asyncio.create_task(asyncio.sleep(0))
    registry.start("chat", task, TurnStreamCollector(), started_at=0)
    assert registry.stop("chat")
    await asyncio.gather(task, return_exceptions=True)
    await asyncio.sleep(0)
    assert not registry.is_running("chat")


def test_paste_preserves_instruction_between_large_code_blocks(tmp_path):
    storage = TempStorage(tmp_path, "stage")
    block = "```text\n" + "word " * 1800 + "\n```"
    instruction = "Confronta i due blocchi e segnala le differenze."
    pasted = "\n".join([block, instruction, block])
    attachments = create_staged_attachments_from_text(pasted, storage=storage)
    message = prepare_user_input("", storage=storage, attachments=attachments)
    delivered = [message.prompt, *(item.file_path.read_text() for item in attachments)]
    assert any(instruction in part for part in delivered)


@pytest.mark.asyncio
async def test_unsaved_answer_keeps_next_message_in_queue(tmp_path, monkeypatch):
    sessions = SessionManager(tmp_path / "chats")
    chat = sessions.get_current_session()
    assert sessions.add_message(chat, ChatMessage(role="user", content="Domanda"))
    chat.add_queued_message("Domanda successiva")
    assert sessions.save_session(chat)
    client = Client(page("/regression-queue"))
    controller = ChatPageController(client, sessions=sessions)
    monkeypatch.setattr(
        page_controller, "run_agent_turn", AsyncMock(return_value="Risposta")
    )
    add_message = sessions.add_message
    monkeypatch.setattr(sessions, "add_message", Mock(return_value=False))
    dispatch = Mock()
    monkeypatch.setattr(controller, "_send_user_message", dispatch)
    with client:
        await controller._run_turn(
            session=chat,
            user_text="Domanda",
            prior_history=[],
            collector=TurnStreamCollector(),
            generate_title=False,
            title_text="Domanda",
        )
    dispatch.assert_not_called()
    monkeypatch.setattr(sessions, "add_message", add_message)
    with client:
        controller.resume_queue()
    dispatch.assert_called_once()
    assert chat.messages[-1].content == "Risposta"
    assert (
        SessionManager(tmp_path / "chats").get_session(chat.id).messages[-1].content
        == "Risposta"
    )


@pytest.mark.asyncio
async def test_unsupported_image_edit_keeps_previous_answer(tmp_path, monkeypatch):
    sessions = SessionManager(tmp_path / "chats")
    project = sessions.create_project(tmp_path)
    chat = sessions.create_session(project_id=project.id)
    question = ChatMessage(role="user", content="Prima domanda")
    answer = ChatMessage(role="assistant", content="Prima risposta")
    assert sessions.add_message(chat, question) and sessions.add_message(chat, answer)
    buffer = BytesIO()
    Image.new("RGB", (1, 1)).save(buffer, format="PNG")
    attachment = create_staged_attachment_from_file(
        "foto.png", buffer.getvalue(), storage=sessions.temp_storage(chat)
    )
    client = Client(page("/regression-edit"))
    controller = ChatPageController(client, sessions=sessions)
    controller._core_profile = SimpleNamespace(available_features=[])
    monkeypatch.setattr(ui, "notify", Mock())
    monkeypatch.setattr(controller, "_start_turn", Mock())
    with client:
        assert not controller._can_send([attachment])
        saved = await controller.edit_message(
            chat.id, question.id, "Domanda con foto", attachments=[attachment]
        )
    restored = SessionManager(tmp_path / "chats").get_session(chat.id)
    assert not saved and restored.messages == [question, answer]


@pytest.mark.asyncio
async def test_failed_composer_send_retains_text_and_attachment(tmp_path, monkeypatch):
    sessions = SessionManager(tmp_path / "chats")
    chat = sessions.get_current_session()
    client = Client(page("/audit-draft"))
    controller = ChatPageController(client, sessions)
    started, release = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()
    attachment = create_staged_attachment_from_file(
        "file.txt", b"file data", storage=TempStorage(tmp_path / "work")
    )
    prepare = page_controller.prepare_user_input

    def prepare_slowly(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(page_controller, "prepare_user_input", prepare_slowly)
    monkeypatch.setattr(
        sessions, "temp_storage", lambda _: TempStorage(tmp_path / "work")
    )
    monkeypatch.setattr(sessions, "add_message", Mock(return_value=False))
    with client:
        bar = InputBarComponent(
            on_send=controller.start_send,
            on_send_with_attachments=controller.start_send,
            on_stop=lambda: None,
            on_draft_changed=controller._input_draft_changed,
        )
        bar.build()
        bar.set_session_id(chat.id)
        bar.set_text("First draft")
        bar.staged_attachments.append(attachment)
        bar._trigger_send()
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert bar.textarea.value == "First draft"
            assert bar.staged_attachments == [attachment]
            bar.set_text("Next draft")
        finally:
            release.set()
        await asyncio.gather(*controller._background_tasks)
        await asyncio.gather(*controller._background_tasks)
        assert bar.textarea.value == "First draft\n\nNext draft"
        assert bar.staged_attachments == [attachment]
        assert attachment.file_path.exists()
    assert SessionManager(tmp_path / "chats").draft_text(chat.id) == bar.textarea.value
    assert not chat.messages


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["turn", "title", "title_timeout"])
async def test_cancellation_interrupts_provider_before_headers_and_releases_worker_lock(
    monkeypatch,
    operation,
):
    entered, closed = asyncio.Event(), asyncio.Event()
    stalled = None

    async def serve(reader, writer):
        nonlocal stalled
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            if headers.startswith(b"GET /silent/models "):
                stalled = writer
                entered.set()
                await reader.read()
                closed.set()
                return
            body = b'{"data":[{"id":"test-model"}]}'
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    def start(prompt):
        return asyncio.create_task(
            agent_runner.run_agent_turn(
                prompt,
                model="test-model",
                on_token=lambda *_: None,
                on_reasoning=lambda *_: None,
                on_tool_event=lambda *_: None,
            )
        )

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setattr(agent_runner, "_run_agent_with_provider", lambda *_: "finished")

    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        endpoint = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        monkeypatch.setattr(config, "base_url", endpoint + "/silent")
        if operation == "title_timeout":
            monkeypatch.setattr(
                agent_runner,
                "TITLE_GENERATION",
                replace(agent_runner.TITLE_GENERATION, timeout_seconds=0.75),
            )
        first = (
            start("first")
            if operation == "turn"
            else asyncio.create_task(
                agent_runner.generate_chat_title("Automatic title", model="test-model")
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            config.base_url = endpoint + "/ready"
            following = start("second")
            if operation == "title_timeout":
                assert await asyncio.wait_for(first, timeout=3) == "Automatic title"
            else:
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
            assert await asyncio.wait_for(following, timeout=5) == "finished"
            assert closed.is_set()
        finally:
            if stalled is not None:
                stalled.close()
            if not first.done():
                first.cancel()
                await asyncio.gather(first, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancel_closes_stream_waiting_for_more_bytes():
    reading, closed = asyncio.Event(), asyncio.Event()

    class SilentStream(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield b"first token"
            reading.set()
            await asyncio.Future()

        async def aclose(self):
            closed.set()

    async def respond(_):
        return httpx2.Response(200, stream=SilentStream())

    token = TurnCancellation(asyncio.get_running_loop())
    transport = TurnTransport(
        token, httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    )

    def consume():
        with DefaultHttpxClient(transport=transport) as client:
            with client.stream("GET", "http://local.test") as response:
                return list(response.iter_raw())

    worker = asyncio.create_task(asyncio.to_thread(consume))
    try:
        await asyncio.wait_for(reading.wait(), timeout=5)
    finally:
        token.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(worker, timeout=5)
    assert closed.is_set()


async def test_turn_transport_forwards_already_decoded_response():
    async def respond(request):
        assert await request.aread() == b"request"
        response = httpx2.Response(200, content=b"decoded")
        response.headers.update(
            {"Content-Encoding": "gzip", "Content-Length": "99", "X-Source": "fixture"}
        )
        return response

    token = TurnCancellation(asyncio.get_running_loop())
    transport = TurnTransport(
        token, httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
    )

    def consume():
        try:
            return transport.handle_request(
                httpx2.Request("POST", "http://local.test", content=b"request")
            )
        finally:
            transport.close()

    response = await asyncio.to_thread(consume)
    assert response.content == b"decoded"
    assert response.headers["content-length"] == "7"
    assert "content-encoding" not in response.headers
    assert response.headers["x-source"] == "fixture"


@pytest.mark.asyncio
async def test_slow_attachment_preparation_preserves_cross_page_send_order(
    tmp_path, monkeypatch
):
    sessions = SessionManager(tmp_path / "chats")
    a = Client(page("/audit-first"))
    b = Client(page("/audit-second"))
    first = ChatPageController(a, sessions.for_view())
    second = ChatPageController(b, sessions.for_view())
    started, release = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()
    prepare = page_controller.prepare_user_input
    delivered = []

    def delayed_prepare(text, **kwargs):
        if text == "first":
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
        return prepare(text, **kwargs)

    def send(_, message, **kwargs):
        delivered.append(message.content)
        return True

    monkeypatch.setattr(page_controller, "prepare_user_input", delayed_prepare)
    monkeypatch.setattr(first, "_send_user_message", send)
    monkeypatch.setattr(second, "_send_user_message", send)
    with a:
        initial = first.start_send("first")
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        with b:
            following = second.start_send("second")
        await asyncio.sleep(0)
        assert not delivered
    finally:
        release.set()
    assert await asyncio.wait_for(asyncio.gather(initial, following), timeout=5) == [
        True,
        True,
    ]
    assert delivered == ["first", "second"]


def test_observer_renders_a_turn_that_finished_between_polls(tmp_path, monkeypatch):
    sessions = SessionManager(tmp_path / "chats")
    chat = sessions.get_current_session()
    client = Client(page("/audit-observer"))
    controller = ChatPageController(client, sessions.for_view())
    controller.chat_view = Mock()
    monkeypatch.setattr(controller, "update_context_usage", Mock())
    with client:
        controller._sync_active_turn()
        assert sessions.add_message(chat, ChatMessage(role="user", content="Question"))
        assert sessions.add_message(
            chat, ChatMessage(role="assistant", content="Answer")
        )
        controller._sync_active_turn()
    controller.chat_view.finalize_session_stream.assert_called_once_with(chat.id)
    with client:
        assert sessions.update_title(chat, "New title while the editor is open")
        controller._sync_active_turn()
    controller.chat_view.finalize_session_stream.assert_called_once_with(chat.id)


def test_same_canonical_project_cannot_be_created_concurrently(tmp_path, monkeypatch):
    sessions = SessionManager(tmp_path / "chats")
    pending, resume = Event(), Event()
    save_project = sessions.save_project

    def delayed_save(project):
        pending.set()
        assert resume.wait(5)
        save_project(project)

    monkeypatch.setattr(sessions, "save_project", delayed_save)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(sessions.create_project, tmp_path)
        try:
            assert pending.wait(5)
            second = pool.submit(
                sessions.create_project, str(tmp_path / "chats" / "..")
            )
            with pytest.raises(FutureTimeout):
                second.result(timeout=0.1)
        finally:
            resume.set()
        project = first.result(timeout=5)
        with pytest.raises(ValueError, match="already uses"):
            second.result(timeout=5)
    assert [item.id for item in SessionManager(tmp_path / "chats").list_projects()] == [
        project.id
    ]


@pytest.mark.asyncio
async def test_cancelled_project_preferences_commit_still_updates_memory(
    tmp_path, monkeypatch
):
    sessions = SessionManager(tmp_path / "chats")
    project = sessions.create_project(tmp_path)
    chat = sessions.create_session(project_id=project.id)
    save_existing = JsonRecordStore.save_existing
    loop = asyncio.get_running_loop()
    started, applied, resume = asyncio.Event(), asyncio.Event(), Event()
    apply = sessions._apply_project_settings

    def delayed_save(store, record_id, record):
        loop.call_soon_threadsafe(started.set)
        assert resume.wait(5)
        return save_existing(store, record_id, record)

    def observe_application(*args):
        apply(*args)
        loop.call_soon_threadsafe(applied.set)

    monkeypatch.setattr(JsonRecordStore, "save_existing", delayed_save)
    monkeypatch.setattr(sessions, "_apply_project_settings", observe_application)
    saving = asyncio.create_task(
        sessions.save_project_settings_async(
            project.id, ProjectSettings(agent_profile="creative")
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        saving.cancel()
        with pytest.raises(asyncio.CancelledError):
            await saving
    finally:
        resume.set()
    await asyncio.wait_for(applied.wait(), timeout=5)
    assert project.settings.agent_profile == chat.settings.agent_profile == "creative"
    restored = SessionManager(tmp_path / "chats").get_project(project.id)
    assert restored.settings.agent_profile == "creative"


def test_failed_new_conversation_does_not_publish(tmp_path, monkeypatch):
    sessions = SessionManager(tmp_path / "chats")
    chat = sessions.get_current_session()
    monkeypatch.setattr(
        sessions._session_store, "save", Mock(side_effect=OSError("disk unavailable"))
    )
    with pytest.raises(OSError, match="new conversation"):
        sessions.create_session()
    assert sessions.get_current_session() is chat
    assert sessions.list_sessions(None) == [chat]


def test_failed_queue_reorder_does_not_publish(tmp_path, monkeypatch):
    sessions = SessionManager(tmp_path / "chats")
    chat = sessions.get_current_session()
    a = chat.add_queued_message("First")
    b = chat.add_queued_message("Second")
    assert sessions.save_session(chat)
    monkeypatch.setattr(
        sessions._session_store, "save", Mock(side_effect=OSError("disk unavailable"))
    )
    client = Client(page("/audit-reorder"))
    controller = ChatPageController(client, sessions)
    with client:
        controller.reorder_queued_message(b.id, a.id, "before")
    assert chat.queued_messages == [a, b]
    assert SessionManager(tmp_path / "chats").get_session(chat.id).queued_messages == [
        a,
        b,
    ]


def test_identical_design_reuses_its_compiled_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "data_dir", tmp_path)
    repository = CapabilityRepository()
    design = repository.default_design("generic")
    first = repository.compile(design)
    second = repository.compile(design)
    assert first == second
    assert list(repository.generated_directory.iterdir()) == [first._directory]
    assert first.capabilities_for(design.root_id).is_dir()


def test_simultaneous_capability_copy_publishes_one_complete_file(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "data_dir", tmp_path)
    repository = CapabilityRepository()
    skill = next(node for node in repository.catalog() if node.kind == "skill")
    # Both callers see an empty catalog for the destination name.
    current_catalog = repository.catalog()
    monkeypatch.setattr(repository, "catalog", lambda: current_catalog)
    ready = Barrier(2, timeout=5)
    markdown_parts = capability_repository.markdown_parts

    def parse(content):
        ready.wait()
        return markdown_parts(content)

    monkeypatch.setattr(capability_repository, "markdown_parts", parse)

    def copy(instructions):
        return repository.copy_capability(
            skill, "audit-copy", f"---\ndescription: Copy\n---\n{instructions}\n"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        copies = [pool.submit(copy, text) for text in ("First", "Second")]
        winners = []
        for result in copies:
            try:
                winners.append(result.result(timeout=5))
            except ValueError as error:
                assert "already exists" in str(error)
    assert len(winners) == 1
    winner = winners[0]
    assert Path(winner.source).read_text(encoding="utf-8") == winner.content


def test_switching_endpoint_with_no_reported_context_uses_configured_fallback():
    cfg = AppConfig(
        base_url="http://first.test/v1", default_model="shared", context_length=22000
    )
    cfg.set_model_context_length("shared", 8192)
    assert cfg.get_context_length() == 8192
    cfg.base_url = "http://second.test/v1"
    cfg.select_available_model(["shared"])
    assert cfg.get_server_context_length("shared", cfg.base_url) is None
    assert cfg.get_context_length() == 22000
    cfg.base_url = "http://first.test/v1/"
    assert cfg.get_context_length() == 8192


@pytest.mark.parametrize(
    "effort, expected", [("high", "high"), (" HIGH ", "high"), ("obsolete", "none")]
)
def test_preferences_accept_runner_reasoning_values(effort, expected, monkeypatch):
    monkeypatch.setattr(config, "reasoning_effort", effort)
    client = Client(page("/audit-client-settings"))
    with client:
        system_pages.client_preferences("/", startup_job=None)
    reasoning = next(
        element
        for element in client.elements.values()
        if isinstance(element, ui.select) and "high" in element.options
    )
    assert reasoning.value == expected


@pytest.mark.asyncio
async def test_health_and_sdk_clients_accept_socks_environment(monkeypatch):
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:1080")
    monkeypatch.delenv("all_proxy", raising=False)
    with DefaultHttpxClient():
        async with httpx.AsyncClient():
            async with httpx2.AsyncClient():
                pass


def test_server_entry_point_loads_without_tk(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['tkinter'] = None; "
            "from pathlib import Path; from exmekh_agent.config import config; "
            "config.data_dir = Path(sys.argv[1]); import exmekh_agent.main",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_folder_picker_remains_optional(monkeypatch):
    monkeypatch.setattr(folder_picker, "tkinter", None)
    with pytest.raises(OSError, match="Enter the folder path manually"):
        folder_picker.pick_folder_dialog()


def test_folder_picker_translates_tk_display_error(monkeypatch):
    class DisplayError(Exception):
        pass

    window = Mock()
    toolkit = Mock(TclError=DisplayError)
    toolkit.Tk.return_value = window
    choose = Mock()
    choose.askdirectory.side_effect = DisplayError("Display disconnected")
    monkeypatch.setattr(folder_picker, "tkinter", toolkit)
    monkeypatch.setattr(folder_picker, "filedialog", choose)
    with pytest.raises(OSError, match="Display disconnected") as error:
        folder_picker.pick_folder_dialog()
    assert isinstance(error.value.__cause__, DisplayError)
    window.destroy.assert_called_once()


def test_unicode_filename_fits_component_limit(tmp_path):
    path, _ = TempStorage(tmp_path).write_file("\U0001f600" * 59 + ".txt", b"data")
    assert len(path.name.encode("utf-8")) <= 255
    assert path.suffix == ".txt"
    assert path.read_bytes() == b"data"


@pytest.mark.parametrize("include_history", [False, True])
def test_markdown_keeps_file_only_messages_and_steering(include_history):
    chat = ChatSession(
        messages=[
            ChatMessage(role="user", attachment_paths=["tmp/report.txt"]),
            ChatMessage(
                role="assistant",
                content="Answer",
                steering_messages=[
                    QueuedMessage(text="", attachment_paths=["tmp/next.txt"])
                ],
            ),
        ]
    )
    export = export_chat(chat, "markdown", include_history=include_history)
    assert "tmp/report.txt" in export
    assert "tmp/next.txt" in export


def test_display_keeps_blank_lines_inside_code():
    text = "```python\nprint('a')\n\n\n\nprint('b')\n```"
    message = ChatMessage(role="user", content=text)
    assert message_display_text(message) == text
    # Removing a synthetic reference must not touch the user's code.
    message.content += '\n\n<user_input_file path="tmp/file.txt">file</user_input_file>'
    assert message_display_text(message) == text


def test_bridge_preserves_split_and_completed_child_trace():
    chat = ChatSession(title="Original")
    answer = ChatMessage(role="assistant", content="answer")
    chat.add_message(ChatMessage(role="user", content="question"))
    child = chat.start_sub_agent_conversation(
        "child", "main/child", True, "child request"
    )
    child.complete_call("child answer", [])
    chat.add_message(answer)
    split = chat.split_after(answer.id, 1)
    restored = exmekh_messages_to_session(session_to_exmekh_messages(split))
    assert restored == split


def test_model_file_read_is_a_tool_even_with_path_argument():
    read = ToolCall(
        id="read",
        function=FunctionCall(name="read-file", arguments={"path": "file.txt"}),
    )
    messages = exmekh_messages_to_chat_messages(
        [AssistantMessage(content="", tool_calls=[read])]
    )
    assert [item.tool_name for item in messages[0].tool_events] == ["read-file"]
    assert messages[0].skills == []


@pytest.mark.parametrize("path", ["", "  ", "\t"])
def test_empty_project_folder_does_not_create_project(path, tmp_path):
    sessions = SessionManager(tmp_path / "chats")
    with pytest.raises(ValueError, match="existing project folder"):
        sessions.create_project(path)
    assert not sessions.list_projects()


@pytest.mark.asyncio
async def test_edit_waits_if_interrupted_answer_cannot_be_saved(tmp_path, monkeypatch):
    sessions = SessionManager(tmp_path / "chats")
    chat = sessions.get_current_session()
    question = ChatMessage(role="user", content="Original")
    interrupted = ChatMessage(role="assistant", content="Interrupted answer")
    assert sessions.add_message(chat, question)
    client = Client(page("/audit-edit-pending"))
    controller = ChatPageController(client, sessions)
    monkeypatch.setattr(controller, "_start_turn", Mock())
    monkeypatch.setattr(sessions, "add_message", Mock(return_value=False))

    async def stop(_):
        active_turns.retain_response(chat.id, interrupted)

    monkeypatch.setattr(active_turns, "stop_and_wait", stop)
    with client:
        assert not await controller.edit_message(chat.id, question.id, "Replacement")
    controller._start_turn.assert_not_called()
    assert active_turns.pending_response(chat.id) == interrupted
    assert SessionManager(sessions.storage_dir).get_session(chat.id).messages == [
        question
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "destination, features",
    [("llm", ["images"]), ("image", ["vision"]), ("both", ["vision"])],
)
async def test_queue_revalidates_current_attachment_destinations(
    tmp_path, monkeypatch, destination, features
):
    sessions = SessionManager(tmp_path / "chats")
    chat = sessions.get_current_session()
    buffer = BytesIO()
    Image.new("RGB", (1, 1)).save(buffer, format="PNG")
    attachment = create_staged_attachment_from_file(
        "photo.png", buffer.getvalue(), storage=TempStorage(tmp_path / "work")
    )
    attachment.select_image_destination(destination)
    message = prepare_user_input(
        "Queued image", attachments=[attachment], storage=TempStorage(tmp_path / "work")
    ).to_chat_message()
    assert sessions.enqueue_message(chat, message)
    client = Client(page("/audit-queue-capabilities"))
    controller = ChatPageController(client, sessions)
    controller._core_profile = SimpleNamespace(available_features=features)
    monkeypatch.setattr(controller, "_start_turn", Mock())
    with client:
        controller.resume_queue()
        queued = chat.find_queued_message(message.id)
        assert queued is not None
        controller._core_profile = SimpleNamespace(
            available_features=["vision", "images"]
        )
        controller.resume_queue()
    controller._start_turn.assert_called_once()
    assert [item.id for item in chat.messages] == [message.id]
    assert chat.queued_messages == []


@pytest.mark.asyncio
async def test_steering_queue_and_answer_commit_together(tmp_path, monkeypatch):
    sessions = SessionManager(tmp_path / "chats")
    chat = sessions.get_current_session()
    question = ChatMessage(role="user", content="Question")
    guidance = ChatMessage(role="user", content="Correction")
    assert sessions.add_message(chat, question)
    assert sessions.enqueue_message(chat, guidance)
    collector = TurnStreamCollector()
    received = []
    collector.steering.bind(received.append, history_start=2)
    task = asyncio.create_task(asyncio.sleep(60))
    active_turns.start(chat.id, task, collector, started_at=0)
    page_client = Client(page("/audit-steering-claim"))
    controller = ChatPageController(page_client, sessions)
    try:
        with page_client:
            controller.steer_queued_message(guidance.id)
            controller.steer_queued_message(guidance.id)
            controller.delete_queued_message(guidance.id)
        assert received == [guidance.content]
        assert sessions.take_queued_message(chat, guidance.id) is None
        assert not sessions.add_message(chat, guidance, from_queue=True)
        restored = SessionManager(sessions.storage_dir).get_session(chat.id)
        assert [item.id for item in restored.queued_messages] == [guidance.id]
        answer = collector.build_message(response="Result")
        real_save = sessions._session_store.save
        monkeypatch.setattr(
            sessions._session_store, "save", Mock(side_effect=OSError("disk full"))
        )
        assert not sessions.add_message(chat, answer)
        assert [item.id for item in chat.queued_messages] == [guidance.id]
        monkeypatch.setattr(sessions._session_store, "save", real_save)
        assert sessions.add_message(chat, answer)
        restored = SessionManager(sessions.storage_dir).get_session(chat.id)
        assert restored.queued_messages == []
        assert [item.id for item in restored.messages[-1].steering_messages] == [
            guidance.id
        ]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize(
    "opener, closer", [("```xml\n", "\n```"), ("~~~~xml\n", "\n~~~~"), ("`", "`")]
)
def test_literal_attachment_markup_in_code_stays_visible_and_is_not_linked(
    tmp_path, opener, closer
):
    text = (
        opener
        + '<user_input_file path="tmp/example.md">Example</user_input_file>'
        + closer
    )
    storage = TempStorage(tmp_path)
    message = prepare_user_input(text, storage=storage).to_chat_message()
    assert message_display_text(message) == text
    assert not message.attachment_paths
    session = ChatSession(messages=[message])
    markdown = export_chat(session, "markdown", include_history=True)
    assert text in markdown
    assert "Attachment " not in markdown


def test_revisiting_chat_restores_newly_stashed_attachments(tmp_path):
    sessions = SessionManager(tmp_path / "chats")
    first = sessions.get_current_session()
    second = sessions.create_session("Other")
    client = Client(page("/audit-late-draft"))
    attachment = create_staged_attachment_from_file(
        "late.txt", b"Retain", storage=TempStorage(tmp_path / "work")
    )
    with client:
        bar = InputBarComponent(
            lambda _: None,
            lambda: None,
            take_staged_draft=sessions.take_draft_attachments,
        )
        bar.build()
        bar.set_session_id(first.id)
        bar.set_session_id(second.id)
        sessions.stash_draft_attachments(first.id, [attachment])
        bar.set_session_id(first.id)
        assert bar.staged_attachments == [attachment]
        bar.set_session_id(second.id)
        bar.set_session_id(first.id)
        assert bar.staged_attachments == [attachment]


@pytest.mark.asyncio
async def test_manual_queue_resume_waits_for_conversation_update(tmp_path, monkeypatch):
    sessions = SessionManager(tmp_path / "chats")
    chat = sessions.get_current_session()
    assert sessions.enqueue_message(chat, ChatMessage(role="user", content="Queued"))
    client = Client(page("/audit-queue-resume"))
    controller = ChatPageController(client, sessions)
    monkeypatch.setattr(controller, "_start_turn", Mock())
    with client:
        async with active_turns.updating(chat.id):
            controller.resume_queue()
            await asyncio.sleep(0)
            controller._start_turn.assert_not_called()
            assert len(chat.queued_messages) == 1
        await asyncio.gather(*controller._background_tasks)
    controller._start_turn.assert_called_once()
    assert not chat.queued_messages
