import asyncio
import inspect
from contextlib import nullcontext
from datetime import UTC, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from nicegui import Client, core, ui

from exmekh_agent.exmekh_bridge.models import ChatMessage, ChatSession
from exmekh_agent.exmekh_bridge.providers.core_management import (
    CheckpointFile,
    CheckpointPolicy,
    CheckpointStorage,
    CheckpointUsage,
    CoreProblem,
)
from exmekh_agent.state.temp_storage import TempFileInfo
from exmekh_agent.state.temporary_files import TemporaryFile, TemporaryInventory
from exmekh_agent.ui.resources import ui_text
from exmekh_agent.ui.settings import (
    chat_history_page,
    checkpoints_page,
    temporary_files_page,
)


class SettingsPage:
    """Use isolated NiceGUI elements with explicitly driven asynchronous timers."""

    def __init__(self) -> None:
        self.client = Client(ui.page("/settings-test"))
        self.timers = []
        self.handlers = {}

    def set_timer(self, _interval, callback, *, once):
        assert once
        self.timers.append(callback)

    def elements(self, kind):
        return [
            item for item in self.client.elements.values() if isinstance(item, kind)
        ]

    def element(self, kind, **props):
        return next(
            item
            for item in self.elements(kind)
            if all(item.props.get(key) == value for key, value in props.items())
        )

    def shows(self, text: str) -> bool:
        return any(text in item.text for item in self.elements(ui.label))

    def action(self, key: str, **values):
        return self.click_handler(self.element(ui.button, label=ui_text(key, **values)))

    def click_handler(self, button):
        return self.handlers[button.id]

    async def invoke(self, callback):
        with self.client:
            result = callback()
            if inspect.isawaitable(result):
                await result
            await asyncio.sleep(0)


@pytest.fixture
async def settings(monkeypatch):
    page = SettingsPage()
    original_on_click = ui.button.on_click

    def capture_on_click(button, handler):
        page.handlers[button.id] = handler
        return original_on_click(button, handler)

    monkeypatch.setattr(ui.button, "on_click", capture_on_click)
    monkeypatch.setattr(core, "loop", asyncio.get_running_loop())
    monkeypatch.setattr(ui, "timer", page.set_timer)
    monkeypatch.setattr(ui, "notify", Mock())
    for module in (chat_history_page, checkpoints_page, temporary_files_page):
        monkeypatch.setattr(module, "page", lambda *_args, **_kwargs: nullcontext())
    yield page
    if not page.client.is_deleted:
        page.client.delete()


def _session(title, project_id=None):
    return ChatSession(
        title=title,
        project_id=project_id,
        updated_at=0,
        messages=[ChatMessage(role="user", content="A stored prompt")],
    )


@pytest.mark.parametrize("count", [0, 14])
async def test_chat_history_handles_empty_filtered_and_paginated_results(
    settings, monkeypatch, tmp_path, count
):
    project = SimpleNamespace(id="reference", name="Reference material")
    records = [
        _session(f"Conversation {i}", project.id if i % 2 else None)
        for i in range(count)
    ]
    manager = Mock(storage_dir=tmp_path)
    manager.list_projects.return_value = [project]
    manager.list_sessions_sorted.return_value = [ChatSession(), *records]
    manager.get_project.return_value = project
    monkeypatch.setattr(chat_history_page, "session_manager", manager)
    monkeypatch.setattr(
        chat_history_page,
        "browser_timezone",
        AsyncMock(return_value=timezone(timedelta(hours=2))),
    )
    await settings.invoke(
        lambda: chat_history_page.chat_history_page("/", startup_job=None)
    )
    if not records:
        assert settings.shows(ui_text("system_settings.no_records"))
        assert not settings.elements(ui.input)
        assert not settings.timers
        return

    assert settings.shows("Conversation 11")
    assert not settings.shows("Conversation 13")
    await settings.invoke(settings.action("system_settings.more_records"))
    assert settings.shows("Conversation 13")
    search = settings.element(ui.input, label=ui_text("system_settings.search_records"))
    location = settings.element(
        ui.select, label=ui_text("system_settings.chat_history_location")
    )

    async def change_filters():
        search.value = "unknown record"
        location.value = project.id

    await settings.invoke(change_filters)
    assert settings.shows(ui_text("system_settings.no_matching_records"))
    await settings.invoke(settings.action("system_settings.chat_history_clear_filters"))
    assert search.value == ""
    assert location.value == chat_history_page.ALL_LOCATIONS
    assert settings.shows("Conversation 11")
    assert not settings.shows("Conversation 13")

    download = settings.action("system_settings.download_record")
    # The browser can return its timezone between pointerdown and click.
    assert settings.shows("00:00")
    await settings.invoke(settings.timers[0])
    assert settings.shows("02:00")
    assert settings.action("system_settings.download_record") is download
    manager.read_conversation_record.side_effect = OSError("record unavailable")
    errors = Mock()
    monkeypatch.setattr(chat_history_page, "notify_error", errors)
    await settings.invoke(download)
    assert str(errors.call_args.args[0]) == "record unavailable"
    settings.client.delete()
    await download()
    errors.assert_called_once()
    manager.read_conversation_record.side_effect = None
    manager.read_conversation_record.return_value = "{}"
    publisher = Mock()
    monkeypatch.setattr(ui.download, "content", publisher)
    await download()
    publisher.assert_not_called()
    await settings.timers[0]()


def _checkpoint_storage(count=2, *, directory="/checkpoints", policy=None):
    return CheckpointStorage(
        durable=CheckpointUsage(files=count, bytes=count * 64),
        agentic=CheckpointUsage(files=bool(count), bytes=64 if count else 0),
        directory=directory,
        policy=policy,
        system_prompt_hits=4 if count else 0,
        checkpoints=[
            CheckpointFile(
                name=f"{i:040x}.kv",
                path=f"/checkpoints/{i:040x}.kv",
                bytes=64,
                kind="future" if i % 2 else "system_prompt",
                tokens=None,
                hits=None,
            )
            for i in range(count)
        ],
    )


@pytest.fixture
def checkpoint_core(monkeypatch):
    core = Mock(
        checkpoint_storage=AsyncMock(),
        delete_checkpoint=AsyncMock(),
        delete_checkpoints=AsyncMock(),
        save_checkpoint_policy=AsyncMock(),
    )
    monkeypatch.setattr(checkpoints_page, "CoreClient", lambda: core)
    monkeypatch.setattr(checkpoints_page, "notify_error", Mock())
    return core


async def _open_checkpoints(settings, core, storage):
    core.checkpoint_storage.return_value = storage
    await settings.invoke(
        lambda: checkpoints_page.checkpoints_page("/", startup_job=None)
    )
    await settings.invoke(settings.timers.pop())


@pytest.mark.parametrize("status", [404, 503])
async def test_checkpoint_loading_reports_core_errors(
    settings, checkpoint_core, status
):
    checkpoint_core.checkpoint_storage.side_effect = CoreProblem(
        "Core unavailable", status
    )
    await _open_checkpoints(settings, checkpoint_core, None)
    expected = (
        ui_text("system_settings.checkpoint_storage_unsupported")
        if status == 404
        else "Core unavailable"
    )
    assert settings.shows(expected)
    assert not settings.shows(ui_text("system_settings.checking_checkpoints"))


@pytest.mark.parametrize("status", [None, 503])
async def test_checkpoint_loading_tolerates_client_disconnect(
    settings, checkpoint_core, status
):
    async def disconnect():
        settings.client.delete()
        if status is not None:
            raise CoreProblem("Core unavailable", status)
        return _checkpoint_storage()

    checkpoint_core.checkpoint_storage.side_effect = disconnect
    await _open_checkpoints(settings, checkpoint_core, None)
    assert settings.client.is_deleted


@pytest.mark.parametrize("directory", [None, "/checkpoints"])
async def test_checkpoint_inventory_handles_missing_and_empty_storage(
    settings, checkpoint_core, directory
):
    storage = _checkpoint_storage(0, directory=directory)
    await _open_checkpoints(settings, checkpoint_core, storage)
    assert settings.shows(ui_text("system_settings.checkpoint_files_empty")) == (
        directory is not None
    )
    assert not settings.elements(ui.input)


def _checkpoint_action(settings, item):
    label = ui_text("system_settings.checkpoint_delete_label", name=item.name)
    return settings.click_handler(settings.element(ui.button, **{"aria-label": label}))


async def test_checkpoint_loading_and_individual_delete_are_guarded(
    settings, checkpoint_core
):
    storage = _checkpoint_storage(21)
    await _open_checkpoints(settings, checkpoint_core, storage)
    assert not settings.shows(storage.checkpoints[-1].name)
    await settings.invoke(settings.action("system_settings.checkpoint_show_more"))
    assert settings.shows(storage.checkpoints[-1].name)
    choose = _checkpoint_action(settings, storage.checkpoints[0])
    remove = settings.action("system_settings.remove")
    ask_all = settings.action("system_settings.checkpoint_remove_all")
    await settings.invoke(remove)
    checkpoint_core.delete_checkpoint.assert_not_awaited()

    started, release = asyncio.Event(), asyncio.Event()

    async def delete(*_args, **_kwargs):
        started.set()
        await release.wait()
        raise CoreProblem("Checkpoint is in use", 409, code="CONFLICT")

    checkpoint_core.delete_checkpoint.side_effect = delete
    await settings.invoke(choose)
    deletion = asyncio.create_task(settings.invoke(remove))
    await asyncio.wait_for(started.wait(), 2)
    try:
        await settings.invoke(choose)
        await settings.invoke(ask_all)
        await settings.invoke(remove)
    finally:
        release.set()
        await deletion
    checkpoint_core.delete_checkpoint.assert_awaited_once_with(
        storage.checkpoints[0], ignore_missing=True
    )
    assert (
        str(checkpoints_page.notify_error.call_args.args[0]) == "Checkpoint is in use"
    )


@pytest.mark.parametrize("disconnect", ["delete", "reload", "error"])
async def test_checkpoint_individual_delete_tolerates_client_disconnect(
    settings, checkpoint_core, disconnect
):
    storage = _checkpoint_storage()
    await _open_checkpoints(settings, checkpoint_core, storage)
    await settings.invoke(_checkpoint_action(settings, storage.checkpoints[0]))

    async def delete(*_args, **_kwargs):
        if disconnect != "reload":
            settings.client.delete()
        if disconnect == "error":
            raise CoreProblem("Checkpoint is in use", 409, code="CONFLICT")

    async def reload():
        settings.client.delete()
        return storage

    checkpoint_core.delete_checkpoint.side_effect = delete
    checkpoint_core.checkpoint_storage.side_effect = reload
    await settings.invoke(settings.action("system_settings.remove"))
    assert checkpoint_core.checkpoint_storage.await_count == (
        2 if disconnect == "reload" else 1
    )
    checkpoints_page.notify_error.assert_not_called()


@pytest.mark.parametrize(
    "outcome, notices, errors",
    [
        ("all", 1, 0),
        ("partial", 1, 1),
        ("none", 0, 1),
        ("failure", 0, 1),
        ("closed_delete", 0, 0),
        ("closed_reload", 0, 0),
        ("closed_failure", 0, 0),
    ],
)
async def test_remove_all_reports_partial_results_and_respects_disconnect(
    settings, checkpoint_core, outcome, notices, errors
):
    storage = _checkpoint_storage()
    await _open_checkpoints(settings, checkpoint_core, storage)
    actions = [
        settings.click_handler(item)
        for item in settings.elements(ui.button)
        if item.props.get("label") == ui_text("system_settings.checkpoint_remove_all")
    ]
    confirm, ask = actions
    await settings.invoke(ask)
    assert settings.shows(
        ui_text("system_settings.checkpoint_remove_all_confirm", count=2, size="128 B")
    )
    problem = CoreProblem("Checkpoint is active", 409, code="BUSY")

    async def delete(items):
        assert items == storage.checkpoints
        if outcome in {"closed_delete", "closed_failure"}:
            settings.client.delete()
        if outcome in {"failure", "closed_failure"}:
            raise problem
        return {
            "all": (2, None),
            "partial": (1, problem),
            "none": (0, problem),
            "closed_delete": (1, problem),
            "closed_reload": (2, None),
        }[outcome]

    async def reload():
        if outcome == "closed_reload":
            settings.client.delete()
        return _checkpoint_storage(0)

    checkpoint_core.delete_checkpoints.side_effect = delete
    checkpoint_core.checkpoint_storage.side_effect = reload
    await settings.invoke(confirm)
    assert ui.notify.call_count == notices
    assert checkpoints_page.notify_error.call_count == errors
    if outcome in {"all", "partial", "none"}:
        await settings.invoke(ask)
        await settings.invoke(confirm)
        checkpoint_core.delete_checkpoints.assert_awaited_once()


@pytest.mark.parametrize(
    "outcome", ["disabled", "invalid", "error", "closed_success", "closed_error"]
)
async def test_checkpoint_policy_validates_and_handles_disconnected_saves(
    settings, checkpoint_core, outcome
):
    policy = CheckpointPolicy(budget_mib=512, minimum_tokens=128)
    await _open_checkpoints(
        settings, checkpoint_core, _checkpoint_storage(policy=policy)
    )
    apply = settings.element(
        ui.button, label=ui_text("system_settings.save_checkpoint_settings")
    )
    callback = settings.click_handler(apply)
    budget = settings.element(
        ui.input, label=ui_text("system_settings.checkpoint_budget_mib")
    )
    if outcome == "disabled":
        apply.disable()
    elif outcome == "invalid":
        budget.value = "no limit"

    async def save(requested):
        assert requested == policy
        if outcome.startswith("closed"):
            settings.client.delete()
        if outcome.endswith("error"):
            raise CoreProblem("Policy could not be saved", 500, code="SERVER")
        return policy

    checkpoint_core.save_checkpoint_policy.side_effect = save
    await settings.invoke(callback)
    if outcome in {"disabled", "invalid"}:
        checkpoint_core.save_checkpoint_policy.assert_not_awaited()
    else:
        checkpoint_core.save_checkpoint_policy.assert_awaited_once_with(policy)
    assert checkpoints_page.notify_error.call_count == (
        1 if outcome in {"invalid", "error"} else 0
    )
    ui.notify.assert_not_called()


@pytest.fixture
def temporary_service(monkeypatch):
    service = Mock(inventories=AsyncMock(), remove_many=AsyncMock())
    monkeypatch.setattr(temporary_files_page, "TemporaryFiles", lambda _: service)
    monkeypatch.setattr(temporary_files_page, "notify_error", Mock())
    monkeypatch.setattr(
        temporary_files_page, "browser_timezone", AsyncMock(return_value=UTC)
    )
    return service


def _temporary_inventory(count=32, *, busy=False):
    return TemporaryInventory(
        Path("/staging"),
        [
            TemporaryFile(TempFileInfo(f"upload-{i:02}.txt", 64, 0), "unused")
            for i in range(count)
        ],
        busy,
    )


async def _open_temporary_files(settings, service, inventory):
    service.inventories.return_value = {None: inventory}
    await settings.invoke(
        lambda: temporary_files_page.temporary_files_page("/", startup_job=None)
    )


async def test_temporary_files_filters_and_keeps_busy_files_read_only(
    settings, temporary_service
):
    await _open_temporary_files(
        settings, temporary_service, _temporary_inventory(busy=True)
    )
    assert settings.shows(ui_text("system_settings.temporary_files_busy"))
    assert not settings.shows("upload-31.txt")
    await settings.invoke(settings.action("system_settings.temporary_files_show_more"))
    assert settings.shows("upload-31.txt")
    search = settings.element(
        ui.input, label=ui_text("system_settings.temporary_files_search")
    )
    scope = settings.element(
        ui.select, label=ui_text("system_settings.temporary_files_scope")
    )
    scope.value = temporary_files_page.ALL_LOCATIONS
    search.value = "this file does not exist"
    assert settings.shows(ui_text("system_settings.temporary_files_no_match"))
    await settings.invoke(
        settings.action("system_settings.temporary_files_clear_filters")
    )
    assert not search.value
    assert settings.shows("upload-00.txt")
    assert not any(
        item.props.get("aria-label", "").endswith("upload-00.txt")
        for item in settings.elements(ui.button)
    )


@pytest.mark.parametrize("outcome", ["error", "closed_error", "closed_success"])
async def test_temporary_file_remove_reports_errors_only_to_live_view(
    settings, temporary_service, outcome
):
    inventory = _temporary_inventory(1)
    await _open_temporary_files(settings, temporary_service, inventory)
    remove = settings.action("system_settings.temporary_files_delete")
    await settings.invoke(remove)
    temporary_service.remove_many.assert_not_awaited()
    label = f"{ui_text('system_settings.temporary_files_delete')} upload-00.txt"
    choose = settings.click_handler(
        settings.element(ui.button, **{"aria-label": label})
    )
    await settings.invoke(choose)

    async def delete(batches):
        assert batches == [(None, [inventory.files[0].file])]
        if outcome.startswith("closed"):
            settings.client.delete()
        if outcome.endswith("error"):
            raise OSError("File is in use")
        return 1, 64

    temporary_service.remove_many.side_effect = delete
    await settings.invoke(remove)
    assert temporary_files_page.notify_error.call_count == (
        1 if outcome == "error" else 0
    )
    assert temporary_service.inventories.await_count == (2 if outcome == "error" else 1)
    ui.notify.assert_not_called()


@pytest.mark.parametrize("failure", [False, True])
async def test_temporary_files_ignore_stale_refreshes(
    settings, temporary_service, failure
):
    await _open_temporary_files(settings, temporary_service, _temporary_inventory(1))
    refresh = settings.action("system_settings.refresh")
    search = settings.element(
        ui.input, label=ui_text("system_settings.temporary_files_search")
    )
    scope = settings.element(
        ui.select, label=ui_text("system_settings.temporary_files_scope")
    )
    started, release = asyncio.Event(), asyncio.Event()

    async def stale(*_args):
        started.set()
        await release.wait()
        if failure:
            raise OSError("Old refresh failed")
        return {None: _temporary_inventory(1)}

    temporary_service.inventories.side_effect = stale
    pending = asyncio.create_task(settings.invoke(refresh))
    await asyncio.wait_for(started.wait(), 2)
    try:
        await settings.invoke(settings.timers[0])
        scope.value = temporary_files_page.ALL_LOCATIONS
        search.value = "upload"
        temporary_service.inventories.side_effect = None
        temporary_service.inventories.return_value = {None: _temporary_inventory(0)}
        await settings.invoke(refresh)
    finally:
        release.set()
        await pending
    assert settings.shows(ui_text("system_settings.temporary_files_empty"))
    assert not settings.shows("Old refresh failed")


async def test_temporary_files_displays_current_inventory_error(
    settings, temporary_service
):
    await _open_temporary_files(settings, temporary_service, _temporary_inventory(0))
    temporary_service.inventories.side_effect = OSError("Staging directory unavailable")
    await settings.invoke(settings.action("system_settings.refresh"))
    assert settings.shows("Staging directory unavailable")


async def test_temporary_files_show_empty_scope_when_only_other_locations_load(
    settings, temporary_service, monkeypatch
):
    project = SimpleNamespace(id="project", name="Workspace")
    monkeypatch.setattr(
        temporary_files_page.session_manager, "list_projects", lambda: [project]
    )
    await _open_temporary_files(settings, temporary_service, _temporary_inventory(1))
    scope = settings.element(
        ui.select, label=ui_text("system_settings.temporary_files_scope")
    )
    scope.value = project.id
    assert settings.shows(ui_text("system_settings.temporary_files_empty"))
    assert not settings.shows("upload-00.txt")
