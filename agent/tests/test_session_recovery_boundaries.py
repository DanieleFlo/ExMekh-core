import asyncio
from unittest.mock import Mock

import pytest

from exmekh_agent.exmekh_bridge.agents.collector import TurnStreamCollector
from exmekh_agent.exmekh_bridge.agents.sub_agents import SubAgentEvent
from exmekh_agent.exmekh_bridge.history.compaction import ModelContextCheckpoint
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    ChatSession,
    ProjectSettings,
    QueuedMessage,
    SubAgentConversation,
)
from exmekh_agent.exmekh_bridge.models.sessions import SteeredTurnCheckpoint
from exmekh_agent.state.active_turns import ActiveTurnRegistry, active_turns
from exmekh_agent.state.json_store import JsonRecordStore
from exmekh_agent.state.session_manager import SessionManager
from exmekh_agent.state.temp_storage import TempFileInfo, TempStorage
from exmekh_agent.state.temporary_files import TemporaryFiles, TemporaryInventory


@pytest.fixture
def sessions(tmp_path):
    return SessionManager(tmp_path / "chats")


def _reply(guidance, **kwargs):
    return ChatMessage(role="assistant", steering_messages=[guidance], **kwargs)


def test_pending_and_checkpointed_input_stays_findable_until_saved(
    sessions, monkeypatch
):
    session = sessions.get_current_session()
    user = ChatMessage(role="user", content="Look up a fact")
    assert sessions.add_message(session, user)
    guidance = QueuedMessage(text="Use the reference")
    reply = _reply(guidance, content="Partial findings", is_streaming=True)
    checkpoint = SteeredTurnCheckpoint(
        user_message_id=user.id, revision=2, response=reply
    )

    with monkeypatch.context() as patch:
        patch.setattr(sessions, "save_session", lambda _: False)
        assert not sessions.save_steered_turn_checkpoint(session, checkpoint)
        assert session.steered_turn_checkpoint is None
        assert not sessions.save_turn_response(session, reply)
    assert sessions.find_user_message(session, guidance.id).content == guidance.text
    assert sessions.find_user_message(session, "unrelated") is None
    snapshot = sessions.snapshot_current_session()
    assert snapshot.message_history()[-1] == reply
    assert snapshot.message_history()[-1] is not reply

    active_turns.discard_pending_response(session.id)
    assert sessions.save_steered_turn_checkpoint(session, checkpoint)
    assert sessions.find_user_message(session, guidance.id).content == guidance.text
    assert sessions.find_user_message(session, "unrelated") is None
    with monkeypatch.context() as patch:
        patch.setattr(sessions, "save_session", lambda _: False)
        assert sessions.retry_turn_response(session) is False
        assert session.steered_turn_checkpoint == checkpoint
    assert sessions.retry_turn_response(session)
    assert session.message_history()[-1].error == "interrupted"


def test_callbacks_cannot_mutate_reloaded_chat(sessions):
    session = sessions.get_current_session()
    user = ChatMessage(role="user", content="Look up a fact")
    assert sessions.add_message(session, user)
    guidance = QueuedMessage(text="Use the reference")
    reply = _reply(guidance)
    checkpoint = SteeredTurnCheckpoint(
        user_message_id=user.id, revision=2, response=reply
    )
    event = SubAgentEvent(
        action="started", id="worker", path="worker", persistent_history=False
    )
    sessions.load_all()

    assert not sessions.save_turn_response(session, reply)
    assert active_turns.pending_response(session.id) is None
    assert sessions.save_steered_turn_checkpoint(session, checkpoint)
    assert sessions.get_session(session.id).steered_turn_checkpoint is None
    assert sessions.reorder_queued_message(session, "from", "to", "before") is None
    assert not sessions.record_sub_agent_event(session, event)
    assert sessions.interrupt_sub_agents(session) is None


def test_queue_reorder_rejects_reserved_and_missing_messages(sessions):
    session = sessions.get_current_session()
    first, second = [ChatMessage(role="user", content=text) for text in ("one", "two")]
    assert sessions.enqueue_message(session, first)
    assert sessions.enqueue_message(session, second)
    guidance = QueuedMessage.from_user_message(first)
    assert (
        sessions.reorder_queued_message(session, "missing", second.id, "after") is None
    )
    active_turns.retain_response(session.id, _reply(guidance))
    assert (
        sessions.reorder_queued_message(session, first.id, second.id, "after") is None
    )
    assert (
        sessions.reorder_queued_message(session, second.id, first.id, "after") is None
    )
    assert [item.id for item in sessions.queue(session)] == [second.id]


def test_reload_keeps_recovered_sub_agent_visible_when_write_fails(
    sessions, monkeypatch, caplog
):
    session = sessions.get_current_session()
    assert sessions.record_sub_agent_event(
        session,
        SubAgentEvent(
            action="started",
            id="worker",
            path="worker",
            persistent_history=False,
        ),
    )
    save = Mock(side_effect=OSError("Read-only chat store"))
    monkeypatch.setattr(sessions._session_store, "save", save)
    sessions.load_all()
    child = sessions.get_session(session.id).find_sub_agent_conversation("worker")
    assert child.status == "error"
    assert not child.latest_message().is_streaming
    save.assert_called_once()
    assert "Read-only chat store" in caplog.text


def test_project_settings_save_detects_replaced_record(sessions, tmp_path, monkeypatch):
    project = sessions.create_project(tmp_path)
    save_existing = sessions._project_store.save_existing

    def save_and_reload(*args):
        written = save_existing(*args)
        sessions.load_all()
        return written

    monkeypatch.setattr(sessions._project_store, "save_existing", save_and_reload)
    settings = ProjectSettings()
    assert not sessions.save_project_settings(project.id, settings)
    assert sessions.get_project(project.id) is not project
    assert sessions.get_project(project.id).settings == settings
    with pytest.raises(ValueError):
        sessions.temporary_storage("deleted-project")


async def test_abandoned_project_write_reports_its_failure(caplog):
    result = asyncio.get_running_loop().create_future()
    result.set_exception(OSError("Project file is read-only"))
    SessionManager._report_project_save_failure(result)
    assert "Project file is read-only" in caplog.text


async def test_active_turn_with_no_guidance_needs_no_steering_checkpoint():
    registry = ActiveTurnRegistry()
    task = asyncio.create_task(asyncio.Event().wait())
    registry.start(
        "chat", task, TurnStreamCollector(), started_at=2, user_message_id="user"
    )
    try:
        assert registry.steered_checkpoint("chat") is None
    finally:
        await registry.stop_and_wait("chat")


def test_json_record_export_cannot_follow_a_symlink(tmp_path):
    store = JsonRecordStore(tmp_path / "records", ChatSession)
    target = tmp_path / "outside.json"
    target.write_text("private")
    (store.directory / "record.json").symlink_to(target)
    with pytest.raises(FileNotFoundError, match="record.json"):
        store.read_saved("record")
    assert target.read_text() == "private"


def test_staged_file_discard_rejects_replaced_missing_and_invalid_entries(tmp_path):
    storage = TempStorage(tmp_path, "staging")
    native = storage.stats().folder_path
    original, _ = storage.write_file("note.txt", b"old content")
    missing, _ = storage.write_file("missing.txt", b"unused")
    forged, _ = storage.write_file("link.txt", b"modified")
    inventory = {file.name: file for file in storage.stats().files}
    original.write_bytes(b"new content longer than before")
    missing.unlink()
    forged.unlink()
    forged.symlink_to(original)
    requests = [
        *inventory.values(),
        TempFileInfo("../other.txt", 1, 0),
        TempFileInfo("readme.txt", 1, 0),
    ]
    assert storage.discard(requests) == (0, 0)
    assert original.read_bytes() == b"new content longer than before"
    assert forged.is_symlink()

    native.rename(tmp_path / "elsewhere")
    native.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    assert storage.discard(inventory.values()) == (0, 0)
    assert (tmp_path / "elsewhere" / original.name).is_file()


async def test_inventory_does_not_remove_files_while_turn_is_busy(
    sessions, monkeypatch, tmp_path
):
    service = TemporaryFiles(sessions)
    storage = Mock(spec=TempStorage)
    monkeypatch.setattr(sessions, "temporary_storage", lambda _project: storage)

    async def busy_inventory(*_args):
        return TemporaryInventory(tmp_path, [], busy=True)

    monkeypatch.setattr(service, "_inventory", busy_inventory)
    assert await service.remove(None, [TempFileInfo("candidate", 5, 0)]) == (0, 0)
    storage.discard.assert_not_called()


def _recorded_tool(output_id):
    return {"role": "tool", "content": f"<header><id>{output_id}</id></header>result"}


def test_chat_keeps_archive_ids_from_child_history_and_pending_checkpoint():
    child = SubAgentConversation(
        path="worker",
        raw_history=[_recorded_tool("child-current")],
        messages=[
            ChatMessage(
                role="assistant", raw_history=[_recorded_tool("child-earlier")]
            ),
        ],
    )
    guidance = QueuedMessage(text="Use the reference")
    pending = _reply(guidance, raw_history=[_recorded_tool("checkpoint")])
    session = ChatSession(
        sub_agent_conversations=[child],
        steered_turn_checkpoint=SteeredTurnCheckpoint(
            user_message_id="user",
            revision=2,
            response=pending,
        ),
    )
    assert list(session.retained_output_ids()) == [
        "child-current",
        "child-earlier",
        "checkpoint",
    ]
    assert list(SubAgentConversation(path="new-worker").retained_output_ids()) == []


def test_rewound_chat_only_checkpoints_an_assistant_response_with_steering():
    user = ChatMessage(role="user", content="Original request")
    plain = ChatMessage(role="assistant", content="A partial answer")
    session = ChatSession(messages=[user, plain])
    assert session.interrupted_steered_response() is None
    assert (
        session.with_rewound_turn(
            turn_index=0, preserved_response=plain, cutoff_timestamp=4
        )
        is None
    )
    revised = session.with_rewound_turn(
        turn_index=1, preserved_response=plain, cutoff_timestamp=4
    )
    assert revised is not None
    assert revised.steered_turn_checkpoint is None
    assert revised.message_history() == [user]


def test_checkpoint_cannot_attach_to_a_non_user_or_different_last_message():
    guidance = QueuedMessage(text="Next step")
    checkpoint = SteeredTurnCheckpoint(
        user_message_id="user", revision=2, response=_reply(guidance)
    )
    session = ChatSession(messages=[ChatMessage(role="assistant", id="user")])
    assert session.with_steered_turn_checkpoint(checkpoint) is None
    session = ChatSession(messages=[ChatMessage(role="user", id="new-user")])
    assert session.with_steered_turn_checkpoint(checkpoint) is None


def test_child_token_in_skill_does_not_join_root_answer_or_erase_existing_tree():
    child = SubAgentConversation(path="worker", skill_history_tree=[{"name": "first"}])
    child.start_call("Task")
    child.append_token("Inner observation", "/skill", 1)
    assert child.latest_message().content == ""
    assert child.latest_message().content_blocks[-1].content == "Inner observation"
    child.set_raw_history([{"role": "assistant", "content": "Answer"}])
    child.set_model_context(
        ModelContextCheckpoint(turn_start=1, history=[]), child.raw_history
    )
    child.complete_call("Answer", child.raw_history)
    assert child.skill_history_tree == [{"name": "first"}]
