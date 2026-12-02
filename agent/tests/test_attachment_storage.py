from __future__ import annotations

import os
from pathlib import Path
from time import time
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from exmekh_agent.exmekh_bridge.history.pasted_input import (
    StagedAttachment,
    create_staged_attachment_from_file,
)
from exmekh_agent.exmekh_bridge.models import ChatMessage, QueuedMessage
from exmekh_agent.state.active_turns import active_turns
from exmekh_agent.state.session_manager import SessionManager, session_manager
from exmekh_agent.state.temp_storage import TempStorage
from exmekh_agent.state.temporary_files import TemporaryFiles
from exmekh_agent.ui.shared.file_upload import upload_router


def test_binary_attachment_retains_bytes_and_extension_across_work_roots(
    tmp_path: Path,
) -> None:
    data = b"\x00\xfforiginal binary contents"
    attachment = create_staged_attachment_from_file(
        "archive.bin", data, tmp_path / "first"
    )
    descriptor = attachment.upload_payload()
    assert "data" not in descriptor and "file_path" not in descriptor
    restored = StagedAttachment.from_upload(descriptor, tmp_path / "first")
    restored.reference(tmp_path / "second")
    assert restored.file_path.read_bytes() == data
    assert restored.file_path.suffix == ".bin"
    assert restored.filename == "archive.bin"

    attachment.file_path.unlink()
    attachment.reference(tmp_path / "second")
    assert attachment.file_path.read_bytes() == data


def test_missing_binary_attachment_does_not_create_an_empty_replacement(
    tmp_path: Path,
) -> None:
    attachment = create_staged_attachment_from_file(
        "archive.zip", b"PK\x00data", tmp_path
    )
    restored = StagedAttachment.from_upload(attachment.upload_payload(), tmp_path)
    attachment.file_path.unlink()
    with pytest.raises(FileNotFoundError, match="no longer available"):
        restored.reference(tmp_path)
    assert not list((tmp_path / "tmp").iterdir())


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"relative_path": "../outside.txt"},
        {"data": 123},
        {"data": "invalid base64!"},
    ],
)
def test_upload_descriptor_rejects_invalid_data_and_paths(
    tmp_path: Path, payload: dict
) -> None:
    with pytest.raises(ValueError):
        StagedAttachment.from_upload(payload, tmp_path)


def test_minimal_upload_descriptor_uses_only_a_path_within_storage(
    tmp_path: Path,
) -> None:
    attachment = StagedAttachment.from_upload(
        {"relative_path": "tmp/test.txt", "file_path": str(tmp_path / "outside.txt")},
        tmp_path,
    )
    assert attachment.file_path == tmp_path / "tmp" / "test.txt"
    assert attachment.id


@pytest.mark.parametrize("folder", [".", "..", "../outside"])
def test_temp_storage_rejects_paths_outside_its_work_root(
    tmp_path: Path, folder: str
) -> None:
    with pytest.raises(ValueError, match="inside the work root"):
        TempStorage(tmp_path, folder)


def test_inaccessible_file_is_ignored_when_scanning_storage(tmp_path: Path) -> None:
    storage = TempStorage(tmp_path)
    storage.write_file("locked.txt", b"locked")
    with patch.object(Path, "is_file", side_effect=PermissionError("unreadable")):
        assert storage.stats().total_files == 0
        assert storage.clean() == (0, 0)


def test_upload_is_bound_to_its_original_conversation(tmp_path: Path) -> None:
    original_root = tmp_path / "original"
    original_root.mkdir()
    current_root = tmp_path / "current"
    current_root.mkdir()
    original_project = session_manager.create_project(original_root)
    current_project = session_manager.create_project(current_root)
    original = session_manager.create_session("Upload original", original_project.id)
    session_manager.create_session("Upload current", current_project.id)
    app = FastAPI()
    app.include_router(upload_router)
    with TestClient(app) as client:
        response = client.post(
            "/_exmekh/upload",
            data={"session_id": original.id},
            files={"files": ("source.py", b"print(42)")},
        )
        assert response.status_code == 200
        descriptor = response.json()[0]
        assert (
            tmp_path / "original" / descriptor["relative_path"]
        ).read_bytes() == b"print(42)"
        assert not (current_root / "tmp").exists()
        assert (
            client.post("/_exmekh/upload", data={"session_id": "deleted"}).status_code
            == 404
        )
        assert (
            client.post(
                "/_exmekh/upload",
                data={"session_id": original.id, "files": "not a file"},
            ).json()
            == []
        )
        assert (
            client.post("/_exmekh/upload", data={"session_id": original.id}).json()
            == []
        )


def test_upload_without_a_filename_receives_a_safe_default(tmp_path: Path) -> None:
    session = session_manager.create_session("Nameless upload")
    session.settings.work_root = str(tmp_path)
    app = FastAPI()
    app.include_router(upload_router)
    body = (
        f'--upload\r\nContent-Disposition: form-data; name="session_id"\r\n\r\n{session.id}\r\n'
        '--upload\r\nContent-Disposition: form-data; name="file"; filename=""\r\n'
        "Content-Type: application/octet-stream\r\n\r\ncontents\r\n--upload--\r\n"
    )
    with TestClient(app) as client:
        response = client.post(
            "/_exmekh/upload",
            content=body,
            headers={"Content-Type": "multipart/form-data; boundary=upload"},
        )
    assert response.status_code == 200
    assert response.json()[0]["filename"] == "uploaded_file"


async def test_temporary_cleanup_rechecks_open_drafts_and_changed_files(tmp_path):
    sessions = SessionManager(tmp_path / "records" / "chats")
    project = sessions.create_project(tmp_path)
    session = sessions.create_session(project_id=project.id)
    storage = sessions.temp_storage(session)
    attachment = create_staged_attachment_from_file(
        "draft.txt", b"pending", storage=storage
    )
    changed, _ = storage.write_file("changed.txt", b"original")
    past = time() - 7200
    for file in (attachment.file_path, changed):
        os.utime(file, (past, past))

    service = TemporaryFiles(sessions)
    original = await service.inventory(project.id)
    candidates = [item.file for item in original.files if item.use == "unused"]
    assert len(candidates) == 2

    release = sessions.track_draft_attachments(lambda: {session.id: [attachment]})
    try:
        protected = await service.inventory(project.id)
        assert any(item.use == "draft" for item in protected.files)
        changed.write_bytes(b"replacement")
        assert await service.remove(project.id, candidates) == (0, 0)
        assert changed.read_bytes() == b"replacement"
        assert attachment.file_path.exists()
    finally:
        release()

    assert await service.remove(project.id, candidates) == (1, 7)
    assert not attachment.file_path.exists()


async def test_cleanup_can_free_space_without_removing_unsaved_response_attachments(
    tmp_path,
):
    sessions = SessionManager(tmp_path / "records" / "chats")
    project = sessions.create_project(tmp_path)
    session = sessions.create_session(project_id=project.id)
    storage = sessions.temp_storage(session)
    retained, retained_path = storage.write_file("guidance.txt", b"Keep")
    unused, _ = storage.write_file("unused.txt", b"Discard")
    past = time() - 7200
    for file in (retained, unused):
        os.utime(file, (past, past))
    active_turns.retain_response(
        session.id,
        ChatMessage(
            role="assistant",
            content="Answer",
            steering_messages=[
                QueuedMessage(text="Guidance", attachment_paths=[retained_path])
            ],
        ),
    )
    service = TemporaryFiles(sessions)
    inventory = await service.inventory(project.id)
    assert await service.remove(project.id, inventory.removable_files) == (1, 7)
    assert retained.exists()
    assert not unused.exists()


async def test_temporary_files_inventories_and_remove_many(tmp_path):
    sessions = SessionManager(tmp_path / "chats")
    first_root = tmp_path / "alpha"
    second_root = tmp_path / "beta"
    first_root.mkdir()
    second_root.mkdir()
    alpha = sessions.create_project(first_root)
    beta = sessions.create_project(second_root)
    alpha_chat = sessions.create_session(project_id=alpha.id)
    beta_chat = sessions.create_session(project_id=beta.id)
    alpha_file, _ = sessions.temp_storage(alpha_chat).write_file("a.txt", b"1234")
    beta_file, _ = sessions.temp_storage(beta_chat).write_file("b.txt", b"123456")
    past = time() - 7200
    os.utime(alpha_file, (past, past))
    os.utime(beta_file, (past, past))

    service = TemporaryFiles(sessions)
    inventories = await service.inventories([alpha.id, beta.id])
    assert inventories[alpha.id].total_bytes == 4
    assert inventories[alpha.id].unused_bytes == 4
    assert inventories[beta.id].unused_bytes == 6
    assert len(inventories[alpha.id].removable_files) == 1

    count, size = await service.remove_many(
        [
            (alpha.id, inventories[alpha.id].removable_files),
            (beta.id, inventories[beta.id].removable_files),
        ]
    )
    assert (count, size) == (2, 10)
    assert not alpha_file.exists() and not beta_file.exists()
