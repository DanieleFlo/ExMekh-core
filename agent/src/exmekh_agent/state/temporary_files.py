"""Classify staged attachments before allowing selective cleanup."""

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import Literal

from exmekh_agent.config.storage import DEFAULTS as STORAGE_DEFAULTS
from exmekh_agent.exmekh_bridge.history.message_attachments import (
    referenced_attachment_paths,
)
from exmekh_agent.exmekh_bridge.models import ChatMessage
from exmekh_agent.state.active_turns import active_turns
from exmekh_agent.state.session_manager import SessionManager
from exmekh_agent.state.temp_storage import TempFileInfo, TempStorage

FileUse = Literal["saved", "queued", "draft", "recent", "unrecognized", "unused"]


@dataclass(frozen=True)
class TemporaryFile:
    file: TempFileInfo
    use: FileUse


@dataclass(frozen=True)
class TemporaryInventory:
    directory: Path
    files: list[TemporaryFile]
    busy: bool

    @property
    def unused_files(self) -> list[TempFileInfo]:
        return [item.file for item in self.files if item.use == "unused"]

    @property
    def removable_files(self) -> list[TempFileInfo]:
        return [] if self.busy else self.unused_files

    @property
    def total_bytes(self) -> int:
        return sum(item.file.size for item in self.files)

    @property
    def unused_bytes(self) -> int:
        return sum(file.size for file in self.unused_files)

    def can_remove(self, item: TemporaryFile) -> bool:
        return not self.busy and item.use == "unused"


class TemporaryFiles:
    def __init__(self, sessions: SessionManager) -> None:
        self._sessions = sessions

    async def inventory(self, project_id: str | None) -> TemporaryInventory:
        storage = self._sessions.temporary_storage(project_id)
        return await self._inventory(storage, project_id)

    async def inventories(
        self, project_ids: Iterable[str | None]
    ) -> dict[str | None, TemporaryInventory]:
        ids = list(project_ids)
        results = await asyncio.gather(*(self.inventory(pid) for pid in ids))
        return dict(zip(ids, results, strict=True))

    async def remove(
        self, project_id: str | None, requested: Iterable[TempFileInfo]
    ) -> tuple[int, int]:
        storage = self._sessions.temporary_storage(project_id)
        inventory = await self._inventory(storage, project_id)
        if inventory.busy:
            return 0, 0
        allowed = set(inventory.unused_files)
        return await asyncio.to_thread(storage.discard, allowed.intersection(requested))

    async def remove_many(
        self, batches: Iterable[tuple[str | None, Iterable[TempFileInfo]]]
    ) -> tuple[int, int]:
        total_count = 0
        total_size = 0
        for project_id, files in batches:
            count, size = await self.remove(project_id, files)
            total_count += count
            total_size += size
        return total_count, total_size

    async def _inventory(
        self, storage: TempStorage, project_id: str | None
    ) -> TemporaryInventory:
        stats = await asyncio.to_thread(storage.stats)
        sessions = self._sessions.list_sessions(project_id)
        drafts = self._sessions.draft_attachment_paths(
            {session.id for session in sessions}
        )
        saved = _file_paths(
            message for session in sessions for message in session.retained_inputs()
        )
        queued = _file_paths(
            message for session in sessions for message in session.pending_inputs()
        )
        for session in sessions:
            pending = active_turns.pending_response(session.id)
            if pending is not None:
                drafts.update(
                    _file_paths(
                        [
                            pending,
                            *(
                                message.to_chat_message()
                                for message in pending.steering_messages
                            ),
                        ]
                    )
                )
        cutoff = time() - STORAGE_DEFAULTS["attachment_cleanup_grace_seconds"]
        safe_directory = storage.can_discard

        def use(file: TempFileInfo) -> FileUse:
            path = storage.relative_name(file)
            if path in saved:
                return "saved"
            if path in queued:
                return "queued"
            if path in drafts:
                return "draft"
            if not safe_directory or not file.is_staged_attachment:
                return "unrecognized"
            return "recent" if file.modified > cutoff else "unused"

        return TemporaryInventory(
            stats.folder_path,
            [
                TemporaryFile(file, use(file))
                for file in sorted(stats.files, key=lambda file: -file.modified)
            ],
            any(active_turns.is_running(session.id) for session in sessions),
        )


def _file_paths(messages: Iterable[ChatMessage]) -> set[str]:
    return {
        Path(path).as_posix()
        for message in messages
        for path in referenced_attachment_paths(message)
    }
