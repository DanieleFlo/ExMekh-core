"""Manage live composer drafts and persist unsent text separately from chat history."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from pydantic import BaseModel

from exmekh_agent.state.json_store import JsonRecordStore

if TYPE_CHECKING:
    from exmekh_agent.exmekh_bridge.history.pasted_input import StagedAttachment


AttachmentSource = Callable[[], dict[str, list["StagedAttachment"]]]


@dataclass
class ComposerDraft:
    """Unsent input for a single conversation on one page."""

    text: str = ""
    attachments: list[StagedAttachment] = field(default_factory=list)

    def restore_attachments(self, incoming: Iterable[StagedAttachment]) -> None:
        """A reconnect may return files already visible in this window."""
        by_id = {item.id: item for item in self.attachments}
        for item in incoming:
            by_id.setdefault(item.id, item)
        self.attachments = list(by_id.values())

    def excluding(
        self, submitted: Iterable[StagedAttachment]
    ) -> list[StagedAttachment]:
        submitted_ids = {item.id for item in submitted}
        return [item for item in self.attachments if item.id not in submitted_ids]

    def finish_send(
        self, original: str, submitted: list[StagedAttachment], *, saved: bool
    ) -> None:
        """Reconcile a send without discarding changes made while it was pending."""
        if saved:
            self.attachments = self.excluding(submitted)
            if self.text == original:
                self.text = ""
        elif original and not self.text.startswith(original):
            self.text = "\n\n".join(filter(None, (original, self.text)))


class InputDraft(BaseModel):
    session_id: str
    text: str


class InputDraftStore:
    def __init__(self, directory: Path) -> None:
        self._store = JsonRecordStore(directory, InputDraft)
        self._drafts = {draft.session_id: draft for draft in self._store.load_all()}
        self._saved = dict(self._drafts)
        self._write_lock = Lock()
        self._deleted: set[str] = set()
        self._attachments: dict[str, list[StagedAttachment]] = {}
        self._attachment_sources: dict[object, AttachmentSource] = {}

    def track_attachments(self, source: AttachmentSource) -> Callable[[], None]:
        """Include staged files still held by a browser page."""
        key = object()
        self._attachment_sources[key] = source

        def release() -> None:
            self._attachment_sources.pop(key, None)

        return release

    def attachment_paths(self, sessions: set[str]) -> set[str]:
        sources = [
            self._attachments,
            *(source() for source in self._attachment_sources.values()),
        ]
        return {
            attachment.relative_path
            for source in sources
            for session_id in sessions & source.keys()
            for attachment in source[session_id]
            if attachment.relative_path
        }

    def stash_attachments(
        self, session_id: str, attachments: list[StagedAttachment]
    ) -> None:
        if session_id not in self._deleted and attachments:
            staged = {item.id: item for item in self._attachments.get(session_id, ())}
            staged.update((item.id, item) for item in attachments)
            self._attachments[session_id] = list(staged.values())

    def take_attachments(self, session_id: str) -> list[StagedAttachment]:
        return self._attachments.pop(session_id, [])

    def text(self, session_id: str) -> str:
        draft = self._drafts.get(session_id)
        return draft.text if draft else ""

    async def save_text(self, session_id: str, text: str) -> None:
        """Retain the latest edit and persist it, including retries after failure."""
        if session_id in self._deleted:
            return
        if text:
            self._drafts[session_id] = InputDraft(session_id=session_id, text=text)
        else:
            self._drafts.pop(session_id, None)
        await asyncio.to_thread(self._save_latest, session_id)

    def delete(self, session_id: str) -> None:
        self._deleted.add(session_id)
        self._attachments.pop(session_id, None)
        self._drafts.pop(session_id, None)
        self._save_latest(session_id)

    def _save_latest(self, session_id: str) -> None:
        # Queued writes read the latest text while serialized, so older work
        # cannot overwrite a newer edit or recreate a sent/deleted draft.
        with self._write_lock:
            draft = self._drafts.get(session_id)
            if draft == self._saved.get(session_id):
                return
            if draft is None:
                self._store.delete(session_id)
                self._saved.pop(session_id, None)
            else:
                self._store.save(session_id, draft)
                self._saved[session_id] = draft
