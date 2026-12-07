"""Persistence and migration queries for saved chat sessions."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from exmekh_agent.exmekh_bridge.models import ChatSession
from exmekh_agent.state.json_store import JsonRecordStore


class ChatStore(JsonRecordStore[ChatSession]):
    def __init__(self, directory: Path) -> None:
        super().__init__(directory, ChatSession)

    def retained_output_ids(self) -> Iterator[str]:
        for session in self.iter_records():
            yield from session.retained_output_ids()
