"""Keep tokenizer output IDs unique when a saved execution outlives the process."""

from __future__ import annotations

import sqlite3
from bisect import bisect_left
from collections.abc import Callable, Iterable
from contextlib import closing
from pathlib import Path

from exmekh_agent.config.catalogs import message as app_text


class OutputIdSequence:
    def __init__(
        self,
        database: Path,
        vocabulary: tuple[str, ...],
        retained_ids: Iterable[str],
        saved_ids: Callable[[], Iterable[str]] | None = None,
    ) -> None:
        self._database = database
        self._vocabulary = vocabulary
        self._saved_ids = saved_ids
        self._minimum = self._next_index_after(retained_ids)

    def _next_index_after(self, retained_ids: Iterable[str]) -> int:
        vocabulary = self._vocabulary
        size = len(vocabulary)
        minimum = 0
        for output_id in retained_ids:
            parts = output_id.split("_")
            if len(parts) != 3:
                continue
            indices = [bisect_left(vocabulary, part) for part in parts]
            if all(
                index < size and vocabulary[index] == part
                for part, index in zip(parts, indices, strict=True)
            ):
                first, second, third = indices
                minimum = max(minimum, (first * size + second) * size + third + 1)
        return minimum

    def next_id(self) -> str:
        self._database.parent.mkdir(parents=True, exist_ok=True)
        size = len(self._vocabulary)
        with (
            closing(sqlite3.connect(self._database, timeout=30)) as connection,
            connection,
        ):
            connection.execute(
                "CREATE TABLE IF NOT EXISTS output_ids "
                "(sequence INTEGER PRIMARY KEY, next_index INTEGER NOT NULL)"
            )
            minimum = self._minimum
            if (
                self._saved_ids is not None
                and connection.execute(
                    "SELECT 1 FROM output_ids WHERE sequence = 1"
                ).fetchone()
                is None
            ):
                # Read saved chats before starting the write transaction.
                minimum = max(minimum, self._next_index_after(self._saved_ids()))
            (index,) = connection.execute(
                """
                INSERT INTO output_ids (sequence, next_index) VALUES (1, ?)
                ON CONFLICT(sequence) DO UPDATE
                SET next_index = max(output_ids.next_index + 1, excluded.next_index)
                RETURNING next_index - 1
                """,
                (minimum + 1,),
            ).fetchone()
            if index >= size**3:
                raise RuntimeError(app_text("errors_providers.output_ids.exhausted"))
        prefix, third = divmod(index, size)
        first, second = divmod(prefix, size)
        return "_".join(
            self._vocabulary[position] for position in (first, second, third)
        )
