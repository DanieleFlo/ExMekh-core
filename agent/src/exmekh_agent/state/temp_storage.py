from __future__ import annotations

import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from stat import S_ISREG

from exmekh_agent.config import config
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.config.storage import (
    DEFAULTS as STORAGE_DEFAULTS,
)
from exmekh_agent.config.storage import (
    TEMP_STORAGE_ALERT_THRESHOLD_BYTES as TEMP_STORAGE_ALERT_THRESHOLD_BYTES,
)
from exmekh_agent.utils.filenames import (
    clean_attachment_filename as clean_attachment_filename,
)
from exmekh_agent.utils.filenames import (
    sanitize_attachment_filename as sanitize_attachment_filename,
)


@dataclass(frozen=True)
class TempFileInfo:
    name: str
    size: int
    modified: float

    @property
    def is_staged_attachment(self) -> bool:
        identifier_length = STORAGE_DEFAULTS["file_id_length"]
        return bool(
            re.fullmatch(
                rf".+_\d{{8}}_\d{{6}}_[0-9a-f]{{{identifier_length}}}(?:\.[^.]+)?",
                self.name,
            )
        )


@dataclass(frozen=True)
class TempStorageStats:
    folder_path: Path
    total_files: int
    total_size: int
    files: list[TempFileInfo]

    @property
    def is_over_limit(self) -> bool:
        return self.total_size >= TEMP_STORAGE_ALERT_THRESHOLD_BYTES


class TempStorage:
    """Own the naming, writing, inspection, and cleanup of staged files."""

    def __init__(
        self,
        work_root: Path | str | None = None,
        temp_dirname: str = STORAGE_DEFAULTS["temp_directory"],
    ) -> None:
        self._root = Path(work_root or config.work_root).resolve()
        self._configured_directory = self._root / temp_dirname
        self._directory = self._configured_directory.resolve()
        if self._directory == self._root or not self._directory.is_relative_to(
            self._root
        ):
            raise ValueError(
                app_text(
                    "errors_state.temp_storage.temporary_storage_must_be_a_folder_inside_the_work_root"
                )
            )

    def contains(self, file_path: Path) -> bool:
        return file_path.resolve().is_relative_to(self._directory)

    @property
    def work_root(self) -> Path:
        return self._root

    def resolve_attachment(
        self, relative_path: str, *, allow_legacy: bool = False
    ) -> Path:
        """Resolve an attachment only within this storage folder."""
        path = (self._root / relative_path).resolve()
        legacy_file = (
            allow_legacy
            and path.parent == self._root / STORAGE_DEFAULTS["temp_directory"]
        )
        if not self.contains(path) and not legacy_file:
            raise ValueError(
                app_text(
                    "errors_state.temp_storage.attachment_path_is_outside_the_staging_folder"
                )
            )
        return path

    def write_file(self, filename: str, data: bytes) -> tuple[Path, str]:
        self._directory.mkdir(parents=True, exist_ok=True)
        stem, suffix = sanitize_attachment_filename(filename)
        timestamp = datetime.now().strftime(STORAGE_DEFAULTS["timestamp_format"])
        tail = f"_{timestamp}_{uuid.uuid4().hex[: STORAGE_DEFAULTS['file_id_length']]}{suffix}"
        # The filesystem limits the full component, including the generated suffix.
        budget = 255 - len(tail.encode("utf-8"))
        stem = stem.encode("utf-8")[:budget].decode("utf-8", errors="ignore")
        file_path = self._directory / f"{stem}{tail}"
        file_path.write_bytes(data)
        return file_path, file_path.relative_to(self._root).as_posix()

    def _entries(self) -> list[Path]:
        try:
            return sorted(self._directory.iterdir(), key=lambda path: path.name.lower())
        except OSError:
            return []

    def stats(self) -> TempStorageStats:
        files: list[TempFileInfo] = []
        for entry in self._entries():
            try:
                if not entry.is_symlink() and entry.is_file():
                    stat = entry.stat()
                    files.append(TempFileInfo(entry.name, stat.st_size, stat.st_mtime))
            except OSError:
                continue
        return TempStorageStats(
            folder_path=self._directory,
            total_files=len(files),
            total_size=sum(file.size for file in files),
            files=files,
        )

    def relative_name(self, file: TempFileInfo) -> str:
        return (self._directory / file.name).relative_to(self._root).as_posix()

    @property
    def can_discard(self) -> bool:
        return self._configured_directory.resolve() == self._configured_directory

    def discard(self, files: Iterable[TempFileInfo]) -> tuple[int, int]:
        """Remove only listed staged files whose metadata still matches the inventory."""
        count = size = 0
        if not self.can_discard:
            return count, size
        for file in files:
            if Path(file.name).name != file.name or not file.is_staged_attachment:
                continue
            path = self._directory / file.name
            try:
                current = path.stat(follow_symlinks=False)
                if not S_ISREG(current.st_mode) or (
                    current.st_size,
                    current.st_mtime,
                ) != (file.size, file.modified):
                    continue
                path.unlink()
                count += 1
                size += file.size
            except OSError:
                continue
        return count, size

    def clean(self) -> tuple[int, int]:
        """Remove files only, returning their count and freed bytes."""
        deleted_count = 0
        freed_bytes = 0
        for entry in self._entries():
            try:
                if entry.is_file():
                    size = entry.stat().st_size
                    entry.unlink()
                    deleted_count += 1
                    freed_bytes += size
            except OSError:
                continue
        return deleted_count, freed_bytes
