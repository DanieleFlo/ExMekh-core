from __future__ import annotations

import base64
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from exmekh_agent.config.attachments import (
    PASTE_TOKEN_THRESHOLD as PASTE_TOKEN_THRESHOLD,
)
from exmekh_agent.config.attachments import XML_TAG_NAME as XML_TAG_NAME
from exmekh_agent.config.catalogs import message as app_text
from exmekh_agent.exmekh_bridge.history.image_input import attachment_images
from exmekh_agent.exmekh_bridge.models import ChatMessage
from exmekh_agent.exmekh_bridge.models.messages import (
    ImageAttachment,
    ImageDestination,
    ImageReference,
)
from exmekh_agent.exmekh_bridge.providers.context_usage import count_text_tokens
from exmekh_agent.state.temp_storage import TempStorage
from exmekh_agent.utils.filenames import clean_attachment_filename


@dataclass
class StagedAttachment:
    """An input file staged from user paste or large input to be sent as a referenced file."""

    id: str
    content: str
    preview: str
    token_count: int
    file_path: Path | None = None
    relative_path: str | None = None
    filename: str = ""
    is_binary: bool = False
    file_size: int = 0
    data: bytes | None = field(default=None, repr=False)
    image_urls: list[str] = field(default_factory=list)
    pdf_pages: int = 0
    image_destination: ImageDestination = "llm"

    @property
    def is_raster_image(self) -> bool:
        return bool(self.image_urls) and not self.pdf_pages

    def select_image_destination(self, destination: ImageDestination) -> None:
        if self.is_raster_image:
            self.image_destination = destination

    @property
    def vision_urls(self) -> list[str]:
        return (
            []
            if self.is_raster_image and self.image_destination == "image"
            else self.image_urls
        )

    def image_metadata(self, vision_index: int) -> ImageAttachment | None:
        if not self.is_raster_image or self.relative_path is None:
            return None
        return ImageAttachment(
            path=self.relative_path,
            filename=self.filename,
            file_size=self.file_size,
            vision_index=vision_index if self.vision_urls else None,
        )

    @property
    def uses_image_tool(self) -> bool:
        return self.is_raster_image and self.image_destination != "llm"

    def image_edit_reference(self) -> ImageReference | None:
        if not self.uses_image_tool or self.relative_path is None:
            return None
        return ImageReference(
            path=self.relative_path,
            image_only_preview=self.image_urls[0]
            if self.image_destination == "image"
            else None,
        )

    def prompt_part(self, storage: TempStorage, *, use_file_references: bool) -> str:
        if use_file_references or self.image_urls:
            reference = self.reference(storage=storage)
            return "" if self.image_urls and not self.vision_urls else reference
        if self.is_binary:
            raise ValueError(
                app_text(
                    "errors_history.pasted_input.quick_chat_supports_text_attachments_use_a_project_for_other_fil"
                )
            )
        return app_text(
            "execution.pasted_input.inline_attachment",
            filename=self.filename,
            content=self.content,
        )

    def pdf_notice(self) -> str:
        if not self.pdf_pages:
            return ""
        notice = app_text(
            "execution.pasted_input.pdf_page_notice",
            prefix=app_text("execution.pasted_input.pdf_notice_prefix"),
            marker=app_text("execution.pasted_input.pdf_notice_marker"),
            filename=self.filename,
            sent_pages=len(self.image_urls),
            total_pages=self.pdf_pages,
        )
        if self.pdf_pages > len(self.image_urls):
            notice += app_text("execution.pasted_input.pdf_remaining_pages")
        return notice

    def reference(
        self,
        work_root: Path | str | None = None,
        temp_dirname: str = "tmp",
        *,
        storage: TempStorage | None = None,
    ) -> str:
        """Return a prompt reference, recreating a file moved out of this work root."""
        storage = storage or TempStorage(work_root, temp_dirname)
        if (
            self.file_path is None
            or self.relative_path is None
            or not self.file_path.exists()
            or not storage.contains(self.file_path)
        ):
            data = self.data
            if self.file_path is not None and self.file_path.exists():
                data = self.file_path.read_bytes()
            if data is None:
                if self.is_binary:
                    raise FileNotFoundError(
                        app_text(
                            "errors_history.pasted_input.attachment_is_no_longer_available",
                            value_1=self.filename,
                        )
                    )
                data = self.content.encode("utf-8")
            self.file_path, self.relative_path = storage.write_file(
                self.filename or "user_input.md", data
            )
            if not self.filename:
                self.filename = self.file_path.name
        return format_user_input_file_xml(self.relative_path)

    def upload_payload(self, *, compact: bool = False) -> dict[str, Any]:
        """Serialize a staged file descriptor for the upload callback."""
        if compact:
            return {
                "filename": self.filename,
                "relative_path": self.relative_path,
                "is_binary": self.is_binary,
                "reload_from_storage": True,
            }
        return {
            "id": self.id,
            "content": self.content,
            "preview": self.preview,
            "token_count": self.token_count,
            "relative_path": self.relative_path,
            "filename": self.filename,
            "is_binary": self.is_binary,
            "file_size": self.file_size,
            "image_urls": self.image_urls,
            "pdf_pages": self.pdf_pages,
        }

    @classmethod
    def from_upload(
        cls,
        payload: Mapping[str, Any],
        work_root: Path | str | None = None,
        temp_dirname: str = "tmp",
        *,
        storage: TempStorage | None = None,
    ) -> StagedAttachment:
        """Stage inline data or restore a descriptor within this work root."""
        storage = storage or TempStorage(work_root, temp_dirname)
        if "data" in payload:
            data = payload["data"]
            if isinstance(data, str):
                data = base64.b64decode(data.split(",", 1)[-1], validate=True)
            if not isinstance(data, bytes):
                raise ValueError(
                    app_text(
                        "errors_history.pasted_input.uploaded_file_data_must_contain_bytes_or_base64_text"
                    )
                )
            return create_staged_attachment_from_file(
                payload.get("filename", payload.get("name", "uploaded_file")),
                data,
                work_root=work_root,
                storage=storage,
            )
        relative_path = str(payload.get("relative_path", ""))
        if not relative_path:
            raise ValueError(
                app_text(
                    "errors_history.pasted_input.uploaded_file_descriptor_has_no_relative_path"
                )
            )
        file_path = storage.resolve_attachment(relative_path)
        if payload.get("reload_from_storage"):
            return cls.from_file_data(
                str(payload.get("filename") or file_path.name),
                file_path.read_bytes(),
                file_path,
                relative_path,
            )
        return cls(
            id=str(payload.get("id") or uuid.uuid4().hex[:6]),
            content=str(payload.get("content", "")),
            preview=str(payload.get("preview", payload.get("filename", "file"))),
            token_count=int(payload.get("token_count", 0)),
            file_path=file_path,
            relative_path=relative_path,
            filename=str(payload.get("filename", "file")),
            is_binary=bool(payload.get("is_binary", False)),
            file_size=int(payload.get("file_size", 0)),
            image_urls=list(payload.get("image_urls", [])),
            pdf_pages=int(payload.get("pdf_pages", 0)),
        )

    @classmethod
    def from_saved_file(
        cls,
        relative_path: str,
        *,
        storage: TempStorage,
        image_destination: ImageDestination = "llm",
    ) -> StagedAttachment:
        """Restore an explicit upload using the storage's scoped public API."""
        file_path = storage.resolve_attachment(relative_path, allow_legacy=True)
        attachment = cls.from_file_data(
            file_path.name, file_path.read_bytes(), file_path, relative_path
        )
        attachment.select_image_destination(image_destination)
        return attachment

    @classmethod
    def from_file_data(
        cls,
        filename: str,
        data: bytes,
        file_path: Path | None = None,
        relative_path: str | None = None,
    ) -> StagedAttachment:
        """Validate and describe file data before any staging write."""
        image_urls, pdf_pages = attachment_images(filename, data)
        clean_name = clean_attachment_filename(filename)
        is_binary = bool(image_urls) or b"\x00" in data
        text_content = ""
        if not is_binary:
            try:
                text_content = data.decode("utf-8")
            except UnicodeDecodeError:
                is_binary = True
        return cls(
            id=uuid.uuid4().hex[:6],
            content=text_content,
            preview=clean_name,
            token_count=0 if is_binary else count_text_tokens(text_content),
            file_path=file_path,
            relative_path=relative_path,
            filename=clean_name,
            is_binary=is_binary,
            file_size=len(data),
            data=data,
            image_urls=image_urls,
            pdf_pages=pdf_pages,
        )

    def delete_file(self) -> None:
        """Remove the staged file when the user discards or inlines it."""
        if self.file_path is not None:
            try:
                self.file_path.unlink(missing_ok=True)
            except OSError:
                pass
        self.file_path = None
        self.relative_path = None


@dataclass(frozen=True)
class PreparedUserInput:
    prompt: str
    display_content: str | None
    title_text: str
    image_urls: list[str] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    attachment_paths: list[str] = field(default_factory=list)
    image_references: list[ImageReference] = field(default_factory=list)
    image_attachments: list[ImageAttachment] = field(default_factory=list)

    def to_chat_message(self) -> ChatMessage:
        """Use one mapping for new input and edited input."""
        return ChatMessage(
            role="user",
            content=self.prompt,
            display_content=self.display_content,
            image_urls=list(self.image_urls),
            image_paths=list(self.image_paths),
            attachment_paths=list(self.attachment_paths),
            image_references=list(self.image_references),
            image_attachments=list(self.image_attachments),
        )


def extract_content_preview(content: str, max_chars: int = 25) -> str:
    """Extract a short single-line preview of the content, suitable for a compact chip icon/box.

    Shows just the first meaningful line (or part of it that fits in the small icon box).
    """
    lines = content.splitlines()
    first_meaningful_line = ""
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("```"):
            continue
        first_meaningful_line = stripped
        break
    if not first_meaningful_line:
        for line in lines:
            stripped = line.strip()
            if stripped:
                first_meaningful_line = stripped
                break
    if not first_meaningful_line:
        first_meaningful_line = "pasted_text"
    if len(first_meaningful_line) > max_chars:
        return first_meaningful_line[:max_chars].rstrip() + "..."
    return first_meaningful_line


def create_staged_attachment(
    content: str,
    work_root: Path | str | None = None,
    temp_dirname: str = "tmp",
    *,
    storage: TempStorage | None = None,
) -> StagedAttachment:
    """Create a temporary markdown file and return a StagedAttachment descriptor."""
    tokens = count_text_tokens(content)
    preview = extract_content_preview(content)
    file_path, rel_path = create_input_markdown_file(
        content, work_root=work_root, temp_dirname=temp_dirname, storage=storage
    )
    uid = uuid.uuid4().hex[:6]
    return StagedAttachment(
        id=uid,
        content=content,
        preview=preview,
        token_count=tokens,
        file_path=file_path,
        relative_path=rel_path,
        filename=file_path.name,
        is_binary=False,
        file_size=len(content.encode("utf-8")),
    )


def create_staged_attachment_from_file(
    filename: str,
    data: bytes,
    work_root: Path | str | None = None,
    temp_dirname: str = "tmp",
    *,
    storage: TempStorage | None = None,
) -> StagedAttachment:
    """Stage an uploaded or dropped file of any type into work_root/tmp.

    Handles binary content and excessively long filenames safely.
    """
    attachment = StagedAttachment.from_file_data(filename, data)
    attachment.reference(work_root, temp_dirname, storage=storage)
    return attachment


def create_staged_attachments_from_text(
    text: str,
    work_root: Path | str | None = None,
    threshold: int = PASTE_TOKEN_THRESHOLD,
    temp_dirname: str = "tmp",
    *,
    storage: TempStorage | None = None,
) -> list[StagedAttachment]:
    """Stage text without leaving any of it inline."""
    _, attachments = stage_pasted_text(
        text,
        work_root,
        threshold,
        temp_dirname,
        storage=storage,
        keep_prose_inline=False,
    )
    return attachments


def stage_pasted_text(
    text: str,
    work_root: Path | str | None = None,
    threshold: int = PASTE_TOKEN_THRESHOLD,
    temp_dirname: str = "tmp",
    *,
    storage: TempStorage | None = None,
    keep_prose_inline: bool = True,
) -> tuple[str, list[StagedAttachment]]:
    """Replace large fenced blocks while preserving the surrounding prose."""
    if not text or not is_large_input(text, threshold=threshold):
        return text, []

    large_blocks = [
        match
        for match in re.finditer(r"```[a-zA-Z0-9_-]*\n[\s\S]*?\n```", text)
        if is_large_input(match.group(0), threshold=threshold)
    ]
    inline = ""
    if keep_prose_inline and len(large_blocks) >= 2:
        prose = []
        end = 0
        for match in large_blocks:
            prose.append(text[end : match.start()])
            end = match.end()
        inline = "".join(prose) + text[end:]
        parts = [match.group(0) for match in large_blocks]
    else:
        boundaries = [0, *(match.start() for match in large_blocks[1:]), len(text)]
        parts = [text[start:end] for start, end in zip(boundaries, boundaries[1:])]
    attachments = []
    try:
        for content in parts:
            attachments.append(
                create_staged_attachment(
                    content,
                    work_root=work_root,
                    temp_dirname=temp_dirname,
                    storage=storage,
                )
            )
    except (OSError, ValueError):
        for attachment in attachments:
            attachment.delete_file()
        raise
    return inline, attachments


def is_large_input(text: str, threshold: int = PASTE_TOKEN_THRESHOLD) -> bool:
    """Return True if text exceeds the token threshold using the exmekh_lib tokenizer."""
    if not text:
        return False
    return count_text_tokens(text) > threshold


def create_input_markdown_file(
    content: str,
    work_root: Path | str | None = None,
    temp_dirname: str = "tmp",
    *,
    storage: TempStorage | None = None,
) -> tuple[Path, str]:
    """Write text content to a markdown (.md) file in a temporary folder inside work_root.

    Returns the absolute path and the relative path (with forward slashes) relative to work_root.
    """
    return (storage or TempStorage(work_root, temp_dirname)).write_file(
        "user_input.md", content.encode("utf-8")
    )


def format_user_input_file_xml(relative_path: str) -> str:
    """Generate an English prompt reference for any staged file."""
    return app_text(
        "execution.pasted_input.file_reference", tag=XML_TAG_NAME, path=relative_path
    )


def prepare_user_input(
    text: str,
    *,
    work_root: Path | str | None = None,
    attachments: list[StagedAttachment] | None = None,
    temp_dirname: str = "tmp",
    use_file_references: bool = True,
    storage: TempStorage | None = None,
) -> PreparedUserInput:
    """Prepare model text and the separate text displayed in the chat."""
    storage = storage or TempStorage(work_root, temp_dirname)
    parts = [text]
    pdf_notices = []
    image_urls = []
    image_paths = []
    image_references = []
    image_attachments = []
    attachment_paths = []
    for attachment in attachments or []:
        parts.append(
            attachment.prompt_part(storage, use_file_references=use_file_references)
        )
        pdf_notices.append(attachment.pdf_notice())
        if attachment.relative_path:
            attachment_paths.append(attachment.relative_path)
            if attachment.image_urls:
                image_paths.append(attachment.relative_path)
        if metadata := attachment.image_metadata(len(image_urls)):
            image_attachments.append(metadata)
        if reference := attachment.image_edit_reference():
            image_references.append(reference)
        image_urls.extend(attachment.vision_urls)

    if attachments is None and use_file_references:
        prompt, display_content, _ = process_user_input_text(text, storage=storage)
    else:
        if image_references:
            parts.append(app_text("execution.pasted_input.image_edit_request"))
        prompt = "\n\n".join(filter(None, parts)) + "".join(pdf_notices)
        display_content = text if attachments else None

    # Older queued drafts may already contain file references in the text.
    for path in extract_attached_files_from_content(text):
        attachment_paths.append(path)
        if path in image_paths:
            continue
        try:
            file_path = storage.resolve_attachment(path, allow_legacy=True)
        except ValueError:
            continue
        if not file_path.is_file():
            continue
        attachment = StagedAttachment.from_saved_file(path, storage=storage)
        if attachment.image_urls:
            if metadata := attachment.image_metadata(len(image_urls)):
                image_attachments.append(metadata)
            image_urls.extend(attachment.vision_urls)
            image_paths.append(path)

    return PreparedUserInput(
        prompt=prompt,
        display_content=display_content,
        title_text=text
        or (
            attachments[0].preview
            if attachments
            else app_text("execution.pasted_input.attached_file")
        ),
        image_urls=image_urls,
        image_paths=image_paths,
        attachment_paths=list(dict.fromkeys(attachment_paths)),
        image_references=image_references,
        image_attachments=image_attachments,
    )


def resolve_attached_file_path(relative_path: str, work_root: Path | str) -> Path:
    """Resolve a chat attachment only within the work root's staging folder."""
    return TempStorage(work_root).resolve_attachment(relative_path)


def process_user_input_text(
    text: str,
    work_root: Path | str | None = None,
    threshold: int = PASTE_TOKEN_THRESHOLD,
    temp_dirname: str = "tmp",
    *,
    storage: TempStorage | None = None,
) -> tuple[str, str | None, list[Path]]:
    """Inspect text for one or more input blocks longer than threshold tokens.

    If any parts (or the whole text) exceed threshold:
    - Generates an MD text file for each large block in a temporary path within work_root.
    - In its place in the chat, appends an XML tag in English referencing the relative path.
    - Preserves the original user text for display to the user in the UI.

    Returns (processed_prompt, display_content, created_file_paths).
    """
    if not text or not is_large_input(text, threshold=threshold):
        return text, None, []

    created_files: list[Path] = []

    # 1. Check for fenced code blocks
    code_blocks = list(re.finditer(r"```[a-zA-Z0-9_-]*\n[\s\S]*?\n```", text))
    replacements: list[tuple[int, int, str]] = []

    for match in code_blocks:
        block_text = match.group(0)
        if is_large_input(block_text, threshold=threshold):
            file_path, rel_path = create_input_markdown_file(
                block_text,
                work_root=work_root,
                temp_dirname=temp_dirname,
                storage=storage,
            )
            created_files.append(file_path)
            xml_block = format_user_input_file_xml(rel_path)
            replacements.append((match.start(), match.end(), xml_block))

    if replacements:
        processed = text
        for start, end, rep in reversed(replacements):
            processed = processed[:start] + rep + processed[end:]
        return processed, text, created_files

    # 2. Check for paragraphs / blocks separated by double newlines (\n\n)
    paragraphs = text.split("\n\n")
    if len(paragraphs) > 1:
        new_paragraphs: list[str] = []
        replaced_any = False
        for p in paragraphs:
            if is_large_input(p, threshold=threshold):
                file_path, rel_path = create_input_markdown_file(
                    p, work_root=work_root, temp_dirname=temp_dirname, storage=storage
                )
                created_files.append(file_path)
                new_paragraphs.append(format_user_input_file_xml(rel_path))
                replaced_any = True
            else:
                new_paragraphs.append(p)
        if replaced_any:
            return "\n\n".join(new_paragraphs), text, created_files

    # 3. Default: the whole text exceeds threshold
    file_path, rel_path = create_input_markdown_file(
        text, work_root=work_root, temp_dirname=temp_dirname, storage=storage
    )
    created_files.append(file_path)
    xml_block = format_user_input_file_xml(rel_path)
    return xml_block, text, created_files


# An attachment reference inside a Markdown code example is ordinary user text.
_CODE = (
    r"(?m:^[ \t]{0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n[\s\S]*?"
    r"(?:^[ \t]{0,3}(?P=fence)[`~]*[ \t]*(?=\r?$)|\Z))"
    r"|(?<!`)(?P<ticks>`+)(?!`)[^\n]*?(?<!`)(?P=ticks)(?!`)"
)
_FILE_OPENING = rf'<{XML_TAG_NAME}\s+path="(?P<path>[^"]+)">'
_FILE_OPENINGS = re.compile(rf"{_CODE}|{_FILE_OPENING}")
_FILE_REFERENCES = re.compile(
    rf"{_CODE}|(?P<left>\n{{0,2}}){_FILE_OPENING}[\s\S]*?</{XML_TAG_NAME}>(?P<right>\n{{0,2}})"
)


def extract_attached_files_from_content(content: str) -> list[str]:
    """Extract relative paths from attachment tags outside Markdown code."""
    return [
        match["path"] for match in _FILE_OPENINGS.finditer(content) if match["path"]
    ]


def strip_user_input_file_xml(content: str) -> str:
    """Remove attachment tags outside Markdown code, retaining literal examples."""

    def remove_reference(match: re.Match[str]) -> str:
        if match["path"] is None:
            return match[0]
        if match.start() == 0 or match.end() == len(content):
            return ""
        return max(match["left"], match["right"], key=len)

    return _FILE_REFERENCES.sub(remove_reference, content)
