"""Parse persisted output through ExMekh-Lib's public XML metadata interface."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from xml.etree import ElementTree as ET

from exmekh_lib.core.models.tool_output_reference import ToolOutputReference
from exmekh_lib.core.models.xml_header import XmlHeader, XmlHeaderContent


@dataclass(frozen=True, slots=True)
class RecordedToolOutput:
    name: str
    source: str
    id: str
    body: str
    used_tools: tuple[ToolOutputReference, ...] | None
    thinking: str = ""
    summary_mode: str | None = None

    @classmethod
    def reports_failure(cls, text: str | None) -> bool:
        """Only an explicit top-level boolean can mark a tool result as negative."""
        if not text or "false" not in text:
            return False
        _, body = cls.split_header(text) or ("", text)
        body = body.lstrip()
        try:
            if body.startswith("{"):
                return json.loads(body).get("ok") is False
            if body.startswith("<tool-result"):
                result = ET.fromstring(body)
                ok = result.findtext("ok[@type='boolean']") or ""
                return result.tag == "tool-result" and ok.strip() == "false"
        except (ValueError, ET.ParseError, RecursionError):
            pass
        return False

    @staticmethod
    def cancelled_before_execution(text: str) -> bool:
        """Recognize a transcript receipt for a generated, undispatched call."""
        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            return False
        return (
            root.tag == "tool-result"
            and root.findtext("status") == "cancelled"
            and root.findtext("executed") == "false"
        )

    @staticmethod
    def _content(text: object) -> XmlHeaderContent | None:
        if not isinstance(text, str):
            return None
        return XmlHeader.parse_content(text.lstrip())

    @classmethod
    def split_header(cls, text: object) -> tuple[str, str] | None:
        """Separate the recorded envelope without changing tool-authored text."""
        parsed = cls._content(text)
        return None if parsed is None else (parsed.header, parsed.body)

    @classmethod
    def output_ids(cls, text: object) -> Iterator[str]:
        output = cls.parse(text)
        if output is not None:
            yield output.id
            yield from (reference.id for reference in output.used_tools or ())

    @classmethod
    def parse(cls, text: object) -> RecordedToolOutput | None:
        parsed = cls._content(text)
        if parsed is None:
            return None
        try:
            output_id = (parsed.field("id") or "").strip()
            if not output_id:
                return None
            name = (parsed.field("name") or "").strip()
            source = (parsed.field("type") or "Tool").strip()
            thinking = parsed.field("thinking") or ""
            summary_mode = parsed.field("summary-mode")
        except (TypeError, ValueError):
            return None
        try:
            references = parsed.output_references()
        except (TypeError, ValueError):
            references = None
        return cls(
            name=name,
            source=source,
            id=output_id,
            body=parsed.body,
            used_tools=references,
            thinking=thinking,
            summary_mode=summary_mode,
        )
