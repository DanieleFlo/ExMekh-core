"""Restore steering IDs in their own skill scope without duplicating descendants."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from exmekh_lib.capabilities.tools.read_tool_output.tool_output_reader import (
    ToolOutputReader,
)
from exmekh_lib.core.cache.output_file_workspace import OutputFileWorkspace
from exmekh_lib.core.cache.session_cache import SessionCache
from exmekh_lib.core.cache.tool_call_record import ToolCallRecord
from exmekh_lib.core.cache.user_message_codec import serialize_user_message
from exmekh_lib.core.models.external_tool_output import (
    ExternalToolOutput,
    OutputTextFile,
)
from exmekh_lib.core.models.tool_output_reference import ToolOutputReference
from exmekh_lib.core.models.user_message import ImagesUserMessage, UserMessage
from exmekh_lib.core.models.xml_header import XmlHeader
from exmekh_lib.core.tool_calls.execution_history import ExecutionHistory
from exmekh_lib.utils.xml import stringify_tool_result
from PIL import Image

from exmekh_agent.exmekh_bridge.history.converter import (
    reconstruct_execution_history_and_cache,
)
from exmekh_agent.exmekh_bridge.history.recorded_output import RecordedToolOutput
from exmekh_agent.exmekh_bridge.history.steering_history import (
    direct_steering_output_ids,
)
from exmekh_agent.exmekh_bridge.models import ChatMessage


def header(output_id: str, references: list[tuple[str, str]]) -> str:
    items = "".join(
        f"<item><name>{name}</name><id>{ref}</id></item>" for name, ref in references
    )
    return (
        f"<header><name>skill</name><type>DeepSkill</type><id>{output_id}</id>"
        f'<used-tools type="array">{items}</used-tools></header>\ndone'
    )


def opening(name: str, call_id: str) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [
            {"id": call_id, "function": {"name": name, "arguments": {}}},
        ],
    }


def test_restored_calls_with_a_shared_output_id_keep_distinct_results(tmp_path: Path):
    raw = []
    for name in ("call_sub_agent", "search-web"):
        raw.extend(
            [
                opening(name, name),
                {
                    "role": "tool",
                    "tool_call_id": name,
                    "content": f"<header><name>{name}</name><id>0_0_0</id></header>\n{name} result",
                },
            ]
        )
    cache_session = SessionCache(tmp_path)
    try:
        cache = cache_session.node("root")
        history = ExecutionHistory()
        reconstruct_execution_history_and_cache(
            [ChatMessage(role="assistant", raw_history=raw)], history, cache
        )
        first, second = history.entries
        assert first.saved_output_id != second.saved_output_id
        assert first.read_output(cache).result == "call_sub_agent result"
        assert second.read_output(cache).result == "search-web result"
    finally:
        cache_session.close()


def test_reused_id_updates_the_earlier_skill_reference_and_keeps_its_preview(
    tmp_path: Path,
):
    reference = ToolOutputReference("read-file", "0_0_0", preview="old evidence")
    raw = []
    for name, call_id, output_id, body, fields in (
        ("read-file", "read-old", "0_0_0", "old evidence", {}),
        (
            "file-processing",
            "skill",
            "skill-output",
            "done",
            {"used-tools": [reference.to_dict()]},
        ),
        ("read-file", "read-new", "0_0_0", "new evidence", {}),
    ):
        source = "DeepSkill" if fields else "Tool"
        raw.extend(
            [
                opening(name, call_id),
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": XmlHeader(
                        source, name, output_id, fields=fields
                    ).prepend_to(body),
                },
            ]
        )
    raw[1]["attachments"] = serialize_user_message(
        UserMessage(ImagesUserMessage([Image.new("RGB", (1, 1))]))
    )
    with SessionCache(tmp_path) as session:
        cache = session.node("root")
        history = ExecutionHistory()
        reconstruct_execution_history_and_cache(
            [ChatMessage(role="assistant", raw_history=raw)], history, cache
        )
        archived_id = history.entries[0].saved_output_id
        assert archived_id is not None and archived_id != reference.id
        assert cache.get("skill-output").used_tools == (
            ToolOutputReference("read-file", archived_id, preview="old evidence"),
        )
        assert cache.get(archived_id).result == "old evidence"
        assert cache.get(archived_id).user_message is not None
        assert cache.get(reference.id).result == "new evidence"
        assert cache.get(reference.id).user_message is None


def test_restored_temporary_manifest_reports_the_payload_unavailable(tmp_path: Path):
    manifest = ExternalToolOutput(22, 2, 20, (OutputTextFile("tmp/result.txt", 22, 2),))
    original = (
        "<header><name>read-web-page</name><id>saved</id></header>\n"
        + manifest.render()
    )
    message = ChatMessage(
        role="assistant",
        raw_history=[
            opening("read-web-page", "web-call"),
            {"role": "tool", "tool_call_id": "web-call", "content": original},
        ],
    )
    session = SessionCache(tmp_path)
    try:
        cache = session.node("root")
        history = ExecutionHistory()
        reconstruct_execution_history_and_cache([message], history, cache)
        recovered = history.entries[0].read_output(cache).external_output
        assert recovered.files == manifest.files
        assert not recovered.files_available
        read = ToolOutputReader(lambda: cache).read("saved").content
        assert "tmp/result.txt" in read
        assert '<files_available type="boolean">false</files_available>' in read
        assert message.raw_history[1]["content"] == original
    finally:
        session.close()


def test_restored_archive_publishes_readable_paths_in_the_new_node(tmp_path: Path):
    work_root = tmp_path / "work"
    archive = "chat/main"
    work_root.mkdir()
    parts = ("first part", "\nsecond part")
    with SessionCache(tmp_path / "cache") as session:
        cache = session.node("original-node")
        workspace = OutputFileWorkspace(lambda: cache, work_root)
        workspace.set_archive(archive)
        paths = workspace.write("original", parts)
        reference = ExternalToolOutput(
            22,
            2,
            20,
            tuple(OutputTextFile(path, 11, 1) for path in paths),
            archive_id=workspace.archive_parts(parts),
        )
    assert not (work_root / paths[0]).exists()
    message = ChatMessage(
        role="assistant",
        raw_history=[
            opening("read-web-page", "web-call"),
            {
                "role": "tool",
                "tool_call_id": "web-call",
                "content": XmlHeader("Tool", "read-web-page", "saved").prepend_to(
                    reference.render()
                ),
            },
        ],
    )

    with SessionCache(tmp_path / "cache") as session:
        cache = session.node("new-node")
        workspace = OutputFileWorkspace(lambda: cache, work_root)
        workspace.set_archive(archive)
        reconstruct_execution_history_and_cache(
            [message],
            ExecutionHistory(),
            cache,
            restore_files=workspace.restore,
        )
        recovered = ToolOutputReader(lambda: cache).read("saved").external_output
        assert recovered is not None and recovered.files_available
        assert recovered.files != reference.files
        assert workspace.read_text(recovered) == "".join(parts)
        for item, part in zip(recovered.files, parts, strict=True):
            path = work_root / item.path
            assert workspace.read_limit(path, 0) == len(part)
        other = OutputFileWorkspace(lambda: session.node("other-node"), work_root)
        other.set_archive("chat/other")
        assert not other.restore(reference).files_available
        with pytest.raises(ValueError, match="not available"):
            other.read_text(recovered)


def test_restore_keeps_undispatched_calls_out_of_execution_history():
    message = ChatMessage(
        role="assistant",
        raw_history=[
            opening("delete-file", "cancelled"),
            {
                "role": "tool",
                "tool_call_id": "cancelled",
                "content": stringify_tool_result(
                    {"status": "cancelled", "executed": False}
                ),
            },
            opening("read-file", "executed"),
            {"role": "tool", "tool_call_id": "executed", "content": "legacy output"},
        ],
    )
    history = ExecutionHistory()
    reconstruct_execution_history_and_cache([message], history)
    assert [(entry.name, entry.call_id) for entry in history.entries] == [
        ("read-file", "executed")
    ]


@pytest.mark.parametrize(
    "output",
    [
        "legacy output",
        "<header><used-tools></header>",
        "<header><used-tools><item><name>x</name></item></used-tools></header>",
        "<header><id>old</id></header>",
    ],
)
def test_missing_or_invalid_references_do_not_invent_steering_ids(output: str) -> None:
    parsed = RecordedToolOutput.parse(output)
    assert parsed is None or parsed.used_tools is None
    assert direct_steering_output_ids(parsed, []) == []


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("nested_output_from_reply", [False, True])
def test_parent_and_nested_steering_keep_order_ids_and_scope(
    tmp_path: Path, use_cache: bool, nested_output_from_reply: bool
) -> None:
    nested_refs = [("steering_message", "nested-guidance")]
    parent_refs = [
        ("steering_message", "first-guidance"),
        *nested_refs,
        ("steering_message", "last-guidance"),
    ]
    nested_output = header("nested-output", nested_refs)
    nested = {
        "skill": "nested",
        "opening_tool_call_id": "open-nested",
        "history": [
            opening("nested", "open-nested"),
            {"role": "tool", "content": "opened"},
            {"role": "user", "content": "Repeated text"},
        ],
        "children": [],
        "output": "" if nested_output_from_reply else nested_output,
    }
    parent_output = header("parent-output", parent_refs)
    parent = {
        "skill": "parent",
        "opening_tool_call_id": "open-parent",
        "history": [
            opening("parent", "open-parent"),
            {"role": "tool", "content": "opened"},
            {"role": "user", "content": "Repeated text"},
            opening("nested", "open-nested"),
            {"role": "tool", "tool_call_id": "open-nested", "content": nested_output},
            {"role": "user", "content": "Repeated text"},
        ],
        "children": [nested],
        "output": parent_output,
    }
    message = ChatMessage(
        role="assistant",
        raw_history=[
            {"role": "user", "content": "Root guidance stays in history"},
            opening("parent", "open-parent"),
            {"role": "tool", "tool_call_id": "open-parent", "content": parent_output},
        ],
        skill_history_tree=[parent],
    )
    session_cache = SessionCache(tmp_path)
    try:
        cache = session_cache.node("root") if use_cache else None
        history = ExecutionHistory()
        reconstruct_execution_history_and_cache([message], history, cache)
        assert [(e.name, e.call_id) for e in history.entries] == [
            ("parent", "open-parent"),
            ("steering_message", "first-guidance"),
            ("nested", "open-nested"),
            ("steering_message", "nested-guidance"),
            ("steering_message", "last-guidance"),
        ]
        if cache is not None:
            for output_id, scope in [
                ("first-guidance", "/parent"),
                ("nested-guidance", "/parent/nested"),
                ("last-guidance", "/parent"),
            ]:
                record = cache.get(output_id)
                assert record.source == "UserMessage"
                assert record.skill_path == scope
                assert record.result == "Repeated text"
                assert record.user_message["parts"] == [
                    {"type": "text", "text": "Repeated text"}
                ]
            assert [
                (r.name, r.id) for r in cache.get("parent-output").used_tools
            ] == parent_refs
    finally:
        session_cache.close()


def test_a_saved_read_with_missing_original_guidance_does_not_fabricate_it(
    tmp_path: Path,
) -> None:
    session_cache = SessionCache(tmp_path)
    try:
        cache = session_cache.node("root")
        message = ChatMessage(
            role="assistant",
            raw_history=[
                opening("read_tool_output", "read"),
                {
                    "role": "tool",
                    "tool_call_id": "read",
                    "content": "<header><name>steering_message</name><type>UserMessage</type><id>missing</id></header>text",
                },
            ],
        )
        history = ExecutionHistory()
        reconstruct_execution_history_and_cache([message], history, cache)
        assert history.count == 1
        assert cache.get("missing") is None
    finally:
        session_cache.close()


def test_rereading_a_tool_preserves_its_original_invocation_metadata(
    tmp_path: Path,
) -> None:
    output = "<header><name>work</name><type>Tool</type><id>original-output</id></header>result"
    call = opening("work", "original-call")
    call["tool_calls"][0]["function"]["arguments"] = {"path": "report.txt"}
    message = ChatMessage(
        role="assistant",
        raw_history=[
            call,
            {"role": "tool", "tool_call_id": "original-call", "content": output},
            opening("read_tool_output", "read-call"),
            {"role": "tool", "tool_call_id": "read-call", "content": output},
        ],
    )
    session_cache = SessionCache(tmp_path)
    try:
        cache = session_cache.node("root")
        history = ExecutionHistory()
        reconstruct_execution_history_and_cache([message], history, cache)
        record = cache.get("original-output")
        assert record.name == "work"
        assert record.tool_call_id == "original-call"
        assert record.args == {"path": "report.txt"}
        recovered = ToolOutputReader(lambda: cache).read("original-output")
        parsed = XmlHeader.parse_content(recovered.content)
        assert parsed is not None
        assert ET.fromstring(parsed.header).findtext("args/path") == "report.txt"
        assert parsed.body == "result"
        assert [entry.saved_output_id for entry in history.entries] == [
            "original-output",
            "original-output",
        ]
    finally:
        session_cache.close()


@pytest.mark.parametrize(
    "references",
    [
        "<item><name>work</name></item>",
        "<item><name> </name><id>output</id></item>",
    ],
)
def test_malformed_references_do_not_discard_a_valid_output(references: str) -> None:
    output = RecordedToolOutput.parse(
        f"<header><id>saved</id><used-tools>{references}</used-tools></header>body"
    )
    assert output is not None
    assert output.id == "saved"
    assert output.body == "body"
    assert output.used_tools is None


def test_an_explicit_empty_reference_list_remains_distinct_from_legacy_metadata() -> (
    None
):
    output = RecordedToolOutput.parse(
        "<header><id>saved</id><used-tools /></header>\nbody"
    )
    assert output == RecordedToolOutput("", "Tool", "saved", "body", ())


def test_a_skill_read_without_original_history_retains_the_output_identity(
    tmp_path: Path,
) -> None:
    output = header("saved-skill", [("work", "work-output")])
    message = ChatMessage(
        role="assistant",
        raw_history=[
            opening("read_tool_output", "read-call"),
            {"role": "tool", "tool_call_id": "read-call", "content": output},
        ],
    )
    session_cache = SessionCache(tmp_path)
    try:
        cache = session_cache.node("root")
        history = ExecutionHistory()
        reconstruct_execution_history_and_cache([message], history, cache)
        record = cache.get("saved-skill")
        assert record.name == "skill"
        assert record.source == "DeepSkill"
        assert record.result == {"text": "done"}
        assert record.tool_call_id is None
        assert record.args == {}
        assert [(ref.name, ref.id) for ref in record.used_tools] == [
            ("work", "work-output")
        ]
        assert history.entries[0].recoverable_output_id(cache) == "saved-skill"
    finally:
        session_cache.close()


def test_recorded_output_preserves_base64_fields_and_exact_body():
    body = "\n\r\n  original body\r\n"
    text = XmlHeader(
        "DeepSkill",
        "skill\x00",
        "id\x01",
        fields={
            "thinking": "thought\x02",
            "used-tools": [{"name": "tool\x03", "id": "child\x04"}],
        },
    ).prepend_to(body)
    parsed = RecordedToolOutput.parse(text)
    assert parsed is not None
    assert parsed.name == "skill\x00"
    assert parsed.id == "id\x01"
    assert parsed.thinking == "thought\x02"
    assert parsed.body == body
    assert parsed.used_tools == (ToolOutputReference("tool\x03", "child\x04"),)
    envelope = RecordedToolOutput.split_header(text)
    assert envelope is not None and envelope[1] == body


@pytest.mark.parametrize("field", ["id", "name", "thinking"])
def test_invalid_encoded_metadata_does_not_become_a_literal_identifier(field):
    text = (
        f'<header><id>valid</id><{field} encoding="base64">???</{field}></header>body'
        if field != "id"
        else '<header><id encoding="base64">???</id></header>body'
    )
    assert RecordedToolOutput.parse(text) is None


def test_incomplete_legacy_snapshot_preserves_the_existing_output_attachment(tmp_path):
    image = Image.new("RGB", (4, 8), "blue")
    attachment = serialize_user_message(UserMessage(ImagesUserMessage([image])))
    message = ChatMessage(
        role="assistant",
        raw_history=[
            opening("read-file", "original-call"),
            {
                "role": "tool",
                "tool_call_id": "original-call",
                "content": XmlHeader("Tool", "read-file", "saved-output").prepend_to(
                    "old result"
                ),
            },
        ],
    )
    with SessionCache(tmp_path / "cache") as session:
        cache = session.node("main")
        cache.store(
            ToolCallRecord(
                name="read-file",
                id="saved-output",
                tool_call_id="original-call",
                args={},
                result="old result",
                user_message=attachment,
            )
        )
        reconstruct_execution_history_and_cache([message], ExecutionHistory(), cache)
        assert cache.get("saved-output").user_message == attachment
