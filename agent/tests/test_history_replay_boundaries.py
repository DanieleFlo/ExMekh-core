from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from exmekh_lib.core.cache.session_cache import SessionCache
from exmekh_lib.core.cache.user_message_codec import deserialize_user_message
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.external_tool_output import (
    ExternalToolOutput,
    OutputTextFile,
)
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.models.tool_output_reference import ToolOutputReference
from exmekh_lib.core.models.user_message import UserMessage
from exmekh_lib.core.models.xml_header import XmlHeader
from exmekh_lib.core.tool_calls.execution_history import ExecutionHistory
from PIL import Image

from exmekh_agent.exmekh_bridge.agents.execution_restore import ExecutionHistoryRestorer
from exmekh_agent.exmekh_bridge.history import pasted_input
from exmekh_agent.exmekh_bridge.history.compaction import ModelContextCheckpoint
from exmekh_agent.exmekh_bridge.history.converter import (
    _restore_legacy_image_occurrences,
    convert_to_exmekh_messages,
    exmekh_messages_to_chat_messages,
    restore_node_history,
)
from exmekh_agent.exmekh_bridge.history.image_input import (
    image_data_url,
    serialize_user_content,
    user_content,
)
from exmekh_agent.exmekh_bridge.history.recorded_history import RecordedHistory
from exmekh_agent.exmekh_bridge.history.recorded_output import RecordedToolOutput
from exmekh_agent.exmekh_bridge.models import (
    ChatMessage,
    QueuedMessage,
    SteeringInsertion,
)


def _raw(role, content, **fields):
    return {"role": role, "content": content, **fields}


def _opening(name, call_id):
    return _raw(
        "assistant",
        None,
        tool_calls=[{"id": call_id, "function": {"name": name, "arguments": {}}}],
    )


def _jpeg_fixture():
    image = Image.new("RGB", (6, 8), "blue")
    url = image_data_url(image)
    return url, serialize_user_content(
        UserMessage(user_content("Inspect the image", [url]))
    )


@pytest.mark.parametrize("problem", ["mixed", "wrong_count", "mismatch", "malformed"])
def test_legacy_image_repair_leaves_ambiguous_checkpoint_usable(problem):
    url, content = _jpeg_fixture()
    source = ChatMessage(role="user", content="Inspect the image", image_urls=[url])
    restored = [_raw("user", content)]
    history = [source]
    if problem == "mixed":
        history.insert(0, UserMessage("An SDK message"))
    elif problem == "wrong_count":
        restored.append(_raw("user", "Unmatched request"))
    elif problem == "mismatch":
        restored = [_raw("user", "Different historical prompt")]
    elif problem == "malformed":
        # A previous export can refer to an image that is no longer readable.
        source.image_urls = ["not-an-image"]
    history.append(
        ChatMessage(
            role="assistant", model_context=ModelContextCheckpoint(history=restored)
        )
    )
    replayed = convert_to_exmekh_messages(history)
    assert [serialize_user_content(message) for message in replayed] == [
        item["content"] for item in restored
    ]


def test_legacy_repair_respects_confirmed_guidance_and_leaves_text_positions_stable():
    url, content = _jpeg_fixture()
    guidance = QueuedMessage(text="Inspect the image", image_urls=[url])
    checkpoint_history = [
        _raw("user", "Initial prompt"),
        _raw("assistant", "Working"),
        _raw("user", content),
    ]
    session = [
        ChatMessage(role="user", content="Initial prompt"),
        ChatMessage(
            role="assistant",
            steering_messages=[guidance],
            steering_insertions=[
                SteeringInsertion(
                    message_id="missing",
                    skill_path="/",
                    tool_name=None,
                    after_tool_call_id=None,
                ),
                SteeringInsertion(
                    message_id=guidance.id,
                    skill_path="/",
                    tool_name=None,
                    after_tool_call_id=None,
                ),
            ],
            model_context=ModelContextCheckpoint(history=checkpoint_history),
        ),
    ]
    result = convert_to_exmekh_messages(session)
    assert result[0].get_message() == "Initial prompt"
    assert serialize_user_content(result[-1]) == content


def test_repair_does_not_change_raw_list_without_a_saved_context():
    replayed = [_raw("user", "An earlier prompt")]
    _restore_legacy_image_occurrences(
        [ChatMessage(role="user", content="Prompt")], replayed
    )
    assert replayed == [_raw("user", "An earlier prompt")]


def test_skill_prompt_requires_a_matching_open_call_and_nonempty_result():
    skill = {"opening_tool_call_id": "skill-call", "skill": "diagnostic"}
    other_call = _opening("diagnostic", "other-call")
    missing_result = _opening("diagnostic", "skill-call")
    for history in (
        [other_call],
        [missing_result, _raw("tool", " ", tool_call_id="skill-call")],
    ):
        recorded = RecordedHistory([], [{**skill, "history": history}])
        assert recorded.skill_prompt_for_call("skill-call") is None


def test_malformed_argument_envelope_is_not_reported_as_rendering_arguments(
    monkeypatch,
):
    envelope = SimpleNamespace(field=Mock(side_effect=ValueError("Invalid arguments")))
    monkeypatch.setattr(XmlHeader, "parse_content", lambda _text: envelope)
    assert not RecordedToolOutput.has_arguments("<header>invalid</header>output")
    envelope.field.assert_called_once_with("args/*")


def test_restore_node_history_surfaces_invalid_active_frames():
    node = Mock()
    node.restore_history.side_effect = ValueError("Invalid skill opening frontier")
    with pytest.raises(ValueError, match="Invalid skill opening frontier"):
        restore_node_history(node, [], [UserMessage("Prompt")], active_skills=(Mock(),))
    assert node.restore_history.call_count == 1


def test_staging_rollback_deletes_only_files_created_by_the_failed_upload(
    monkeypatch, tmp_path
):
    create = pasted_input.create_staged_attachment
    written = []

    def create_first_only(content, **options):
        if written:
            raise OSError("Disk is full")
        attachment = create(content, **options)
        written.append(attachment)
        return attachment

    monkeypatch.setattr(pasted_input, "create_staged_attachment", create_first_only)
    first = "```text\n" + "alpha " * 100 + "\n```"
    second = "```text\n" + "beta " * 100 + "\n```"
    with pytest.raises(OSError, match="Disk is full"):
        pasted_input.stage_pasted_text(
            first + "\n\n" + second, work_root=tmp_path, threshold=20
        )
    assert len(written) == 1
    assert list(tmp_path.rglob("*.md")) == []


def _tool_turn(call_id, name, output_id, body, **fields):
    return ChatMessage(
        role="assistant",
        raw_history=[
            _opening(name, call_id),
            _raw(
                "tool",
                XmlHeader("Tool", name, output_id).prepend_to(body),
                tool_call_id=call_id,
                **fields,
            ),
        ],
    )


def test_legacy_attachment_parts_are_retained_in_sdk_output_cache(tmp_path):
    _, content = _jpeg_fixture()
    message = _tool_turn(
        "first", "inspect", "output", "A saved image", attachments=content
    )
    with SessionCache(tmp_path) as session:
        cache = session.node("test")
        ExecutionHistoryRestorer(ExecutionHistory(), cache).restore([message])
        entry = cache.get("output")
        assert entry.user_message is not None
        assert (
            serialize_user_content(deserialize_user_message(entry.user_message))
            == content
        )


def test_restore_prefers_present_external_output_to_archived_file_manifest(tmp_path):
    existing = ExternalToolOutput(
        22, 2, 20, (OutputTextFile("live/result.txt", 22, 2),), files_available=True
    )
    message = _tool_turn("first", "inspect", "output", existing.render())
    history = ExecutionHistory()
    with SessionCache(tmp_path) as session:
        cache = session.node("test")
        ExecutionHistoryRestorer(
            history, cache, restore_files=lambda _: existing
        ).restore([message])
        restore_files = Mock(
            side_effect=AssertionError("Existing output already available")
        )
        second_history = ExecutionHistory()
        ExecutionHistoryRestorer(
            second_history, cache, restore_files=restore_files
        ).restore([message])
        assert second_history.entries[0].read_output(cache).external_output == existing
        restore_files.assert_not_called()


@pytest.mark.parametrize(
    "references", [None, (ToolOutputReference("inspect", "other-output"),)]
)
def test_colliding_output_id_does_not_rewrite_replaced_cache_owner(
    tmp_path, references
):
    old = _tool_turn("first", "inspect", "same-id", "old evidence")
    owner = ChatMessage(
        role="assistant",
        raw_history=[
            _opening("search", "owner"),
            _raw(
                "tool",
                XmlHeader(
                    "Tool",
                    "search",
                    "owner-id",
                    fields={
                        "used-tools": [
                            ToolOutputReference("inspect", "same-id").to_dict()
                        ],
                    },
                ).prepend_to("summary"),
                tool_call_id="owner",
            ),
        ],
    )
    fresh = _tool_turn("second", "inspect", "same-id", "new evidence")
    history = ExecutionHistory()
    with SessionCache(tmp_path) as session:
        cache = session.node("node")
        restorer = ExecutionHistoryRestorer(history, cache)
        restorer.restore([old, owner])
        cache.store(replace(cache.get("owner-id"), used_tools=references))
        restorer.restore([fresh])
        assert cache.get("owner-id").used_tools == references
        assert history.entries[0].read_output(cache).result == "old evidence"
        assert history.entries[-1].read_output(cache).result == "new evidence"


@pytest.mark.parametrize(
    "source,name,expected",
    [
        ("DeepSkill", "inspect", True),
        ("DeepSkill", "other", False),
        ("Tool", "inspect", False),
    ],
)
def test_import_recognizes_only_matching_skill_result_envelopes(source, name, expected):
    calls = [ToolCall(id="call", function=FunctionCall(name="inspect", arguments={}))]
    output = XmlHeader(source, name, "output").prepend_to("Findings")
    replayed = exmekh_messages_to_chat_messages(
        [
            AssistantMessage(None, tool_calls=calls),
            ToolMessage(output, "call", "inspect"),
        ]
    )
    assert bool(replayed[-1].skills) is expected
    assert bool(replayed[-1].tool_events) is not expected
