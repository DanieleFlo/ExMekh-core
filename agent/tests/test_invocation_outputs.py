from __future__ import annotations

import html
from copy import deepcopy

import pytest

from exmekh_agent.exmekh_bridge.history.compaction import ModelContextCheckpoint
from exmekh_agent.exmekh_bridge.models import ChatMessage, SkillNode, ToolEvent
from exmekh_agent.ui.history.json_format import format_json_to_highlighted_html
from exmekh_agent.ui.shared.output_format import (
    format_output_html,
    format_raw_output_text,
)


def output_for_call(root, tree, call_id):
    return ChatMessage(
        role="assistant", raw_history=root, skill_history_tree=tree
    ).output_for_call(call_id)


@pytest.mark.parametrize(
    ("body", "failed"),
    [
        (None, False),
        ("plain text: false", False),
        ('{"ok": false, "error_code": "file_not_found"}', True),
        ('{"results": [{"ok": false}]}', False),
        ('{"ok": "false"}', False),
        ('{"ok": false', False),
        ('<tool-result><ok type="boolean">false</ok></tool-result>', True),
        ('<tool-result><ok type="boolean">\n  false\n</ok></tool-result>', True),
        ('<tool-result><ok type="string">false</ok></tool-result>', False),
        (
            '<tool-result><items><ok type="boolean">false</ok></items></tool-result>',
            False,
        ),
        ('<tool-result><ok type="boolean">false', False),
        (
            '<header><id>one</id></header>\n<tool-result type="object"><ok type="boolean">false</ok></tool-result>',
            True,
        ),
    ],
)
def test_tool_warning_requires_explicit_negative_result(body, failed):
    event = ToolEvent(tool_name="inspect-file")
    assert event.outcome(body) == ("negative_result" if failed else "completed")
    failed_event = ToolEvent(tool_name="inspect-file", status="error")
    assert failed_event.outcome(body) == "failed"
    running = ToolEvent(tool_name="inspect-file", status="running")
    assert running.outcome(body) == "running"


def test_outputs_correlate_ids_in_root_nested_and_empty_results():
    root = [
        {"role": "assistant", "tool_call_id": "wrong", "content": "Not output"},
        {"role": "tool", "tool_call_id": "first", "content": None},
        {"role": "tool", "tool_call_id": "first", "content": "Correct result"},
    ]
    tree = [
        {
            "history": None,
            "children": [
                {
                    "history": [
                        {
                            "role": "tool",
                            "tool_call_id": "inner",
                            "content": {"answer": 42},
                        }
                    ]
                }
            ],
        }
    ]
    assert output_for_call(root, tree, "first") == "Correct result"
    assert output_for_call(root, tree, "inner") == '{\n  "answer": 42\n}'
    assert output_for_call(root, tree, "wrong") is None
    assert output_for_call(root, tree, None) is None
    assert output_for_call([], [], "absent") is None
    assert (
        output_for_call(
            [{"role": "tool", "tool_call_id": "empty", "content": ""}], [], "empty"
        )
        == ""
    )


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "plain\ntext",
        '{"items":[1,2]}',
        "<result><line>value</line></result>",
        "<unclosed>",
        '<script>alert("bad")</script>',
        "<header><name>x</name><type>Tool</type><id>one</id><thinking>reason\nmore</thinking></header>\nresult",
        "<header><name>x</name><id>two</id></header>\nresult",
    ],
)
def test_readable_outputs_never_insert_untrusted_html(text):
    result = format_output_html(text)
    assert "<script>" not in result
    if text and "<script>" in text:
        assert "&lt;script&gt;" in result
    if text and "<thinking>" in text:
        assert "output-thinking" in result and "reason\nmore" in result
    if text == '{"items":[1,2]}':
        assert '\n  "items": [' in html.unescape(result)
    if text == "<result><line>value</line></result>":
        assert "\n  &lt;line&gt;" in result


def test_raw_multiline_strings_and_single_line_headers_use_readable_output():
    text = "first line\nsecond line"
    formatted = format_json_to_highlighted_html({"content": text})
    assert "json-readable-string" in formatted and text in formatted
    header = "<header><name>read</name><id>abc</id></header>result"
    assert "&lt;header&gt;" in format_json_to_highlighted_html(header)
    assert "output-header" not in format_json_to_highlighted_html(header)


def test_legacy_function_outputs_use_the_same_invocation_lookup():
    message = ChatMessage(
        role="assistant",
        raw_history=[
            {"role": "FUNCTION", "tool_call_id": "legacy", "content": "Legacy result"},
            {"role": "tool", "content": "No invocation identity"},
        ],
    )
    assert message.output_for_call("legacy") == "Legacy result"
    assert message.output_for_call(None) is None


def test_compacted_skill_uses_saved_return_by_opening_call_id():
    response = "<header><name>research</name><id>saved</id></header>\nresult"
    message = ChatMessage(
        role="assistant",
        skill_history_tree=[
            {
                "skill": "parent",
                "children": [
                    {
                        "skill": "research",
                        "history": [
                            {
                                "role": "assistant",
                                "tool_calls": [{"id": "first", "name": "research"}],
                            }
                        ],
                        "output": "",
                    },
                    {
                        "skill": "research",
                        "opening_tool_call_id": "second",
                        "output": response,
                    },
                ],
            }
        ],
    )
    assert message.output_for_call("second") == response
    assert message.output_for_call("first") == ""
    assert message.output_for_call("unrelated") is None


def test_skill_prompt_matches_the_opening_batch_in_legacy_nested_history():
    final = "Completed research"
    instructions = "Search within Europe.\n<tools>inspect-file</tools>"
    message = ChatMessage(
        role="assistant",
        raw_history=[{"role": "tool", "tool_call_id": "nested", "content": final}],
        skill_history_tree=[
            {
                "skill": "parent",
                "children": [
                    {
                        "skill": "research",
                        "history": [
                            {
                                "role": "assistant",
                                "tool_calls": [
                                    {"id": "other", "name": "inspect-file"},
                                    {"id": "nested", "name": "research"},
                                ],
                            },
                            {"role": "tool", "content": "Other tool result"},
                            {
                                "role": "function",
                                "name": "research",
                                "content": instructions,
                            },
                        ],
                        "output": final,
                    },
                    {
                        "skill": "research",
                        "opening_tool_call_id": "without-prompt",
                        "history": [
                            {
                                "role": "tool",
                                "tool_call_id": "without-prompt",
                                "content": "A legacy tool record without an opening assistant message",
                            }
                        ],
                        "output": final,
                    },
                ],
            }
        ],
    )
    assert message.skill_prompt_for_call("nested") == instructions
    assert message.output_for_call("nested") == final
    assert message.skill_prompt_for_call("without-prompt") is None
    assert message.skill_prompt_for_call("other") is None
    assert message.skill_prompt_for_call(None) is None
    skill = SkillNode(
        name="research", path="/outer/research", depth=2, opening_tool_call_id="nested"
    )
    invocation, output = message.skill_opening_output(skill)
    assert output == instructions
    assert invocation.skill_path == "/outer" and invocation.depth == 1
    assert not invocation.has_timing
    assert message.skill_opening_output(SkillNode(opening_tool_call_id="other")) is None
    assert message.skill_opening_output(SkillNode()) is None


@pytest.mark.parametrize(
    "result", ["Return these instructions.", "Work finished.", None]
)
def test_skill_prompt_and_output_are_distinct_records(result):
    opening = [
        {"role": "assistant", "tool_calls": [{"id": "open", "name": "research"}]},
        {
            "role": "tool",
            "tool_call_id": "open",
            "content": "Return these instructions.",
        },
    ]
    message = ChatMessage(
        role="assistant",
        raw_history=opening,
        model_context=ModelContextCheckpoint(history=opening),
        skill_history_tree=[
            {"skill": "research", "history": opening, "output": result}
        ],
    )
    assert message.skill_prompt_for_call("open") == "Return these instructions."
    assert message.output_for_call("open") == result


def test_invocation_details_can_be_recovered_from_checkpoint_replacements():
    message = ChatMessage(
        role="assistant",
        model_context=ModelContextCheckpoint(
            history=[
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "marker", "name": "compact"}],
                }
            ],
            replacements={
                "marker": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "original",
                                "name": "research",
                                "arguments": {"query": "retained"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "original", "content": "saved"},
                ]
            },
        ),
    )
    event = ToolEvent(tool_name="research", tool_call_id="original")
    assert message.output_for_call(event.tool_call_id) == "saved"
    assert message.arguments_for_tool(event) == {"query": "retained"}


def test_invocation_panel_renders_full_header_and_original_body_safely():
    header = "<header><name>research</name><id>saved</id><args><x>1</x></args></header>"
    body = '{"answer":[1,2],"html":"<script>"}'
    rendered = format_output_html(f"{header}\n{body}", show_response=True)
    assert header in html.unescape(rendered)
    assert body in html.unescape(rendered)
    assert "<script>" not in rendered


@pytest.mark.parametrize("reverse", [False, True])
def test_archived_read_tool_output_keeps_original_header_and_matches_summary_mode(
    reverse,
):
    calls = [
        {
            "id": mode,
            "function": {
                "name": "read_tool_output",
                "arguments": {"output_id": "cached", "summary_mode": mode},
            },
        }
        for mode in ("none", "brief", "detailed")
    ]
    outputs = [
        {
            "role": "tool",
            "content": (
                "<header><name>read-web-page</name><type>Tool</type><id>cached</id>"
                + (f"<summary-mode>{mode}</summary-mode>" if mode != "none" else "")
                + "</header>\n"
                + mode.upper()
                + " RESULT"
            ),
        }
        for mode in ("none", "brief", "detailed")
    ]
    history = [
        {"role": "assistant", "tool_calls": calls},
        *(reversed(outputs) if reverse else outputs),
    ]
    before = deepcopy(history)
    message = ChatMessage(role="assistant", raw_history=history)
    for mode in ("none", "brief", "detailed"):
        assert message.output_for_call(mode).endswith(mode.upper() + " RESULT")
    assert history == before
    assert all("tool_call_id" not in output for output in outputs)


def test_cached_result_with_other_id_is_not_assigned_to_read_tool_output():
    message = ChatMessage(
        role="assistant",
        raw_history=[
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "read",
                        "function": {
                            "name": "read_tool_output",
                            "arguments": {"output_id": "wanted"},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": "<header><name>origin</name><id>different</id></header>Other output",
            },
        ],
    )
    assert message.output_for_call("read") is None


def test_raw_header_keeps_xml_args_thinking_and_body_without_metadata_cards():
    output = (
        "<header><name>origin</name><id>cached</id><args><url>https://example.com</url></args>"
        "<thinking>Recorded thinking</thinking></header>\n"
        '{"answer":42}'
    )
    rendered = format_json_to_highlighted_html({"content": output})
    readable = html.unescape(rendered)
    assert "<header>\n  <name>origin</name>" in readable
    assert "  <args>\n    <url>https://example.com</url>\n  </args>" in readable
    assert "<thinking>Recorded thinking</thinking>" in readable
    assert '</header>\n{\n  "answer": 42\n}' in readable
    assert "output-header" not in rendered and "output-thinking" not in rendered
    assert "output-header" in format_output_html(output)


@pytest.mark.parametrize(
    "text",
    [
        "<header><name>incomplete",
        "<header><name>broken</header>\nUnchanged body",
    ],
)
def test_raw_streaming_or_malformed_xml_header_is_preserved(text):
    assert format_raw_output_text(text) == text
