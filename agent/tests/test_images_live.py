import re
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from exmekh_lib.core.cache.output_file_workspace import OutputFileWorkspace
from exmekh_lib.core.file_inspection.reading import read_file
from exmekh_lib.core.history_compaction import HistoryCompactor
from exmekh_lib.core.models.assistant_message import (
    AssistantMessage,
    FunctionCall,
    ToolCall,
)
from exmekh_lib.core.models.client import Client
from exmekh_lib.core.models.client_request import ClientRequest
from exmekh_lib.core.models.history import MessageHistory
from exmekh_lib.core.models.provider_request import ProviderRequest
from exmekh_lib.core.models.reasoning_effort import ReasoningEffortLMX
from exmekh_lib.core.models.system_message import SystemMessage
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.models.user_message import UserMessage
from exmekh_lib.core.models.xml_header import XmlHeader
from exmekh_lib.providers.local import LocalProvider
from exmekh_lib.utils.xml import stringify_tool_result

from exmekh_agent.config import config
from exmekh_agent.exmekh_bridge.history.image_input import user_content
from exmekh_agent.exmekh_bridge.history.pasted_input import (
    create_staged_attachment_from_file,
    prepare_user_input,
)
from tests.compaction_probe import CompactionProbeProvider
from tests.image_samples import pdf_bytes, png_bytes


@pytest.mark.live
@pytest.mark.parametrize("api", ["chat_completions", "responses"])
@pytest.mark.parametrize("kind", ["images", "pdf"])
def test_live_ds4_reads_multiple_images_and_pdf_pages(
    tmp_path: Path, api: str, kind: str
):
    if kind == "pdf":
        attachments = [
            create_staged_attachment_from_file("colors.pdf", pdf_bytes(), tmp_path)
        ]
    else:
        attachments = [
            create_staged_attachment_from_file("red.png", png_bytes(), tmp_path),
            create_staged_attachment_from_file("blue.png", png_bytes("blue"), tmp_path),
        ]
    prepared = prepare_user_input(
        "Name the dominant color of the first image, then the second. "
        "Reply with only the two English color names in that order.",
        attachments=attachments,
        work_root=tmp_path,
        use_file_references=False,
    )
    provider = LocalProvider(
        model=config.default_model,
        base_url=config.base_url,
        api_key=config.api_key,
        api=api,
        reasoning_effort=ReasoningEffortLMX.OFF,
    )
    provider.client = provider.client.with_options(timeout=90, max_retries=0)
    client = Client(
        provider=provider,
        system_message=SystemMessage("Answer questions about the supplied images."),
    )
    limit = "max_output_tokens" if api == "responses" else "max_tokens"
    with provider.client:
        response = client.call(
            ClientRequest(
                UserMessage(user_content(prepared.prompt, prepared.image_urls)),
                extra={limit: 64, "temperature": 0},
            )
        )
        answer = response.get_message().lower()
        assert "red" in answer and "blue" in answer, answer
        assert answer.index("red") < answer.index("blue"), answer
        response = client.call(
            ClientRequest(
                UserMessage(
                    "Repeat just the two previous color names in the same order."
                ),
                extra={limit: 64, "temperature": 0},
            )
        )
        answer = response.get_message().lower()
        assert "red" in answer and "blue" in answer, answer
        assert answer.index("red") < answer.index("blue"), answer


@pytest.mark.live
@pytest.mark.parametrize("api", ["chat_completions", "responses"])
@pytest.mark.parametrize("choice", ["detailed_summary", "essential_context"])
def test_live_ds4_reads_compacted_tool_image(tmp_path: Path, api: str, choice: str):
    provider = LocalProvider(
        model=config.default_model,
        base_url=config.base_url,
        api_key=config.api_key,
        api=api,
        reasoning_effort=ReasoningEffortLMX.OFF,
    )
    provider.client = provider.client.with_options(timeout=90, max_retries=0)
    scorer = CompactionProbeProvider()
    scorer.decision = choice
    files = OutputFileWorkspace(
        lambda: provider.get_session().node("image-compaction"), tmp_path
    )
    photo = tmp_path / "workspace-photo.png"

    def read_exchange(call_id: str, path: str):
        result = read_file(tmp_path, path, 0, 0)
        return [
            AssistantMessage(
                None,
                tool_calls=[
                    ToolCall(
                        call_id,
                        FunctionCall(
                            "read-file",
                            {
                                "path": path,
                                "start_index": 0,
                                "end_index": 0,
                            },
                        ),
                    )
                ],
            ),
            ToolMessage(
                XmlHeader("Tool", "read-file", call_id).prepend_to(
                    stringify_tool_result(result)
                ),
                call_id,
                "read-file",
                attachments=result.attachments,
            ),
        ]

    limit = "max_output_tokens" if api == "responses" else "max_tokens"
    with provider.client:
        for index, color in enumerate(("red", "blue")):
            photo.write_bytes(png_bytes(color, size=(64, 64)))
            history = MessageHistory(
                [
                    SystemMessage(
                        "Answer questions based on the visible image. Reply with one English color name."
                    ),
                    UserMessage(
                        "Read the workspace photo and name its dominant color."
                    ),
                    *read_exchange(f"original-image-{index}", photo.name),
                ]
            )
            result = HistoryCompactor(scorer, files=files).compact(history)
            retained = result.history.get_history()
            compacted = retained[-1]
            assert photo.name in compacted.get_message()
            assert bool(compacted.get_attachments()) == (choice == "essential_context")
            if choice != "essential_context":
                body = ET.fromstring(
                    XmlHeader.parse_content(compacted.get_message()).body
                )
                path = body.findtext("outputs/item/image_paths/item")
                assert path and path != photo.name
                photo.write_bytes(png_bytes("green", size=(64, 64)))
                retained = [*retained, *read_exchange(f"reopened-image-{index}", path)]
            response = provider.call(
                ProviderRequest(
                    [
                        *retained,
                        UserMessage(
                            "Reply with only the dominant color of the visible image."
                        ),
                    ],
                    extra={limit: 64, "temperature": 0},
                    reasoning_effort_override="none",
                )
            )
            answer = response.get_message().lower()
            colors = set(re.findall(r"\b(red|blue)\b", answer))
            assert colors == {color}, (api, choice, color, answer)
