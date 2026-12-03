from __future__ import annotations

import asyncio
import base64
import json
import re
from io import BytesIO
from xml.etree import ElementTree as ET

import httpx
import pytest
from exmekh_lib.core.models.xml_header import XmlHeader
from PIL import Image
from playwright.async_api import async_playwright, expect

from tests.browser_support import (
    BrowserTestServer,
    get_edge_executable,
    send_command,
    start_mock_server,
    wait_turn_completion,
)
from tests.image_samples import png_bytes


@pytest.fixture(scope="module")
def compaction_server():
    yield from start_mock_server(0, "tests.run_compaction_agent")


@pytest.fixture
def progress_server():
    yield from start_mock_server(0, "tests.run_compaction_agent")


async def state(url):
    async with httpx.AsyncClient(trust_env=False) as client:
        response = await client.get(url + "/test/state")
        response.raise_for_status()
        return response.json()


@pytest.mark.parametrize("completion", ["resume", "stop"])
async def test_compaction_bar_is_in_response_and_survives_reload(
    progress_server, tmp_path, completion
):
    compaction_server = progress_server
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            page = await browser.new_page(viewport={"width": 1360, "height": 920})
            await page.goto(compaction_server, wait_until="networkidle")
            await page.get_by_role(
                "button", name="New project chat", exact=True
            ).first.click()
            await page.request.post(compaction_server + "/test/pause-compaction")
            await send_command(page, f"Show compaction progress ({completion})")
            progress = page.locator(".msg-assistant .compaction-progress")
            await expect(progress).to_be_visible()
            await expect(progress).to_contain_text("Evaluating outputs")
            await expect(progress.locator(".compaction-elapsed")).to_have_text(
                re.compile(r"Elapsed [1-9][0-9]*s")
            )
            await expect(progress.get_by_role("progressbar")).to_be_visible()
            progress_heading = progress.locator(".compaction-progress-heading")
            await expect(progress_heading).to_have_css(
                "border-left-color", "rgb(56, 189, 248)"
            )
            icon_offset = """row => {
                const icon = row.querySelector('.tool-event-main > .q-icon');
                return icon.getBoundingClientRect().x - row.getBoundingClientRect().x;
            }"""
            preceding_tool = page.locator(".msg-assistant .tool-event-card").first
            assert await progress_heading.evaluate(
                icon_offset
            ) == await preceding_tool.evaluate(icon_offset)
            order = page.locator(
                ".msg-assistant .tool-event-card, .msg-assistant .compaction-progress"
            )
            assert await order.evaluate_all(
                "nodes => nodes.map(node => node.matches('.compaction-progress') ? 'progress' : 'tool')"
            ) == ["tool", "progress"]
            await page.screenshot(
                path=str(tmp_path / "compaction-progress.png"), full_page=True
            )
            await page.reload(wait_until="networkidle")
            await expect(progress).to_be_visible()
            await page.set_viewport_size({"width": 390, "height": 844})
            close_menu = page.get_by_role(
                "button", name="Close projects menu", exact=True
            )
            await expect(close_menu).to_be_hidden()
            await expect(progress).to_be_visible()
            bounds = await progress.bounding_box()
            assert bounds["x"] >= 0 and bounds["x"] + bounds["width"] <= 390
            await page.screenshot(
                path=str(tmp_path / "compaction-progress-mobile.png"), full_page=True
            )
            if completion == "stop":
                await page.locator("button:has(i:has-text('stop'))").first.click()
            await page.request.post(compaction_server + "/test/resume-compaction")
            await wait_turn_completion(page)
            await expect(progress).to_have_count(0)
            if completion == "resume":
                await expect(page.locator(".msg-assistant").last).to_contain_text(
                    "COMPACTION_OK"
                )
                markers = page.locator(".msg-assistant .compaction-marker")
                await expect(
                    markers.first.locator(".compaction-marker-details")
                ).to_have_text(
                    re.compile(
                        r"Elapsed .+ · [1-9][0-9]* history blocks? · [0-9]+ summar(?:y|ies)"
                    )
                )
                order = page.locator(
                    ".msg-assistant .tool-event-card, .msg-assistant .compaction-marker, "
                    ".msg-assistant .parsed-response-content"
                )
                snapshot = await state(compaction_server)
                [batch] = snapshot["session"]["messages"][-1]["model_context"][
                    "compactions"
                ][0]["classification_batches"]
                [field] = batch["properties"].values()
                assert field["value"] == "one_sentence"
                assert "mock-tool" in field["description"]
                marker = markers.first
                panel = marker.locator("+ .compaction-output-panel")
                for reload in (False, True):
                    if reload:
                        await page.reload(wait_until="networkidle")
                    steps = await order.evaluate_all(
                        """nodes => nodes.map(node => {
                            if (node.matches('.tool-event-card')) return 'tool';
                            if (node.matches('.compaction-marker')) return 'compaction';
                            return 'text';
                        })"""
                    )
                    assert steps[:3] == ["tool", "compaction", "tool"]
                    assert steps[-1] == "text"
                    await expect(panel).to_be_hidden()
                    if reload:
                        await marker.press("Space")
                    else:
                        await marker.click()
                    await expect(marker).to_have_attribute("aria-expanded", "true")
                    await expect(panel).to_be_visible()
                    assert json.loads(
                        await panel.locator(".output-text").text_content()
                    ) == {"classifications": [batch]}
                    await expect(
                        panel.get_by_role("button", name="Copy output")
                    ).to_be_visible()
            else:
                assert (await state(compaction_server))["session"]["messages"][-1][
                    "error"
                ] == "cancelled"
        finally:
            await page.request.post(compaction_server + "/test/resume-compaction")
            await browser.close()


async def test_compaction_preserves_raw_graph_and_reload(compaction_server, tmp_path):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            page = await browser.new_page(viewport={"width": 1360, "height": 920})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            await page.goto(compaction_server, wait_until="networkidle")
            await page.get_by_role(
                "button", name="New project chat", exact=True
            ).first.click()
            await send_command(page, "First compaction")
            await wait_turn_completion(page)
            await expect(page.locator(".msg-assistant").last).to_contain_text(
                "COMPACTION_OK"
            )
            data = await state(compaction_server)
            assert data["compactions"] >= 2
            message = data["session"]["messages"][-1]
            assert "ORIGINAL_1" in str(message["raw_history"])
            assert "ORIGINAL_1" not in str(message["model_context"]["history"])
            await page.locator(".sub-tabs-bar .q-tab:has-text('Raw History')").click()
            await page.get_by_role("button", name="Expand all", exact=True).click()
            await expect(
                page.locator("code:visible").filter(has_text="ORIGINAL_1").first
            ).to_be_visible()
            await page.screenshot(
                path=str(tmp_path / "raw-archive.png"), full_page=True
            )
            view_switch = page.get_by_role(
                "switch", name="Show current model context", exact=True
            )
            await view_switch.click()
            await expect(view_switch).to_have_attribute("aria-checked", "true")
            await expect(
                page.locator("code:visible").filter(has_text="ORIGINAL_1")
            ).to_have_count(0)
            await page.get_by_role("button", name="Expand all", exact=True).click()
            await expect(
                page.locator("code:visible").filter(has_text="compact_history").first
            ).to_be_visible()
            await page.screenshot(
                path=str(tmp_path / "raw-context.png"), full_page=True
            )
            await page.set_viewport_size({"width": 390, "height": 844})
            close_menu = page.get_by_role(
                "button", name="Close projects menu", exact=True
            )
            # The responsive drawer closes itself after the viewport changes.
            await expect(close_menu).to_be_hidden()
            await view_switch.click()
            await expect(view_switch).to_have_attribute("aria-checked", "false")
            await expect(
                page.locator("code:visible").filter(has_text="ORIGINAL_1").first
            ).to_be_visible()
            switch_bounds = await page.locator(
                ".raw-history-context-switch:visible"
            ).bounding_box()
            assert (
                switch_bounds["x"] >= 0
                and switch_bounds["x"] + switch_bounds["width"] <= 390
            )
            await view_switch.focus()
            await page.keyboard.press("Space")
            await expect(view_switch).to_have_attribute("aria-checked", "true")
            await page.screenshot(
                path=str(tmp_path / "raw-context-mobile.png"), full_page=True
            )
            await page.set_viewport_size({"width": 1360, "height": 920})
            await page.locator(".sub-tabs-bar .q-tab:has-text('Graph')").click()
            await expect(page.get_by_text("Graph View", exact=True)).to_be_visible()
            compaction_points = page.locator("button[data-kind='compaction']")
            expected_points = len(message["model_context"]["compactions"])
            assert expected_points > 0
            await expect(compaction_points).to_have_count(expected_points)
            await compaction_points.first.click()
            await expect(page.locator(".graph-bottom-menu-open")).to_contain_text(
                "History compaction"
            )
            await page.screenshot(path=str(tmp_path / "graph.png"), full_page=True)
            assert "ORIGINAL_1" in str(data["graph"])
            await page.reload(wait_until="networkidle")
            await send_command(page, "Continue after reload")
            await wait_turn_completion(page)
            data = await state(compaction_server)
            assert "ORIGINAL_1" in str(data["graph"])
            assert "ORIGINAL_1" not in str(data["calls"][-4:])
            await page.locator(".sub-tabs-bar .q-tab:has-text('Graph')").click()
            total_operations = sum(
                len(item["model_context"]["compactions"])
                for item in data["session"]["messages"]
                if item.get("model_context")
            )
            await expect(compaction_points).to_have_count(total_operations)
            assert not errors
        finally:
            await browser.close()


async def test_global_threshold_validation_and_save(compaction_server):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            page = await browser.new_page()
            await page.goto(compaction_server, wait_until="networkidle")
            await page.locator("button:has(i:has-text('tune'))").first.click()
            await page.get_by_role("link", name="Client", exact=True).click()
            threshold = page.get_by_label("Automatic compaction (%)", exact=True)
            await expect(threshold).to_have_value("80")
            await threshold.fill("100")
            await page.get_by_role(
                "button", name="Save preferences", exact=True
            ).click()
            await expect(
                page.get_by_text(
                    "Enter a whole-number compaction threshold from 1 to 99.",
                    exact=True,
                )
            ).to_be_visible()
            await expect(threshold).to_have_value("100")
            assert (await state(compaction_server))["threshold"] == 80
            await threshold.fill("65")
            await page.get_by_role(
                "button", name="Save preferences", exact=True
            ).click()
            await expect(
                page.get_by_text("Preferences saved.", exact=True)
            ).to_be_visible()
            assert (await state(compaction_server))["threshold"] == 65
            await page.reload(wait_until="networkidle")
            await expect(
                page.get_by_label("Automatic compaction (%)", exact=True)
            ).to_have_value("65")
        finally:
            await browser.close()


async def test_failed_compaction_is_visible_and_can_be_retried(
    compaction_server, tmp_path
):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        page = await browser.new_page()
        try:
            await page.goto(compaction_server, wait_until="networkidle")
            await page.get_by_role(
                "button", name="New project chat", exact=True
            ).first.click()
            await page.request.post(compaction_server + "/test/summary-error/true")
            before = await state(compaction_server)
            await send_command(page, "Fail compaction")
            await wait_turn_completion(page)
            await expect(
                page.get_by_text(
                    "Automatic history compaction failed", exact=False
                ).first
            ).to_be_visible()
            failed = await state(compaction_server)
            assert len(failed["calls"]) == len(before["calls"]) + 1
            assert failed["session"]["messages"][-1]["error"].startswith(
                "Automatic history compaction failed"
            )
            await expect(page.locator(".compaction-progress")).to_have_count(0)
            await expect(
                page.get_by_text("Mock compaction unavailable", exact=False).first
            ).to_be_visible()
            assert "ORIGINAL_" in str(failed["session"]["messages"][-1]["raw_history"])
            assert "ORIGINAL_" in str(failed["graph"])
            await page.screenshot(
                path=str(tmp_path / "compaction-error.png"), full_page=True
            )
            await page.request.post(compaction_server + "/test/summary-error/false")
            await page.reload(wait_until="networkidle")
            await send_command(page, "Retry compaction")
            await wait_turn_completion(page)
            await expect(page.locator(".msg-assistant").last).to_contain_text(
                "COMPACTION_OK"
            )
            resumed = await state(compaction_server)
            assert resumed["session"]["messages"][-1]["model_context"] is not None
            assert "ORIGINAL_" in str(resumed["graph"])
        finally:
            await page.request.post(compaction_server + "/test/summary-error/false")
            await browser.close()


async def test_switch_during_compaction_and_reconnected_stream(compaction_server):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            page = await browser.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            await page.goto(compaction_server, wait_until="networkidle")
            await page.get_by_role(
                "button", name="New project chat", exact=True
            ).first.click()
            await page.request.post(compaction_server + "/test/pause-compaction")
            await send_command(page, "Paused compaction")

            async def wait_for_summary():
                while not (await state(compaction_server))["compaction_waiting"]:
                    await asyncio.sleep(0.05)

            await asyncio.wait_for(wait_for_summary(), 5)
            await page.locator(".sub-tabs-bar .q-tab:has-text('Raw History')").click()
            switch = page.get_by_role("switch", name="Show current model context")
            await switch.click()
            await expect(switch).to_have_attribute("aria-checked", "true")
            await page.reload(wait_until="networkidle")
            await page.locator(".sub-tabs-bar .q-tab:has-text('Raw History')").click()
            await page.request.post(compaction_server + "/test/resume-compaction")
            await wait_turn_completion(page)

            async def wait_for_reconnected_context():
                while True:
                    message = (await state(compaction_server))["session"]["messages"][
                        -1
                    ]
                    if not message["is_streaming"] and message["model_context"]:
                        return message
                    await asyncio.sleep(0.05)

            message = await asyncio.wait_for(wait_for_reconnected_context(), 5)
            assert "ORIGINAL_" in str(message["raw_history"])
            assert "ORIGINAL_" not in str(message["model_context"]["history"])
            await expect(
                page.locator("code:visible")
                .filter(has_text=re.compile(r"ORIGINAL_\d+"))
                .first
            ).to_be_visible()
            switch = page.get_by_role("switch", name="Show current model context")
            await switch.click()
            await expect(switch).to_have_attribute("aria-checked", "true")
            await expect(
                page.locator("code:visible").filter(
                    has_text=re.compile(r"ORIGINAL_\d+")
                )
            ).to_have_count(0)
            assert not errors
        finally:
            await page.request.post(compaction_server + "/test/resume-compaction")
            await browser.close()


def image_signatures(urls):
    signatures = []
    for url in urls:
        with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
            signatures.append((image.size, image.convert("RGB").getpixel((0, 0))))
    return signatures


@pytest.fixture
def image_compaction_server(tmp_path):
    with BrowserTestServer(
        tmp_path,
        module="tests.run_compaction_agent",
        environment={"EXMEKH_AGENT_TEST_COMPACTION_IMAGES": "1"},
    ) as url:
        yield url


@pytest.mark.parametrize(
    ("choice", "reopen"),
    [
        ("detailed_summary", "path"),
        ("detailed_summary", "cache"),
        ("essential_context", "inline"),
    ],
)
async def test_image_compaction_and_replay_reach_both_provider_protocols(
    image_compaction_server, choice, reopen
):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            page = await browser.new_page(viewport={"width": 1360, "height": 920})
            await page.goto(image_compaction_server, wait_until="networkidle")
            await page.get_by_role(
                "button", name="New project chat", exact=True
            ).first.click()
            assert (
                await page.request.post(
                    image_compaction_server + f"/test/prepare-image-compaction/{choice}"
                )
            ).ok
            await page.locator(".exmekh-file-picker").set_input_files(
                {
                    "name": "protected.png",
                    "mimeType": "image/png",
                    "buffer": png_bytes("blue", size=(8, 16)),
                }
            )
            await expect(page.locator(".exmekh-attachment-chip")).to_have_count(1)
            await send_command(
                page, "Keep my attached input, and inspect the workspace image"
            )
            await wait_turn_completion(page)
            await expect(page.locator(".msg-assistant").last).to_contain_text(
                "Image compaction finished"
            )
            data = await state(image_compaction_server)
            saved = data["session"]["messages"][-1]
            compacted = next(
                item
                for item in saved["model_context"]["history"]
                if item["role"] == "tool" and "compact_history" in item["content"]
            )
            assert "compaction-photo.png" in compacted["content"]
            assert bool(compacted.get("attachments")) is (choice == "essential_context")
            body = ET.fromstring(XmlHeader.parse_content(compacted["content"]).body)
            path = body.findtext("outputs/item/image_paths/item")
            assert path
            if reopen == "path":
                assert path != "compaction-photo.png"
            original = next(
                item
                for item in saved["raw_history"]
                if item.get("tool_call_id") == "read-initial-image"
            )
            assert original.get("attachments")
            output_id = XmlHeader.parse_content(original["content"]).field("id")
            wire_url = image_compaction_server + "/test/image-compaction-requests"
            wire = await (await page.request.get(wire_url)).json()
            protected = [((8, 16), (0, 0, 255))]
            both = [*protected, ((16, 8), (255, 0, 0))]
            for protocol in ("responses", "chat_completions"):
                assert image_signatures(wire[-1][protocol]) == (
                    both if choice == "essential_context" else protected
                )

            await page.reload(wait_until="networkidle")
            assert (
                await page.request.post(
                    image_compaction_server
                    + f"/test/follow-up-image-compaction/{reopen}",
                    params={"output_id": output_id, "path": path},
                )
            ).ok
            await send_command(page, "Check the workspace image again")
            await wait_turn_completion(page)
            await expect(page.locator(".msg-assistant").last).to_contain_text(
                "Image follow-up finished"
            )
            replay = (await (await page.request.get(wire_url)).json())[len(wire) :]
            assert len(replay) == (1 if reopen == "inline" else 2)
            for protocol in ("responses", "chat_completions"):
                assert image_signatures(replay[0][protocol]) == (
                    both if choice == "essential_context" else protected
                )
                assert image_signatures(replay[-1][protocol]) == both
        finally:
            await browser.close()


async def test_summarized_tool_original_can_be_read_by_path_after_reload(
    image_compaction_server,
):
    server = image_compaction_server
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            page = await browser.new_page(viewport={"width": 1360, "height": 920})
            await page.goto(server, wait_until="networkidle")
            await page.get_by_role(
                "button", name="New project chat", exact=True
            ).first.click()
            assert (
                await page.request.post(server + "/test/prepare-text-compaction")
            ).ok
            await send_command(page, "Verify the checkpoint")
            await wait_turn_completion(page)
            await expect(page.locator(".msg-assistant").last).to_contain_text(
                "Text compaction finished"
            )
            saved = (await state(server))["session"]["messages"][-1]
            compacted = next(
                item
                for item in saved["model_context"]["history"]
                if item["role"] == "tool" and "compact_history" in item["content"]
            )
            root = ET.fromstring(XmlHeader.parse_content(compacted["content"]).body)
            assert root.findtext("outputs/item/decision") == "one_sentence"
            path = root.findtext("outputs/item/original_path")
            assert path and path.endswith(".txt")
            assert root.findtext("assistant_original_paths/item")
            assert "CHECKPOINT-REREAD-204" not in compacted["content"]

            await page.reload(wait_until="networkidle")
            assert (
                await page.request.post(
                    server + "/test/read-compacted-original", params={"path": path}
                )
            ).ok
            await send_command(page, "Read the original evidence")
            await wait_turn_completion(page)
            await expect(page.locator(".msg-assistant").last).to_contain_text(
                "Original text reread finished"
            )
            data = await state(server)
            reply = data["calls"][-1]
            assert any(
                message["role"] == "tool"
                and "CHECKPOINT-REREAD-204" in message["content"]
                for message in reply
            )
        finally:
            await browser.close()
