"""Cross-page draft, upload and message delivery regressions."""

from __future__ import annotations

import asyncio

import pytest
from playwright.async_api import async_playwright, expect

from exmekh_agent.state.session_manager import SessionManager
from exmekh_agent.ui.navigation.chat_routes import ChatRoutes
from tests.browser_support import (
    BrowserTestServer,
    get_edge_executable,
    send_command,
    wait_turn_completion,
)
from tests.image_samples import pdf_bytes, png_bytes


@pytest.fixture
async def project_page(tmp_path, request):
    storage = tmp_path / "state"
    sessions = SessionManager(storage / "chats")
    other = sessions.get_current_session()
    other.title = "Separate draft"
    sessions.save_session(other)
    folder = tmp_path / "Receiving"
    folder.mkdir()
    session = sessions.create_session("Delivery", sessions.create_project(folder).id)
    path = ChatRoutes(sessions).path_for(session)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            module = getattr(request, "param", "tests.run_images_agent")
            with BrowserTestServer(storage, module=module) as url:
                context = await browser.new_context()
                page = await context.new_page()
                await page.goto(url + path, wait_until="networkidle")
                yield page
        finally:
            await browser.close()


def delivery_files():
    return [
        {"name": "order.pdf", "mimeType": "application/pdf", "buffer": pdf_bytes()},
        {"name": "label.png", "mimeType": "image/png", "buffer": png_bytes()},
    ]


async def test_reload_unsent_pdf_and_image_then_send_once(project_page):
    page = project_page
    box = page.locator(".chat-input-textarea textarea")
    await box.fill("Match the delivery label to the order")
    await page.locator(".exmekh-file-picker").set_input_files(delivery_files())
    chips = page.locator(".exmekh-attachment-chip")
    await expect(chips).to_have_count(2)
    image_only = chips.get_by_text("Image model", exact=True)
    await image_only.click()
    for _ in range(2):
        await page.reload(wait_until="networkidle")
        await expect(box).to_have_value("Match the delivery label to the order")
        await expect(chips).to_have_count(2)
    await box.press("Enter")
    await expect(page.locator(".msg-assistant")).to_contain_text("Received 2 images")
    await wait_turn_completion(page)
    await page.reload(wait_until="networkidle")
    await expect(chips).to_have_count(0)
    await expect(box).to_have_value("")
    await expect(page.locator(".msg-user")).to_have_count(1)


async def test_submit_during_upload_and_switch_chats(project_page):
    page = project_page
    box = page.locator(".chat-input-textarea textarea")
    await box.fill("Count the pages and inspect the label")
    gate = asyncio.Event()

    async def delay_upload(route):
        await gate.wait()
        await route.continue_()

    await page.route("**/_exmekh/upload", delay_upload)
    async with page.expect_request("**/_exmekh/upload"):
        await page.locator(".exmekh-file-picker").set_input_files(delivery_files())
    try:
        await box.press("Enter")
        await page.locator(".sidebar-item").filter(has_text="Separate draft").click()
        await expect(box).to_have_value("")
        await box.fill("Independent notes")
    finally:
        gate.set()
    await page.go_back()
    await expect(page.locator(".exmekh-attachment-chip")).to_have_count(2)
    await expect(page.locator(".msg-user")).to_have_count(0)
    await expect(box).to_have_value("Count the pages and inspect the label")
    await box.press("Enter")
    await expect(page.locator(".msg-assistant")).to_contain_text("Received 3 images")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-user")).to_have_count(1)
    await page.locator(".sidebar-item").filter(has_text="Separate draft").click()
    await expect(box).to_have_value("Independent notes")
    await expect(page.locator(".exmekh-attachment-chip")).to_have_count(0)


async def test_sending_from_older_window_keeps_newer_draft(project_page):
    left = project_page
    right = await left.context.new_page()
    selector = ".chat-input-textarea textarea"
    await left.locator(selector).fill("Check this morning's shipment")
    await right.goto(left.url, wait_until="networkidle")
    await expect(right.locator(selector)).to_have_value("Check this morning's shipment")
    await right.locator(selector).fill("Tomorrow's separate delivery")
    await right.locator(selector).blur()
    await left.locator(selector).press("Enter")
    await expect(left.locator(".msg-assistant")).to_have_count(1)
    await wait_turn_completion(left)
    await right.reload(wait_until="networkidle")
    await expect(right.locator(selector)).to_have_value("Tomorrow's separate delivery")
    await expect(right.locator(".msg-user")).to_contain_text(
        "Check this morning's shipment"
    )


async def test_failed_second_upload_does_not_unlock_the_first(project_page):
    page = project_page
    gate = asyncio.Event()
    first = asyncio.Event()

    async def uploads(route):
        if first.is_set():
            await route.fulfill(status=400, json={"error": "Unsupported label"})
        else:
            first.set()
            await gate.wait()
            await route.continue_()

    await page.route("**/_exmekh/upload", uploads)
    picker = page.locator(".exmekh-file-picker")
    box = page.locator(".chat-input-textarea textarea")
    await box.fill("Count the order pages")
    try:
        await picker.set_input_files(delivery_files()[0])
        await asyncio.wait_for(first.wait(), timeout=5)
        await picker.set_input_files(delivery_files()[1])
        await expect(page.get_by_text("Unsupported label", exact=False)).to_be_visible()
        await box.press("Enter")
        await expect(
            page.get_by_text("Attachments are still loading", exact=False)
        ).to_be_visible()
    finally:
        gate.set()
    await expect(page.locator(".exmekh-attachment-chip")).to_have_count(1)
    await expect(box).to_have_value("Count the order pages")
    await page.locator("button:has(i:has-text('arrow_upward'))").first.click()
    await expect(page.locator(".msg-assistant")).to_contain_text("Received 2 images")
    await expect(page.locator(".msg-user")).to_have_count(1)


async def stage_large_order(page):
    await page.locator(".chat-input-textarea textarea").fill(
        "Check all labels against the quantities in the delivery note"
    )
    pdf, image = delivery_files()
    files = [dict(pdf, buffer=pdf_bytes(11))]
    files.extend(dict(image, name=f"label-{number}.png") for number in range(3))
    await page.locator(".exmekh-file-picker").set_input_files(files)
    tray = page.locator(".exmekh-attachments-bar")
    await expect(tray.locator(".exmekh-image-thumbnail")).to_have_count(13)
    return tray


async def test_multipage_order_and_labels_leave_room_for_the_composer(project_page):
    page = project_page
    await page.set_viewport_size({"width": 360, "height": 720})
    tray = await stage_large_order(page)
    for width, height in ((360, 720), (844, 390), (1360, 800)):
        await page.set_viewport_size({"width": width, "height": height})
        await expect(page.locator(".exmekh-chat-input-box")).to_be_in_viewport(ratio=1)
        await expect(page.locator(".chat-input-textarea textarea")).to_be_in_viewport(
            ratio=1
        )
        assert await tray.evaluate("el => el.scrollHeight > el.clientHeight")
        await tray.locator(".exmekh-attachment-chip").last.scroll_into_view_if_needed()
        await expect(tray.get_by_text("label-2.png")).to_be_in_viewport()


@pytest.mark.parametrize("project_page", ["tests.run_approval_agent"], indirect=True)
async def test_decision_stays_reachable_with_queue_and_unsent_files(project_page):
    page = project_page
    await send_command(page, "Run echo approval_probe")
    decline = page.get_by_role("button", name="Decline", exact=True)
    await expect(decline).to_be_visible(timeout=10000)
    await send_command(page, "Check returns too")
    tray = await stage_large_order(page)
    box = page.locator(".chat-input-textarea textarea")
    for width, height in ((360, 720), (667, 375), (320, 580), (568, 320), (844, 390)):
        await page.set_viewport_size({"width": width, "height": height})
        if width == 320:
            await expect(
                page.get_by_role("button", name="System settings")
            ).to_be_in_viewport(ratio=1)
            await expect(
                page.get_by_role("button", name="Open projects menu")
            ).to_be_in_viewport(ratio=1)
        await expect(decline).to_be_in_viewport(ratio=1)
        await expect(
            page.get_by_role("button", name="Approve", exact=True)
        ).to_be_in_viewport(ratio=1)
        await expect(page.locator(".exmekh-approval-command")).to_be_in_viewport(
            ratio=1
        )
        await expect(page.locator(".exmekh-queue-item")).to_be_in_viewport()
        await expect(box).to_be_in_viewport(ratio=1)
        if width == 360:
            # Rotating with an existing draft must reflow without another keystroke.
            assert await box.evaluate("el => el.scrollHeight <= el.clientHeight")
    await decline.click()
    await expect(page.locator(".msg-assistant")).to_have_count(2)
    await wait_turn_completion(page)
    await expect(tray.locator(".exmekh-attachment-chip")).to_have_count(4)
    await expect(page.locator(".chat-input-textarea textarea")).to_have_value(
        "Check all labels against the quantities in the delivery note"
    )
