"""Browser regressions for persistence failures and multiple open pages."""

from playwright.async_api import async_playwright, expect

from tests.browser_support import (
    BrowserTestServer,
    get_edge_executable,
    open_editor,
    send_command,
    wait_turn_completion,
)


async def test_failed_send_keeps_draft_and_attachment_until_retry(tmp_path):
    with BrowserTestServer(
        tmp_path / "state", module="tests.run_message_edit_agent"
    ) as url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                page = await browser.new_page()
                await page.goto(url, wait_until="networkidle")
                await page.get_by_role(
                    "button", name="New Quick Chat", exact=True
                ).click()
                await page.locator(".chat-navigation-overlay").wait_for(state="hidden")
                await page.locator(".exmekh-file-picker").set_input_files(
                    {"name": "notes.txt", "mimeType": "text/plain", "buffer": b"data"}
                )
                chips = page.locator(".exmekh-attachment-chip")
                await expect(chips).to_have_count(1)
                textarea = page.locator(".chat-input-textarea textarea")
                await textarea.fill("Use the attachment")
                assert (await page.request.post(url + "/test/fail-chat-save/user")).ok
                await textarea.press("Enter")
                await expect(
                    page.get_by_text("Unable to save message", exact=True)
                ).to_be_visible()
                await expect(textarea).to_have_value("Use the attachment")
                await expect(chips).to_have_count(1)
                await expect(page.locator(".msg-user")).to_have_count(0)
                data = await (await page.request.get(url + "/test/state")).json()
                assert data["session"]["messages"] == data["calls"] == []

                assert (await page.request.post(url + "/test/fail-chat-save/off")).ok
                await textarea.press("Enter")
                await expect(page.locator(".msg-assistant")).to_contain_text(
                    "Reply: Use the attachment"
                )
                await expect(textarea).to_have_value("")
                await expect(chips).to_have_count(0)
                await page.reload(wait_until="networkidle")
                await expect(page.locator(".msg-user")).to_have_count(1)
                data = await (await page.request.get(url + "/test/state")).json()
                assert len(data["session"]["messages"]) == 2
                assert len(data["session"]["messages"][0]["attachment_paths"]) == 1

                # Failure at the new-chat entry point preserves the current chat.
                path = page.url
                assert (await page.request.post(url + "/test/fail-chat-save/empty")).ok
                await page.get_by_role(
                    "button", name="New Quick Chat", exact=True
                ).click()
                await expect(
                    page.get_by_text("Could not save the new conversation.", exact=True)
                ).to_be_visible()
                await expect(page).to_have_url(path)
                await expect(page.locator(".msg-user")).to_have_count(1)
            finally:
                await browser.close()


async def test_other_tab_can_retry_failed_answer_before_dispatching_queue(tmp_path):
    with BrowserTestServer(
        tmp_path / "state", module="tests.run_message_edit_agent"
    ) as url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                writer = await browser.new_page()
                await writer.goto(url, wait_until="networkidle")
                await writer.get_by_role(
                    "button", name="New Quick Chat", exact=True
                ).click()
                await writer.locator(".chat-navigation-overlay").wait_for(
                    state="hidden"
                )
                await send_command(writer, "Slow original")
                await expect(writer.locator(".chat-message-streaming")).to_contain_text(
                    "Reply: Slow original"
                )
                observer = await browser.new_page()
                await observer.goto(writer.url, wait_until="networkidle")
                await send_command(observer, "Queued follow-up")
                assert (
                    await writer.request.post(url + "/test/fail-chat-save/assistant")
                ).ok
                assert (await writer.request.post(url + "/test/release-inference")).ok
                retry = observer.get_by_role("button", name="Retry saving response")
                await expect(retry).to_be_visible()
                data = await (await observer.request.get(url + "/test/state")).json()
                assert [item["prompt"] for item in data["calls"]] == ["Slow original"]
                assert [item["role"] for item in data["session"]["messages"]] == [
                    "user"
                ]
                assert [
                    item["text"] for item in data["session"]["queued_messages"]
                ] == ["Queued follow-up"]

                await writer.close()
                assert (
                    await observer.request.post(url + "/test/fail-chat-save/off")
                ).ok
                await retry.click()
                await expect(observer.locator(".msg-assistant").last).to_contain_text(
                    "Reply: Queued follow-up"
                )
                await wait_turn_completion(observer)
                data = await (await observer.request.get(url + "/test/state")).json()
                assert len(data["session"]["messages"]) == 4
                assert data["session"]["queued_messages"] == []
                assert "Reply: Slow original" in data["calls"][-1]["history"]
            finally:
                await browser.close()


async def test_observer_renders_fast_turn_between_polls(tmp_path):
    with BrowserTestServer(
        tmp_path / "state",
        module="tests.run_message_edit_agent",
        environment={"EXMEKH_AGENT_TEST_TURN_SYNC": "8"},
    ) as url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                writer = await browser.new_page()
                await writer.goto(url, wait_until="networkidle")
                observer = await browser.new_page()
                await observer.goto(writer.url, wait_until="networkidle")
                await send_command(writer, "Fast answer")
                await expect(writer.locator(".msg-assistant")).to_contain_text(
                    "Reply: Fast answer"
                )
                await expect(observer.locator(".msg-assistant")).to_contain_text(
                    "Reply: Fast answer", timeout=12000
                )
            finally:
                await browser.close()


async def test_editor_keeps_attachment_like_code_and_blank_lines(tmp_path):
    with BrowserTestServer(
        tmp_path / "state", module="tests.run_message_edit_agent"
    ) as url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                page = await browser.new_page()
                await page.goto(url, wait_until="networkidle")
                text = '```xml\n<user_input_file path="tmp/example.md">Example</user_input_file>\n\n\n\n<other/>\n```'
                await send_command(page, text, published_text="Example")
                await wait_turn_completion(page)
                await page.reload(wait_until="networkidle")
                dialog = await open_editor(page)
                await expect(dialog.get_by_label("Message", exact=True)).to_have_value(
                    text
                )
                await expect(
                    dialog.get_by_text("example.md", exact=True)
                ).to_have_count(0)
            finally:
                await browser.close()


async def test_preferences_load_high_and_project_rejects_empty_or_existing_folder(
    tmp_path,
):
    folder = tmp_path / "Project"
    folder.mkdir()
    with BrowserTestServer(
        tmp_path / "state",
        module="tests.run_message_edit_agent",
        environment={"EXMEKH_AGENT_TEST_REASONING": "high"},
    ) as url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                page = await browser.new_page()
                await page.goto(
                    url + "/settings/conversations", wait_until="networkidle"
                )
                await expect(page.get_by_text("High", exact=True)).to_be_visible()
                await page.get_by_role("link", name="Back to chat").click()
                new_project = page.get_by_role("button", name="New project", exact=True)
                await new_project.click()
                field = page.get_by_label("Project folder", exact=True)
                create = page.get_by_role("button", name="Create project", exact=True)
                await field.fill("")
                await create.click()
                await expect(
                    page.get_by_text("Select an existing project folder", exact=False)
                ).to_be_visible()
                await expect(field).to_be_visible()
                await field.fill(str(folder))
                await create.click()
                row = page.locator(".sidebar-project").filter(has_text="Project")
                await expect(row).to_have_count(1)
                await new_project.click()
                await field.fill(str(folder))
                await create.click()
                await expect(
                    page.get_by_text("A project already uses this folder", exact=False)
                ).to_be_visible()
                await expect(row).to_have_count(1)
            finally:
                await browser.close()
