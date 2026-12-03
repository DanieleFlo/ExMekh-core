"""Browser flows for Agent definitions and the safe temporary file inventory."""

import json
import os
from time import time

from playwright.async_api import async_playwright, expect

from exmekh_agent.exmekh_bridge.history.compaction import ModelContextCheckpoint
from exmekh_agent.exmekh_bridge.models import ChatMessage, SubAgentConversation
from exmekh_agent.state.session_manager import SessionManager
from tests.browser_support import BrowserTestServer, send_command, wait_turn_completion


async def test_client_bash_denylist_can_be_edited_and_cleared(tmp_path):
    with BrowserTestServer(tmp_path, module="tests.run_approval_agent") as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            page = await browser.new_page()
            try:
                await page.goto(f"{agent}/settings/conversations")
                entries = page.get_by_role("textbox", name="Blocked command fragments")
                save = page.get_by_role("button", name="Save Bash denylist")
                assert "--upload-file" in await entries.input_value()
                await entries.fill("approval_probe\nprivate.example")
                await expect(
                    page.get_by_role("status").filter(has_text="Unsaved changes")
                ).to_be_visible()
                await save.click()
                await expect(page.get_by_text("Bash denylist saved.")).to_be_visible()
                await page.reload()
                await expect(entries).to_have_value("approval_probe\nprivate.example")

                await page.goto(agent, wait_until="networkidle")
                await send_command(page, "Run the command")
                await expect(page.locator(".tool-approval-denied")).to_have_count(1)
                await wait_turn_completion(page)

                await page.goto(f"{agent}/settings/conversations")
                await entries.fill("")
                await save.click()
                await expect(page.get_by_text("Bash denylist saved.")).to_be_visible()
                await page.reload()
                await expect(entries).to_have_value("")
            finally:
                await browser.close()


async def test_saved_data_separates_chat_history_and_keeps_history_default(tmp_path):
    sessions = SessionManager(tmp_path / "chats")
    session = sessions.get_current_session()
    session.title = "Checkpoint example"
    session.sub_agent_conversations.append(SubAgentConversation(path="main/researcher"))
    sessions.add_message(
        session,
        ChatMessage(
            role="assistant",
            content="Saved answer",
            model_context=ModelContextCheckpoint(
                history=[{"role": "user", "content": "Retained context"}]
            ),
        ),
    )
    with BrowserTestServer(tmp_path, module="tests.run_projects_agent") as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            page = await browser.new_page()
            try:
                await page.goto(f"{agent}/settings/agent-files")
                await expect(
                    page.get_by_role("heading", name="Checkpoints", level=1)
                ).to_be_visible()
                groups = page.get_by_role("navigation", name="System settings groups")
                await expect(groups.locator('[aria-current="page"]')).to_have_text(
                    "Server"
                )
                await expect(
                    page.get_by_role("heading", name="Prompt and subagent definitions")
                ).to_have_count(0)
                await expect(
                    page.get_by_role("heading", name="Core checkpoints")
                ).to_be_visible()
                await expect(
                    page.get_by_role("switch", name="Reuse coding subagent history")
                ).to_have_count(0)
                await expect(page.get_by_text("Checkpoint example")).to_have_count(0)

                await page.get_by_role("link", name="Client").click()
                await expect(groups.locator('[aria-current="page"]')).to_have_text(
                    "Client"
                )
                history = page.get_by_role(
                    "switch", name="Reuse coding subagent history"
                )
                before = await history.get_attribute("aria-checked")
                await history.click()
                await expect(
                    page.get_by_role("status").filter(has_text="Unsaved changes")
                ).to_be_visible()
                await page.get_by_role("button", name="Save preferences").click()
                await expect(page.get_by_text("Preferences saved.")).to_be_visible()
                await page.reload()
                await expect(history).to_have_attribute(
                    "aria-checked", "false" if before == "true" else "true"
                )

                await page.get_by_role("link", name="Chat history", exact=True).click()
                await expect(groups.locator('[aria-current="page"]')).to_have_text(
                    "Client"
                )
                await expect(
                    page.get_by_role("heading", name="Chat history", level=1)
                ).to_be_visible()
                await expect(
                    page.get_by_text("Showing 1 of 1 conversations", exact=True)
                ).to_be_visible()
                row = page.locator(".core-file-row").filter(
                    has_text="Checkpoint example"
                )
                await expect(
                    row.get_by_text("Context snapshots 1", exact=False)
                ).to_be_visible()
                await expect(row.get_by_text("1 msg", exact=False)).to_be_visible()
                async with page.expect_download() as exported:
                    await row.get_by_role("button", name="Download JSON").click()
                download = await exported.value
                saved_data = json.loads((await download.path()).read_text())
                assert (
                    saved_data["messages"][0]["model_context"]["history"][0]["content"]
                    == "Retained context"
                )
                assert (
                    saved_data["sub_agent_conversations"][0]["path"]
                    == "main/researcher"
                )
                await page.get_by_role("link", name="Server", exact=True).click()
                await page.get_by_role("link", name="Checkpoints", exact=True).click()
                await expect(
                    page.get_by_role("heading", name="Core checkpoints")
                ).to_be_visible()
            finally:
                await browser.close()


async def test_temporary_files_identify_saved_and_queued_files_and_remove_only_unused(
    tmp_path,
):
    sessions = SessionManager(tmp_path / "chats")
    work = tmp_path / "demo"
    work.mkdir()
    project = sessions.create_project(work)
    chat = sessions.create_session(project_id=project.id)
    storage = sessions.temp_storage(chat)
    saved, saved_path = storage.write_file("saved.txt", b"saved")
    queued, queued_path = storage.write_file("queued.txt", b"queued")
    unused, _ = storage.write_file("unused.txt", b"unused")
    recent, _ = storage.write_file("recent.txt", b"recent")
    unknown = unused.with_name("keep-my-notes.txt")
    unknown.write_text("not tracked by Agent")
    for file in (saved, queued, unused, unknown):
        past = time() - 7200
        os.utime(file, (past, past))
    sessions.add_message(chat, ChatMessage(role="user", attachment_paths=[saved_path]))
    sessions.enqueue_message(
        chat, ChatMessage(role="user", attachment_paths=[queued_path])
    )

    with BrowserTestServer(tmp_path, module="tests.run_projects_agent") as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            page = await browser.new_page(viewport={"width": 390, "height": 844})
            try:
                await page.goto(f"{agent}/settings/storage")
                groups = page.get_by_role("navigation", name="System settings groups")
                await expect(groups.locator('[aria-current="page"]')).to_have_text(
                    "Client"
                )
                await expect(
                    page.get_by_role("link", name="Checkpoints")
                ).to_have_count(0)
                await page.get_by_label("Location", exact=True).click()
                await page.get_by_role("option", name="demo").click()
                for file, label in (
                    (saved, "Used in saved chat"),
                    (queued, "Queued for sending"),
                    (unused, "Unused"),
                    (recent, "Recently staged"),
                    (unknown, "Unrecognized file"),
                ):
                    row = page.locator(".core-file-row").filter(has_text=file.name)
                    await expect(row.get_by_text(label, exact=True)).to_be_visible()
                    if file != unused:
                        await expect(
                            row.get_by_role("button", name="Delete")
                        ).to_have_count(0)
                await page.get_by_label("Search file names").fill("unused")
                await expect(page.locator(".core-file-row")).to_have_count(1)
                await page.get_by_role(
                    "button", name=f"Delete {unused.name}", exact=True
                ).click()
                dialog = page.get_by_role("dialog")
                await expect(
                    dialog.get_by_text(unused.name, exact=False)
                ).to_be_visible()
                await dialog.get_by_role("button", name="Delete", exact=True).click()
                await expect(
                    page.get_by_text("No files match your filters.")
                ).to_be_visible()
                assert not unused.exists()
                assert all(file.exists() for file in (saved, queued, recent, unknown))
                assert await page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
            finally:
                await browser.close()
