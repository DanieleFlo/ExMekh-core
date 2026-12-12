"""Offline Playwright E2E tests for flicker-free sub-agent streaming, skills, and outputs."""

from __future__ import annotations

import re

from playwright.async_api import async_playwright, expect

from tests.browser_support import (
    BrowserTestServer,
    get_edge_executable,
    send_command,
    wait_turn_completion,
)


async def test_sub_agent_streaming_zero_flicker_skills_outputs_and_child_view(
    tmp_path,
) -> None:
    with BrowserTestServer(
        tmp_path / "state",
        module="tests.run_sub_agent_streaming_mock_agent",
    ) as url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable(), headless=True
            )
            try:
                page = await browser.new_page(viewport={"width": 1360, "height": 900})
                errors: list[str] = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                await page.goto(url, wait_until="networkidle")

                # Turn 1: Root generates an image, then delegates to coding-agent.
                await send_command(page, "Generate image and create greeting.txt")

                parent_image = page.locator(".msg-assistant .exmekh-image-thumbnail")
                await expect(parent_image).to_have_count(1, timeout=15000)

                sub_body = page.locator(".sub-agent-activity")
                await expect(
                    sub_body.get_by_text("Prefill 25% 125.0 tok/s", exact=False)
                ).to_be_visible(timeout=15000)
                await expect(
                    page.get_by_text("Prefill 25% 125.0 tok/s", exact=False)
                ).to_have_count(1)
                live_reasoning = sub_body.locator(".live-reasoning")
                await expect(live_reasoning).to_contain_text(
                    "Planning file creation.", timeout=15000
                )

                # Plant DOM identity markers on parent image and sub-agent live reasoning.
                await parent_image.first.evaluate(
                    "node => node.dataset.imageMarker = 'preserved'"
                )
                await live_reasoning.first.evaluate(
                    "node => node.dataset.reasoningMarker = 'preserved'"
                )

                # Stream multiple sub-agent reasoning chunks + timer ticks and verify ZERO DOM rebuild.
                await page.request.post(url + "/test/release/reasoning_1")
                await expect(live_reasoning).to_contain_text(
                    "Ready to open skill.", timeout=15000
                )
                await expect(
                    sub_body.get_by_text("Reasoning 42.0 tok/s", exact=False)
                ).to_be_visible()
                await page.wait_for_timeout(1200)
                assert (
                    await page.locator("[data-image-marker='preserved']").count() == 1
                )
                assert (
                    await page.locator("[data-reasoning-marker='preserved']").count()
                    == 1
                )

                await page.request.post(url + "/test/release/tool_arguments")
                await expect(
                    sub_body.get_by_text("Tool arguments 20.0 tok/s", exact=False)
                ).to_be_visible()
                await expect(live_reasoning).to_have_count(0)

                # Sub-agent enters file-processing skill: verify skill recognition + live reasoning.
                await page.request.post(url + "/test/release/open_skill")
                await expect(
                    sub_body.get_by_text("Starting tool…", exact=False)
                ).to_have_count(0)
                active_skill = sub_body.locator(".skill-container-active")
                await expect(active_skill).to_have_count(1, timeout=15000)
                await expect(active_skill).to_contain_text("file-processing")
                skill_live_reasoning = active_skill.locator(".live-reasoning")
                await expect(skill_live_reasoning).to_contain_text(
                    "Inside file-processing skill.", timeout=15000
                )
                await skill_live_reasoning.first.evaluate(
                    "node => node.dataset.skillReasoningMarker = 'preserved'"
                )
                await page.request.post(url + "/test/release/skill_reasoning")

                # Sub-agent executes new-file inside file-processing and pauses before exit_agent.
                await expect(active_skill).to_contain_text(
                    "File created, ready to close skill.", timeout=15000
                )
                # Parent image DOM node MUST remain identical across skill open & tool calls!
                assert (
                    await page.locator("[data-image-marker='preserved']").count() == 1
                )

                # Verify live tool output is inspectable while sub-agent is still running!
                live_new_file = active_skill.locator(".tool-event-card").filter(
                    has_text="Tool: new-file"
                )
                await expect(live_new_file).to_have_count(1, timeout=15000)
                await live_new_file.first.click()
                live_output = active_skill.locator(".tool-output-panel").filter(
                    has_text="greeting.txt"
                )
                await expect(live_output.first).to_be_visible(timeout=10000)

                # The child output is available while the root prepares its next reply.
                await page.request.post(url + "/test/release/skill_exit")
                await expect(
                    page.get_by_text("Preparing context…", exact=False)
                ).to_be_visible(timeout=15000)
                await expect(sub_body).to_be_hidden()
                result = page.locator(".sub-agent-container > .skill-result").first
                await result.get_by_text("Sub-agent output", exact=True).click()
                await expect(result.locator(".output-text")).to_contain_text(
                    "Sub-agent finished greeting.txt."
                )
                await expect(sub_body).to_be_hidden()
                await page.request.post(url + "/test/release/root_resume")
                await wait_turn_completion(page)
                await expect(page.locator(".msg-assistant").last).to_contain_text(
                    "All done with image and sub-agent.", timeout=15000
                )

                # Verify completed sub-agent card structure, skill node, and tool outputs.
                async def verify_turn1_persisted_view() -> None:
                    await expect(
                        page.locator(".msg-assistant .exmekh-image-thumbnail")
                    ).to_have_count(1, timeout=15000)
                    card = page.locator(".sub-agent-container").first
                    await card.locator(".sub-agent-header").click()
                    body = card.locator(".sub-agent-activity")
                    await expect(body).to_be_visible(timeout=10000)

                    opening_tool = body.locator(".tool-event-card").filter(
                        has_text="Tool: file-processing"
                    )
                    await expect(opening_tool).to_have_count(1)
                    await expect(opening_tool).to_be_hidden()
                    await expect(
                        body.locator("> div > .tool-event-card").filter(
                            has_text="Tool: exit_agent"
                        )
                    ).to_have_count(0)

                    # Root-level inspect-file tool output works after completion & reload.
                    inspect_card = body.locator(".tool-event-card").filter(
                        has_text="Tool: inspect-file"
                    )
                    await expect(inspect_card).to_have_count(1, timeout=10000)
                    await inspect_card.click()
                    await expect(
                        body.locator(".tool-output-panel")
                        .filter(has_text="<name>inspect-file</name>")
                        .filter(has_text="greeting.txt")
                        .first
                    ).to_be_visible(timeout=10000)

                    # Nested file-processing skill node expands to reveal new-file & skill output.
                    skill_card = body.locator(".skill-container").filter(
                        has_text="Skill: file-processing"
                    )
                    await expect(skill_card).to_have_count(1, timeout=10000)
                    await expect(skill_card).to_contain_text("token")
                    await skill_card.get_by_role(
                        "button", name="Show skill file-processing"
                    ).click()
                    await expect(opening_tool).to_be_visible()
                    await opening_tool.click()
                    await expect(
                        opening_tool.locator("+ div .tool-output-panel .output-text")
                    ).to_be_visible()
                    new_file_card = skill_card.locator(".tool-event-card").filter(
                        has_text="Tool: new-file"
                    )
                    await expect(new_file_card).to_have_count(1, timeout=10000)
                    if await new_file_card.get_attribute("aria-expanded") == "false":
                        await new_file_card.click()
                    new_file_output = new_file_card.locator("+ div .tool-output-panel")
                    await expect(new_file_output).to_be_visible(timeout=10000)
                    await expect(new_file_output).to_contain_text("<name>new-file</name>")
                    await expect(new_file_output).to_contain_text("greeting.txt")

                    skill_output_toggle = skill_card.locator(".q-expansion-item").filter(
                        has_text="Skill output"
                    )
                    await skill_output_toggle.first.click()
                    await expect(skill_card).to_contain_text(
                        "Created greeting.txt cleanly", timeout=10000
                    )

                await verify_turn1_persisted_view()

                # Reload page and verify everything persists identically.
                await page.reload(wait_until="networkidle")
                await verify_turn1_persisted_view()

                # Turn 2: Verify dedicated child_chat_container streams with ZERO flicker!
                await send_command(page, "Run follow-up sub-agent turn")
                child_sidebar_item = page.locator(".sub-agent-card").first
                await expect(child_sidebar_item).to_be_visible(timeout=15000)
                await child_sidebar_item.click()

                # Wait until Turn 1's prior message AND Turn 2's active live reasoning are visible.
                child_messages = page.locator(".msg-assistant:visible")
                await expect(child_messages.first).to_contain_text(
                    "Sub-agent finished greeting.txt.", timeout=15000
                )
                await expect(
                    child_messages.last.get_by_text(
                        "Prefill 50% 250.0 tok/s", exact=False
                    )
                ).to_be_visible(timeout=15000)
                child_live_reasoning = page.locator(".live-reasoning:visible")
                await expect(child_live_reasoning).to_contain_text(
                    "Second turn chunk A", timeout=15000
                )

                # Plant DOM identity markers in the dedicated child conversation view.
                await child_messages.first.evaluate(
                    "node => node.dataset.priorTurnMarker = 'preserved'"
                )
                await child_live_reasoning.first.evaluate(
                    "node => node.dataset.childReasoningMarker = 'preserved'"
                )

                await page.request.post(url + "/test/release/turn2_reasoning")
                await expect(child_live_reasoning).to_contain_text(
                    "Second turn chunk A + chunk B + chunk C", timeout=15000
                )
                await page.wait_for_timeout(1200)
                assert (
                    await page.locator("[data-prior-turn-marker='preserved']").count()
                    == 1
                )
                assert (
                    await page.locator(
                        "[data-child-reasoning-marker='preserved']"
                    ).count()
                    == 1
                )

                await expect(
                    child_messages.last.get_by_text("Decode 60.0 tok/s", exact=False)
                ).to_be_visible()

                # Finish Turn 2 and inspect Raw History tab for the sub-agent's skill tree.
                await page.request.post(url + "/test/release/turn2_answer")
                await wait_turn_completion(page)
                await expect(child_messages.last).to_contain_text(
                    "Second child reply.", timeout=15000
                )
                await expect(
                    child_messages.last.get_by_text("Decode 60.0 tok/s", exact=False)
                ).to_have_count(0)

                await page.get_by_role("tab", name="Raw History", exact=True).click()
                await expect(page.locator("body")).to_contain_text(
                    "file-processing", timeout=10000
                )
                await expect(page.locator("body")).to_contain_text(
                    "Created greeting.txt cleanly", timeout=10000
                )
                assert not errors
            finally:
                await browser.close()


async def test_skill_exit_ui_stays_completed_when_return_request_fails(
    tmp_path,
) -> None:
    with BrowserTestServer(
        tmp_path / "state",
        module="tests.run_sub_agent_streaming_mock_agent",
        environment={"EXMEKH_AGENT_TEST_FAIL_AFTER_SKILL_EXIT": "1"},
    ) as url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable(), headless=True
            )
            try:
                page = await browser.new_page(viewport={"width": 1360, "height": 900})
                errors: list[str] = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                await page.goto(url, wait_until="networkidle")

                await send_command(page, "Generate image and enter deep-thinking")
                await wait_turn_completion(page)

                async def verify_post_failure_skill_ui() -> None:
                    await expect(
                        page.locator(".msg-assistant .exmekh-image-thumbnail")
                    ).to_have_count(1, timeout=15000)
                    await expect(page.locator(".msg-assistant").last).to_contain_text(
                        "Controlled skill-return rejection after exit_agent",
                        timeout=15000,
                    )

                    skill_card = page.locator(".skill-container").filter(
                        has_text="Skill: deep-thinking"
                    )
                    await expect(skill_card).to_have_count(1, timeout=10000)
                    # Closed skill must remain green/completed, never flipped to error.
                    header = skill_card.get_by_role(
                        "button", name="Show skill deep-thinking"
                    )
                    await expect(header).to_have_class(
                        re.compile(r"\bskill-header-completed\b"), timeout=5000
                    )
                    await expect(header).not_to_have_class(
                        re.compile(r"\bskill-header-error\b"), timeout=5000
                    )
                    await header.click()

                    opening_tool = skill_card.locator(".tool-event-card").filter(
                        has_text="Tool: deep-thinking"
                    )
                    await expect(opening_tool).to_have_count(1)
                    await opening_tool.click()
                    opening_output = opening_tool.locator("+ div .tool-output-panel")
                    await expect(opening_output.locator(".output-text")).to_contain_text(
                        "Check the next uncertain claim"
                    )
                    exit_card = skill_card.locator(".tool-event-card").filter(
                        has_text="Tool: exit_agent"
                    )
                    await expect(exit_card).to_have_count(1, timeout=10000)
                    await expect(exit_card).not_to_contain_text("error")

                    skill_output_toggle = skill_card.locator(".q-expansion-item").filter(
                        has_text="Skill output"
                    )
                    await skill_output_toggle.first.click()
                    await expect(skill_card).to_contain_text(
                        "Deep thinking summary ready", timeout=10000
                    )

                await verify_post_failure_skill_ui()
                await page.reload(wait_until="networkidle")
                await verify_post_failure_skill_ui()
                assert not errors
            finally:
                await browser.close()
