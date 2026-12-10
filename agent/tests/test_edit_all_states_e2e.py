"""Comprehensive offline mock-tool E2E tests covering message editing from every state."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Generator
from urllib.parse import urlsplit

import httpx
import pytest
from playwright.async_api import Locator, Page, async_playwright, expect

from tests.browser_support import (
    BrowserTestServer,
    get_edge_executable,
    open_editor,
    send_command,
    wait_turn_completion,
)
from tests.image_samples import png_bytes


@pytest.fixture(scope="module")
def edit_states_server(tmp_path_factory: pytest.TempPathFactory) -> Generator[str]:
    with BrowserTestServer(
        tmp_path_factory.mktemp("edit-all-states"),
        module="tests.run_edit_states_mock_agent",
        environment={"EXMEKH_AGENT_TEST_TURN_SYNC": "0.1"},
    ) as url:
        yield url


@pytest.fixture
async def edit_page(edit_states_server: str) -> AsyncIterator[Page]:
    await post_test(edit_states_server, "/test/reset-gates")
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            page = await browser.new_page(viewport={"width": 1360, "height": 860})
            await page.goto(edit_states_server, wait_until="networkidle")
            yield page
        finally:
            await post_test(edit_states_server, "/test/gate/before_steer/open")
            await post_test(edit_states_server, "/test/gate/after_steer/open")
            await post_test(edit_states_server, "/test/gate/second_steer/open")
            await post_test(edit_states_server, "/test/gate/slow_root/open")
            await browser.close()


def _origin(url: str) -> str:
    parsed = urlsplit(url)
    return f"{parsed.scheme}://{parsed.netloc}"


async def get_state(url: str) -> dict:
    async with httpx.AsyncClient(trust_env=False) as client:
        return (await client.get(_origin(url) + "/test/state")).json()


async def post_test(url: str, path: str) -> dict:
    async with httpx.AsyncClient(trust_env=False) as client:
        resp = await client.post(_origin(url) + path)
        return resp.json()


async def wait_gate_entered(url: str, gate: str, timeout: float = 15.0) -> None:
    async with asyncio.timeout(timeout):
        while True:
            data = await get_state(url)
            if gate in data["entered_gates"]:
                return
            await asyncio.sleep(0.05)


async def wait_turn_idle(url: str, timeout: float = 15.0) -> dict:
    async with asyncio.timeout(timeout):
        while True:
            data = await get_state(url)
            if not data["is_running"]:
                return data
            await asyncio.sleep(0.05)


async def new_project_chat(page: Page, server: str) -> None:
    await post_test(server, "/test/reset-gates")
    await page.get_by_role("button", name="New project chat", exact=True).first.click()
    await expect(page.locator(".chat-message-user")).to_have_count(0)


async def submit_steering(page: Page, text: str) -> None:
    await send_command(page, text)
    row = page.locator(".exmekh-queue-item").filter(has_text=text).first
    await expect(row).to_be_visible(timeout=10000)
    await row.get_by_role("button", name="Steering").click()
    await expect(
        page.locator(".msg-user-steering").filter(has_text=text)
    ).to_be_visible(timeout=10000)


async def expand_skill(page: Page, skill_name: str) -> None:
    header = page.get_by_role("button", name=f"Show skill {skill_name}", exact=True)
    await expect(header).to_be_visible()
    if await header.get_attribute("aria-expanded") == "false":
        await header.click()
    await expect(header).to_have_attribute("aria-expanded", "true")


async def open_steering_editor(page: Page, text: str) -> Locator:
    bubble = (
        page.locator(".chat-message-user")
        .filter(has=page.locator(".msg-user-steering"))
        .filter(has_text=text)
        .first
    )
    await expect(bubble).to_be_visible(timeout=10000)
    await bubble.hover()
    await bubble.get_by_role("button", name="Edit message", exact=True).click()
    dialog = page.get_by_role("dialog")
    await expect(dialog).to_be_visible(timeout=10000)
    return dialog


async def save_editor(dialog: Locator, new_text: str) -> None:
    field = dialog.get_by_label("Message", exact=True)
    await field.fill(new_text)
    await dialog.get_by_role("button", name="Save & regenerate").click()
    await expect(dialog).not_to_be_visible(timeout=15000)


async def test_edit_completed_skill_steering_rewinds_in_skill_and_recovers_output(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page
    await new_project_chat(page, edit_states_server)

    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "OLD-SKILL-STEER")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: OLD-SKILL-STEER"
    )

    # Expand completed mock-skill and edit its steering message.
    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "OLD-SKILL-STEER")
    await save_editor(dialog, "EDITED-SKILL-STEER")
    await wait_turn_completion(page)

    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: EDITED-SKILL-STEER"
    )
    data = await wait_turn_idle(edit_states_server)
    msgs = data["session"]["messages"]
    # Single user message + single assistant turn (NO double root user bubble!).
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    asst = msgs[1]
    assert len(asst["skills"]) == 1
    assert asst["skills"][0]["status"] == "completed"
    # Pre-steering root tool AND pre-steering inner skill tool were preserved!
    root_tool_args = [
        e["arguments"].get("text")
        for e in asst["tool_events"]
        if e["tool_name"] == "mock-tool"
    ]
    assert "pre-root" in root_tool_args
    skill_tool_args = [
        e["arguments"].get("text")
        for e in asst["skills"][0]["tool_events"]
        if e["tool_name"] == "mock-sub-tool"
    ]
    assert "pre-steer-work" in skill_tool_args
    assert any("post-edit-EDITED-SKILL-STEER" in str(a) for a in skill_tool_args)
    assert not any("OLD-SKILL-STEER" in str(a) for a in skill_tool_args)
    assert [m["text"] for m in asst["steering_messages"]] == ["EDITED-SKILL-STEER"]

    # Reload browser and verify persisted UI + read_tool_output recovery!
    await page.reload(wait_until="networkidle")
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: EDITED-SKILL-STEER"
    )
    await send_command(page, "READ-STEERING-OUTPUT")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant").last).to_contain_text(
        "EDITED-SKILL-STEER"
    )


async def test_edit_nested_skill_steering_rewinds_at_depth_two_and_reloads(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page
    await new_project_chat(page, edit_states_server)

    await send_command(page, "SCENARIO-NESTED")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "OLD-NESTED-STEER")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final nested reply: OLD-NESTED-STEER"
    )

    await expand_skill(page, "mock-skill")
    await expand_skill(page, "nested-skill")
    dialog = await open_steering_editor(page, "OLD-NESTED-STEER")
    await save_editor(dialog, "EDITED-NESTED-STEER")
    await wait_turn_completion(page)

    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final nested reply: EDITED-NESTED-STEER"
    )
    data = await wait_turn_idle(edit_states_server)
    msgs = data["session"]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    outer = msgs[1]["skills"][0]
    inner = outer["sub_skills"][0]
    assert outer["status"] == "completed"
    assert inner["status"] == "completed"
    assert any(e["arguments"].get("text") == "outer-pre" for e in outer["tool_events"])
    assert any(e["arguments"].get("text") == "inner-pre" for e in inner["tool_events"])
    assert any(
        "inner-post-EDITED-NESTED-STEER" in str(e["arguments"].get("text"))
        for e in inner["tool_events"]
    )
    await page.reload(wait_until="networkidle")
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final nested reply: EDITED-NESTED-STEER"
    )


async def test_edit_live_skill_steering_dialog_survives_refresh_and_rewinds_in_skill(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page
    await new_project_chat(page, edit_states_server)

    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "LIVE-WAIT-STEER")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_gate_entered(edit_states_server, "after_steer")

    # Open Edit dialog while skill is LIVE and actively refreshing.
    dialog = await open_steering_editor(page, "LIVE-WAIT-STEER")
    await asyncio.sleep(0.4)
    # Bug #2 regression: dialog must remain mounted and visible across live updates!
    await expect(dialog).to_be_visible()

    await save_editor(dialog, "EDITED-FROM-LIVE")
    await wait_turn_completion(page)

    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: EDITED-FROM-LIVE"
    )
    data = await wait_turn_idle(edit_states_server)
    msgs = data["session"]["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    skill_tools = [
        e["arguments"].get("text")
        for e in msgs[1]["skills"][0]["tool_events"]
        if e["tool_name"] == "mock-sub-tool"
    ]
    assert "pre-steer-work" in skill_tools
    assert not any("after-live-steer" in str(t) for t in skill_tools)
    assert any("post-edit-EDITED-FROM-LIVE" in str(t) for t in skill_tools)


async def test_edit_pending_steering_survives_confirmation_and_save_while_pending(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page
    # Part A: Open dialog while steering is PENDING, let it confirm live, dialog survives!
    await new_project_chat(page, edit_states_server)
    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "LIVE-WAIT-PENDING")

    dialog = await open_steering_editor(page, "LIVE-WAIT-PENDING")
    # Release gate so pending steering confirms and live skill runs tool + refreshes!
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_gate_entered(edit_states_server, "after_steer")
    await asyncio.sleep(0.3)
    await expect(dialog).to_be_visible()
    await save_editor(dialog, "SAVED-AFTER-CONFIRM")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: SAVED-AFTER-CONFIRM"
    )

    # Part B: Save while steering is STILL PENDING (never confirmed before Save).
    await new_project_chat(page, edit_states_server)
    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "STILL-PENDING-STEER")

    dialog = await open_steering_editor(page, "STILL-PENDING-STEER")
    await save_editor(dialog, "EDITED-WHILE-PENDING")
    await wait_turn_completion(page)
    data = await wait_turn_idle(edit_states_server)
    assert any(
        "EDITED-WHILE-PENDING" in m["content"]
        for m in data["session"]["messages"]
        if m["role"] == "assistant"
    )


async def test_edit_stopped_and_errored_skill_turns_resume_inside_skill(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page

    # Part A: STOPPED (cancelled) turn mid-skill with confirmed steering.
    await new_project_chat(page, edit_states_server)
    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "LIVE-WAIT-STOP")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_gate_entered(edit_states_server, "after_steer")

    stop_btn = page.locator("button:has(i:has-text('stop'))").first
    await stop_btn.click()
    await wait_turn_completion(page)
    await expect(page.locator(".generation-stopped")).to_be_visible()

    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "LIVE-WAIT-STOP")
    await save_editor(dialog, "RESUMED-AFTER-STOP")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: RESUMED-AFTER-STOP"
    )
    data = await wait_turn_idle(edit_states_server)
    assert [m["role"] for m in data["session"]["messages"]] == ["user", "assistant"]
    assert any(
        e["arguments"].get("text") == "pre-steer-work"
        for e in data["session"]["messages"][1]["skills"][0]["tool_events"]
    )

    # Part B: FAILED (error) turn mid-skill with confirmed steering.
    await new_project_chat(page, edit_states_server)
    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "FAIL-AFTER-STEER")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Simulated mid-skill failure after steering"
    )

    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "FAIL-AFTER-STEER")
    await save_editor(dialog, "RECOVERED-FROM-ERROR")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: RECOVERED-FROM-ERROR"
    )
    data = await wait_turn_idle(edit_states_server)
    assert [m["role"] for m in data["session"]["messages"]] == ["user", "assistant"]
    assert data["session"]["messages"][1]["error"] is None
    assert any(
        e["arguments"].get("text") == "pre-steer-work"
        for e in data["session"]["messages"][1]["skills"][0]["tool_events"]
    )


async def test_edit_skill_steering_with_sub_agents_keeps_prior_and_discards_later(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page
    await new_project_chat(page, edit_states_server)

    await send_command(page, "SCENARIO-SUBAGENT")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "TRIGGER-SECOND-SUB")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_turn_completion(page)

    before = await wait_turn_idle(edit_states_server)
    assert len(before["session"]["sub_agent_conversations"]) == 1
    before_sub_msgs = [
        m["content"]
        for m in before["session"]["sub_agent_conversations"][0]["messages"]
    ]
    assert "SUB-BEFORE-STEER" in before_sub_msgs
    assert "SUB-AFTER-STEER" in before_sub_msgs

    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "TRIGGER-SECOND-SUB")
    await save_editor(dialog, "EDITED-NO-SECOND-SUB")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final subagent reply: EDITED-NO-SECOND-SUB"
    )

    after = await wait_turn_idle(edit_states_server)
    assert [m["role"] for m in after["session"]["messages"]] == ["user", "assistant"]
    assert len(after["session"]["sub_agent_conversations"]) == 1
    after_sub_msgs = [
        m["content"] for m in after["session"]["sub_agent_conversations"][0]["messages"]
    ]
    assert "SUB-BEFORE-STEER" in after_sub_msgs
    assert "SUB-AFTER-STEER" not in after_sub_msgs


async def test_edit_repeated_and_multiple_steerings_inside_skill(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page
    await new_project_chat(page, edit_states_server)

    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "SECOND-STEER-WAIT")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_gate_entered(edit_states_server, "second_steer")
    await submit_steering(page, "SECOND-STEER-V1")
    await post_test(edit_states_server, "/test/gate/second_steer/open")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: SECOND-STEER-V1"
    )

    # Edit 2nd steering -> keeps 1st steering + mid-steer-work.
    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "SECOND-STEER-V1")
    await save_editor(dialog, "SECOND-STEER-V2")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: SECOND-STEER-V2"
    )
    data = await wait_turn_idle(edit_states_server)
    assert [m["text"] for m in data["session"]["messages"][1]["steering_messages"]] == [
        "SECOND-STEER-WAIT",
        "SECOND-STEER-V2",
    ]

    # Repeated edit of the SAME 2nd steering -> V3.
    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "SECOND-STEER-V2")
    await save_editor(dialog, "SECOND-STEER-V3")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: SECOND-STEER-V3"
    )

    # Edit 1st steering -> discards 2nd steering and rewinds to before 1st.
    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "SECOND-STEER-WAIT")
    await save_editor(dialog, "FIRST-STEER-REPLACED")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: FIRST-STEER-REPLACED"
    )
    data = await wait_turn_idle(edit_states_server)
    assert [m["text"] for m in data["session"]["messages"][1]["steering_messages"]] == [
        "FIRST-STEER-REPLACED"
    ]


async def test_edit_mid_turn_root_steering_preserves_prior_root_tool(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page
    await new_project_chat(page, edit_states_server)

    await send_command(page, "SCENARIO-ROOT-MID")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "OLD-ROOT-STEER")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final root-mid reply: OLD-ROOT-STEER"
    )

    dialog = await open_steering_editor(page, "OLD-ROOT-STEER")
    await save_editor(dialog, "NEW-ROOT-STEER")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final root-mid reply: NEW-ROOT-STEER"
    )
    data = await wait_turn_idle(edit_states_server)
    assert [m["role"] for m in data["session"]["messages"]] == ["user", "assistant"]
    tool_args = [
        e["arguments"].get("text")
        for e in data["session"]["messages"][1]["tool_events"]
        if e["tool_name"] == "mock-tool"
    ]
    assert "root-pre-steer" in tool_args
    assert any("root-post-NEW-ROOT-STEER" in str(a) for a in tool_args)


async def test_edit_steering_during_manual_approval_in_skill_dismisses_command(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page
    await new_project_chat(page, edit_states_server)
    await page.locator(".input-bar-approval-select").first.click()
    await page.get_by_role("option", name="Manual", exact=True).click()

    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "APPROVE-AFTER-STEER")
    await post_test(edit_states_server, "/test/gate/before_steer/open")

    # Wait for the manual approval banner inside the active skill!
    await expect(page.get_by_role("button", name="Approve", exact=True)).to_be_visible(
        timeout=10000
    )

    dialog = await open_steering_editor(page, "APPROVE-AFTER-STEER")
    await save_editor(dialog, "SKIP-APPROVAL-COMMAND")
    await wait_turn_completion(page)
    await expect(page.get_by_role("button", name="Approve", exact=True)).to_have_count(
        0
    )
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: SKIP-APPROVAL-COMMAND"
    )
    data = await wait_turn_idle(edit_states_server)
    raw_dump = str(data["session"]["messages"][1])
    assert "APPROVAL-MARKER-EXECUTED" not in raw_dump


async def test_edit_reconnected_live_skill_steering_after_reload(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page
    await new_project_chat(page, edit_states_server)

    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "LIVE-WAIT-RELOAD")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_gate_entered(edit_states_server, "after_steer")

    await page.reload(wait_until="networkidle")
    await expect(page.locator(".chat-message-streaming")).to_be_visible(timeout=10000)

    dialog = await open_steering_editor(page, "LIVE-WAIT-RELOAD")
    await save_editor(dialog, "EDITED-AFTER-RECONNECT")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: EDITED-AFTER-RECONNECT"
    )
    data = await wait_turn_idle(edit_states_server)
    assert [m["role"] for m in data["session"]["messages"]] == ["user", "assistant"]
    assert any(
        e["arguments"].get("text") == "pre-steer-work"
        for e in data["session"]["messages"][1]["skills"][0]["tool_events"]
    )


async def test_edit_from_recovered_checkpoint_and_pending_response_states(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page

    # Part A: Interrupted steered turn stored in steered_turn_checkpoint (Bug #5).
    await new_project_chat(page, edit_states_server)
    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "CHECKPOINT-STEER")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_turn_completion(page)

    converted = await post_test(edit_states_server, "/test/convert-last-to-checkpoint")
    assert converted["ok"] is True
    await page.reload(wait_until="networkidle")
    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "CHECKPOINT-STEER")
    await save_editor(dialog, "EDITED-FROM-CHECKPOINT")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: EDITED-FROM-CHECKPOINT"
    )

    # Part B: Failed assistant save retained in active_turns.pending_response (Bug #5).
    await new_project_chat(page, edit_states_server)
    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "PENDING-SAVE-STEER")
    await post_test(edit_states_server, "/test/fail-chat-save/assistant")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_turn_completion(page)

    st = await get_state(edit_states_server)
    assert st["has_pending_response"] is True
    await post_test(edit_states_server, "/test/fail-chat-save/off")

    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "PENDING-SAVE-STEER")
    await save_editor(dialog, "EDITED-FROM-PENDING-SAVE")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant")).to_contain_text(
        "Final skill reply: EDITED-FROM-PENDING-SAVE"
    )


async def test_edit_queued_message_in_skill_and_root_dialog_survives_completion(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page

    # Part A: Edit queued message via 3-dots menu while streaming inside a skill.
    await new_project_chat(page, edit_states_server)
    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await send_command(page, "QUEUED-ORIG-TEXT")
    qrow = page.locator(".exmekh-queue-item").filter(has_text="QUEUED-ORIG-TEXT").first
    await expect(qrow).to_be_visible()
    await qrow.locator("button:has(i:has-text('more_vert'))").click()
    await (
        page.get_by_role("menuitem", name="Edit", exact=True)
        .or_(page.locator(".exmekh-queue-menu-item").filter(has_text="Edit"))
        .first.click()
    )
    textarea = page.locator("textarea").first
    await expect(textarea).to_have_value("QUEUED-ORIG-TEXT")
    await send_command(page, "QUEUED-EDITED-TEXT")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_turn_completion(page)
    await expect(page.locator(".msg-assistant").last).to_contain_text(
        "Reply: QUEUED-EDITED-TEXT"
    )

    # Part B: Open Edit dialog on Turn 1 while Turn 2 completes (Bug #2 on chat_container.clear()).
    await new_project_chat(page, edit_states_server)
    await send_command(page, "TURN-ONE-ORIG")
    await wait_turn_completion(page)
    await send_command(page, "SCENARIO-SLOW-ROOT")
    await wait_gate_entered(edit_states_server, "slow_root")

    dialog = await open_editor(page, index=0)
    await post_test(edit_states_server, "/test/gate/slow_root/open")
    await wait_turn_completion(page)
    await asyncio.sleep(0.3)
    # Dialog MUST survive Turn 2 completion & chat_container re-render!
    await expect(dialog).to_be_visible()
    await save_editor(dialog, "TURN-ONE-EDITED")
    await wait_turn_completion(page)
    data = await wait_turn_idle(edit_states_server)
    assert [m["content"] for m in data["session"]["messages"]] == [
        "TURN-ONE-EDITED",
        "Reply: TURN-ONE-EDITED",
    ]


async def test_edit_resteer_checkpoint_and_same_text_steering_regressions(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page

    # Bug #3 regression: After editing a user message, re-steering persists steered_turn_checkpoint!
    await new_project_chat(page, edit_states_server)
    await send_command(page, "INITIAL-BEFORE-EDIT")
    await wait_turn_completion(page)

    dialog = await open_editor(page, index=0)
    await save_editor(dialog, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "LIVE-WAIT-CP")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_gate_entered(edit_states_server, "after_steer")

    async with asyncio.timeout(10):
        while True:
            st = await get_state(edit_states_server)
            cp = st["session"].get("steered_turn_checkpoint")
            if cp is not None:
                assert cp["user_message_id"] == st["session"]["messages"][0]["id"]
                assert cp["response"]["steering_messages"][0]["text"] == "LIVE-WAIT-CP"
                break
            await asyncio.sleep(0.05)

    await post_test(edit_states_server, "/test/gate/after_steer/open")
    await wait_turn_completion(page)

    # Bug #4 regression: Same-text steering edit (matching initiating prompt) keeps initiating prompt!
    await new_project_chat(page, edit_states_server)
    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")
    await submit_steering(page, "TEMP-STEER")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_turn_completion(page)

    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "TEMP-STEER")
    await save_editor(dialog, "SCENARIO-SKILL")
    await wait_turn_completion(page)
    st = await wait_turn_idle(edit_states_server)
    # First resumed call inside the skill received BOTH initiating SCENARIO-SKILL and steering SCENARIO-SKILL!
    resumed_calls = [c for c in st["calls"] if c["users"].count("SCENARIO-SKILL") >= 2]
    assert resumed_calls


async def test_edit_skill_steering_attachments_keep_add_remove(
    edit_states_server: str, edit_page: Page
) -> None:
    page = edit_page
    await new_project_chat(page, edit_states_server)

    await send_command(page, "SCENARIO-SKILL")
    await wait_gate_entered(edit_states_server, "before_steer")

    await page.locator(".exmekh-file-picker").set_input_files(
        [
            {"name": "red.png", "mimeType": "image/png", "buffer": png_bytes("red")},
            {"name": "note.txt", "mimeType": "text/plain", "buffer": b"hello note"},
        ]
    )
    await expect(page.locator(".exmekh-attachment-chip")).to_have_count(2)
    await submit_steering(page, "ATTACH-ORIG")
    await post_test(edit_states_server, "/test/gate/before_steer/open")
    await wait_turn_completion(page)

    # Edit #1: change text keeping both attachments.
    initial = await wait_turn_idle(edit_states_server)
    original = initial["session"]["messages"][1]["steering_messages"][0]
    original_paths = original["attachment_paths"]
    assert len(original_paths) == 2
    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "ATTACH-ORIG")
    await save_editor(dialog, "ATTACH-KEPT")
    await wait_turn_completion(page)
    st1 = await wait_turn_idle(edit_states_server)
    steer1 = st1["session"]["messages"][1]["steering_messages"][0]
    assert len(steer1["image_urls"]) == 1
    assert steer1["attachment_paths"] == original_paths

    # Edit #2: remove red.png and upload blue.png inside the edit dialog!
    await expand_skill(page, "mock-skill")
    dialog = await open_steering_editor(page, "ATTACH-KEPT")
    await (
        dialog.get_by_role("button", name="Remove red.png")
        .or_(
            dialog.locator(
                ".message-edit-attachments button:has(i:has-text('close'))"
            ).first
        )
        .click()
    )
    await dialog.locator("input[type='file']").set_input_files(
        [{"name": "blue.png", "mimeType": "image/png", "buffer": png_bytes("blue")}]
    )
    await expect(dialog.locator(".message-edit-attachments")).to_contain_text(
        "blue.png"
    )
    await save_editor(dialog, "ATTACH-SWAPPED")
    await wait_turn_completion(page)
    st2 = await wait_turn_idle(edit_states_server)
    steer2 = st2["session"]["messages"][1]["steering_messages"][0]
    assert len(steer2["image_urls"]) == 1
    assert [image["filename"] for image in steer2["image_attachments"]] == ["blue.png"]
    assert set(steer2["attachment_paths"]) - set(steer2["image_paths"]) == (
        set(original_paths) - set(original["image_paths"])
    )
    assert set(steer2["image_paths"]).isdisjoint(original["image_paths"])
