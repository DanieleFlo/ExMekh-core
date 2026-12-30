from __future__ import annotations

import os

from playwright.async_api import Page, async_playwright, expect

from tests.browser_support import BrowserTestServer, get_edge_executable

INPUT = ".chat-input-textarea textarea"
ACTIVE = ".exmekh-input-suggestion.exmekh-active"
WORDS = f"{ACTIVE} .exmekh-suggestion-words"
ALIGNMENT_JS = """() => {
    const input = document.querySelector('.chat-input-textarea textarea');
    const overlay = document.querySelector('.exmekh-input-suggestion');
    const words = overlay.querySelector('.exmekh-suggestion-words').getClientRects();
    const badge = overlay.querySelector('.exmekh-suggestion-tab').getBoundingClientRect();
    const a = input.getBoundingClientRect(), b = overlay.getBoundingClientRect();
    return {
        dx: Math.abs(a.left - b.left), dy: Math.abs(a.top - b.top),
        inside: badge.width > 0 && badge.bottom <= a.bottom + 1 && badge.right <= a.right + 1
            && [...words].every((r) => r.bottom <= a.bottom + 1 && r.right <= a.right + 1),
    };
}"""


async def assert_aligned(page: Page) -> None:
    alignment = await page.evaluate(ALIGNMENT_JS)
    assert alignment["dx"] < 1 and alignment["dy"] < 1 and alignment["inside"]


async def test_tab_accepts_grey_words_after_the_draft(tmp_path):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            with BrowserTestServer(
                tmp_path / "state", module="tests.run_input_suggestions_agent"
            ) as url:
                page = await browser.new_page()
                errors: list[str] = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                await page.goto(url, wait_until="networkidle")
                textarea = page.locator(INPUT)
                await textarea.click()
                await textarea.press_sequentially("Ciao, come")
                await expect(page.locator(WORDS)).to_have_text(" stai oggi")
                await assert_aligned(page)
                await expect(textarea).to_have_value("Ciao, come")
                if directory := os.environ.get("INPUT_SUGGESTION_SCREENSHOTS"):
                    await page.screenshot(path=f"{directory}/suggestion.png")

                # Typing the suggested letters leaves only the rest.
                await textarea.press_sequentially(" st")
                await expect(page.locator(WORDS)).to_have_text("ai oggi")
                await assert_aligned(page)
                await textarea.press_sequentially("o")
                await expect(page.locator(ACTIVE)).to_have_count(0)
                for _ in range(4):
                    await textarea.press("Backspace")
                await expect(page.locator(WORDS)).to_have_text(" stai oggi")

                await textarea.press("Tab")
                await expect(textarea).to_have_value("Ciao, come stai oggi")
                await expect(textarea).to_be_focused()
                await expect(page.locator(WORDS)).to_have_text("? Tutto")
                await textarea.press("Escape")
                await expect(page.locator(ACTIVE)).to_have_count(0)

                await textarea.press("Control+z")
                await expect(textarea).to_have_value("Ciao, come")
                await expect(page.locator(WORDS)).to_have_text(" stai oggi")
                await textarea.press("ArrowLeft")
                await expect(page.locator(ACTIVE)).to_have_count(0)

                # Without a suggestion Tab keeps moving the focus.
                await textarea.fill("Poco sicuro")
                await page.wait_for_timeout(500)
                await expect(page.locator(ACTIVE)).to_have_count(0)
                await textarea.press("Tab")
                await expect(textarea).not_to_be_focused()

                # The words wrap to a new line inside a narrow or tall draft.
                await page.set_viewport_size({"width": 390, "height": 700})
                await textarea.fill("Riga\nScrivi una funz")
                await expect(page.locator(WORDS)).to_have_text("ione che")
                await assert_aligned(page)

                # Nothing is requested or shown while the model generates.
                await textarea.fill("Ciao, come")
                await expect(page.locator(WORDS)).to_be_visible()
                await textarea.press("Enter")
                await expect(textarea).to_have_value("")
                await expect(page.locator(ACTIVE)).to_have_count(0)
                before = await page.evaluate(
                    "fetch('/test/requests').then((r) => r.json()).then((r) => r.length)"
                )
                await textarea.press_sequentially("Ciao, come")
                await page.wait_for_timeout(400)
                await expect(page.locator(ACTIVE)).to_have_count(0)
                requests = await page.evaluate(
                    "fetch('/test/requests').then((r) => r.json())"
                )
                assert len(requests) == before
                assert not errors
        finally:
            await browser.close()


async def test_suggestion_cannot_replace_selection_or_reappear_after_escape(tmp_path):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            with BrowserTestServer(
                tmp_path / "state", module="tests.run_input_suggestions_agent"
            ) as url:
                page = await browser.new_page()
                await page.goto(url, wait_until="networkidle")
                textarea = page.locator(INPUT)
                await textarea.fill("Ciao, come")
                await expect(page.locator(WORDS)).to_be_visible()
                # The selection changes between two animation frames.
                tab_used = await textarea.evaluate("""el => {
                    el.setSelectionRange(0, 4);
                    return !el.dispatchEvent(new KeyboardEvent('keydown', {
                        key: 'Tab', bubbles: true, cancelable: true
                    }));
                }""")
                await expect(textarea).to_have_value("Ciao, come")
                assert not tab_used
                await textarea.fill("Scrivi una funz")
                await expect(page.locator(WORDS)).to_be_visible()
                await textarea.press("Escape")
                # A second response matching the same text can land after dismissal.
                await page.evaluate(
                    "window.__exmekhInputSuggestion.answer('Scrivi una funz', 'ione')"
                )
                await expect(page.locator(ACTIVE)).to_have_count(0)
                await textarea.fill("Ciao, come")
                await expect(page.locator(WORDS)).to_be_visible()
                await textarea.dispatch_event("compositionstart")
                await page.evaluate(
                    "window.__exmekhInputSuggestion.answer('Ciao, come', ' stai')"
                )
                await expect(page.locator(ACTIVE)).to_have_count(0)
                await textarea.dispatch_event("compositionend")
                await expect(page.locator(WORDS)).to_be_visible()
        finally:
            await browser.close()


async def test_suggestion_preferences_apply_to_the_chat_input(tmp_path):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=get_edge_executable(), headless=True
        )
        try:
            with BrowserTestServer(
                tmp_path / "state", module="tests.run_input_suggestions_agent"
            ) as url:
                page = await browser.new_page()
                await page.goto(
                    url + "/settings/conversations", wait_until="networkidle"
                )
                save = page.get_by_role("button", name="Save preferences")
                words = page.get_by_label("Maximum words")
                await words.fill("0")
                await save.click()
                await expect(
                    page.get_by_text(
                        "Maximum words: enter a whole number from 1 to 10."
                    )
                ).to_be_visible()
                await words.fill("1")
                await save.click()
                await expect(page.get_by_text("Preferences saved")).to_be_visible()
                if directory := os.environ.get("INPUT_SUGGESTION_SCREENSHOTS"):
                    await words.scroll_into_view_if_needed()
                    await page.screenshot(path=f"{directory}/settings.png")

                await page.goto(url, wait_until="networkidle")
                textarea = page.locator(INPUT)
                await textarea.fill("Ciao, come")
                await expect(page.locator(WORDS)).to_have_text(" stai")

                await page.goto(
                    url + "/settings/conversations", wait_until="networkidle"
                )
                await page.get_by_role(
                    "switch", name="Suggest the next words while typing"
                ).click()
                await expect(words).to_be_disabled()
                await save.click()
                await expect(page.get_by_text("Preferences saved")).to_be_visible()
                await page.goto(url, wait_until="networkidle")
                await textarea.fill("Ciao, co")
                await textarea.fill("Ciao, come")
                await page.wait_for_timeout(500)
                await expect(page.locator(ACTIVE)).to_have_count(0)
        finally:
            await browser.close()
