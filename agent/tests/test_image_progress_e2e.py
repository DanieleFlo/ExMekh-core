"""Progress remains visible during a tool and original pixels survive later errors."""

import pytest
from playwright.async_api import async_playwright, expect

from tests.browser_support import (
    BrowserTestServer,
    get_edge_executable,
    send_command,
    wait_turn_completion,
)


@pytest.mark.parametrize(("width", "height"), [(1024, 128), (128, 1024)])
async def test_extreme_image_sizes_keep_progress_and_controls_reachable(
    tmp_path, width, height
):
    with BrowserTestServer(
        tmp_path / "state",
        module="tests.run_native_media_preview_agent",
        environment={
            "EXMEKH_AGENT_TEST_HOLD_IMAGES": "1",
            "EXMEKH_AGENT_TEST_IMAGE_WIDTH": str(width),
            "EXMEKH_AGENT_TEST_IMAGE_HEIGHT": str(height),
        },
    ) as url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable(), headless=True
            )
            try:
                page = await browser.new_page(viewport={"width": 1024, "height": 768})
                await page.goto(url, wait_until="networkidle")
                await send_command(page, "Generate two images")
                labels = page.locator(".image-generation-progress-label")
                try:
                    await expect(labels).to_have_count(2)
                    await expect(labels.last).to_be_in_viewport(ratio=1)
                    assert await labels.last.evaluate(
                        "el => el.closest('.generated-image-slot').clientHeight >= el.clientHeight + 8"
                    )
                finally:
                    await page.request.post(url + "/test/release-images")
                await wait_turn_completion(page)
                await page.set_viewport_size({"width": 360, "height": 720})
                slots = page.locator(".generated-image-slot")
                await expect(slots.locator(".generated-image-attach")).to_have_count(2)
                await page.wait_for_function(
                    "(w) => [...document.querySelectorAll('.generated-image-slot img')].filter(el => el.naturalWidth === w).length >= 2",
                    arg=width,
                    timeout=6000,
                )
                await slots.last.scroll_into_view_if_needed()
                await expect(slots.last).to_be_in_viewport(ratio=1)
            finally:
                await browser.close()


@pytest.mark.parametrize("post_image_error", [False, True])
async def test_progress_refresh_batch_and_final_pixels(tmp_path, post_image_error):
    with BrowserTestServer(
        tmp_path / "state",
        module="tests.run_image_progress_agent",
        environment={
            "EXMEKH_AGENT_TEST_HOLD_IMAGES": "1",
            "EXMEKH_AGENT_TEST_POST_IMAGE_ERROR": "1" if post_image_error else "",
        },
    ) as url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable(), headless=True
            )
            try:
                page = await browser.new_page(viewport={"width": 1360, "height": 900})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                await page.goto(url, wait_until="networkidle")
                await send_command(page, "Generate two images")
                status = page.locator(".msg-assistant .image-tool-status")
                await expect(status).to_have_text("Preparing image generation…")
                await page.request.post(url + "/test/start-image-progress")
                labels = page.locator(".image-generation-progress-label")
                await expect(labels.first).to_contain_text("42%")
                await expect(labels.last).to_contain_text("42%")
                await expect(status).to_have_text("Generating image…")
                await expect(
                    page.locator(".generated-image-slot [role='progressbar']")
                ).to_have_count(0)
                await expect(
                    page.locator(".generated-image-slot").first
                ).not_to_contain_text("Generating image")
                # Allow initial tool transcript/context publication to settle;
                # then trigger a controlled progress-only update.
                await page.wait_for_timeout(1200)
                await page.locator(".image-generation-progress").first.evaluate(
                    "node => node.dataset.progressMarker = 'same'"
                )
                await page.request.post(url + "/test/advance-image-progress")
                await expect(labels.first).to_contain_text("64%")
                await expect(labels.last).to_contain_text("64%")
                await page.wait_for_timeout(400)
                assert await page.locator("[data-progress-marker='same']").count() == 1
                await page.reload(wait_until="networkidle")
                await expect(labels.first).to_contain_text("64%")
                await expect(labels.last).to_contain_text("64%")
                await page.screenshot(
                    path=str(tmp_path / "progress.png"), full_page=True
                )
                await page.request.post(url + "/test/release-images")
                await wait_turn_completion(page)
                await expect(
                    page.locator(".msg-assistant .exmekh-image-thumbnail")
                ).to_have_count(2)
                await expect(page.locator(".image-generation-progress")).to_have_count(
                    0
                )
                await expect(status).to_have_text("Image ready")
                if post_image_error:
                    await expect(page.locator(".msg-assistant").last).to_contain_text(
                        "Controlled vision rejection"
                    )
                await page.reload(wait_until="networkidle")
                await expect(
                    page.locator(".msg-assistant .exmekh-image-thumbnail")
                ).to_have_count(2)
                assert not errors
            finally:
                await browser.close()
