"""Browser coverage of the managed Core setup and restart gate."""

import asyncio
import json
import re
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from playwright.async_api import async_playwright, expect

from tests.audit_theme_contrast import PROBE
from tests.browser_support import BrowserTestServer, get_edge_executable

FEATURES = [
    {"id": key, "available": key == "vision", "reason": "Unavailable"}
    for key in ("vision", "images", "embeddings")
]
PROFILE = {
    "model_id": "test",
    "mode_id": "vram",
    "context_tokens": 4096,
    "features": [],
}
CATALOG = {
    "hardware": {
        "backend": "cuda",
        "ram_bytes": 64 * 2**30,
        "unified_memory": False,
        "devices": [],
        "disk_free_bytes": 80 * 2**30,
    },
    "models": [
        {
            "id": "test",
            "name": "Test model",
            "filename": "test.gguf",
            "size_bytes": 1000,
            "installed": False,
            "importable": False,
            "features": FEATURES,
            "modes": [
                {
                    "mode_id": "vram",
                    "label": "Fully in VRAM",
                    "available": True,
                    "recommended_context_tokens": 4096,
                    "estimated_max_context_tokens": 8192,
                }
            ],
        }
    ],
}
ACTIVITY = {
    "id": "load-1",
    "model_id": "test",
    "state": "running",
    "phase": "opening_model",
    "kind": "apply",
    "elapsed_seconds": 3,
    "progress": {"percent": 33, "unit": "milestones"},
    "profile": PROFILE,
}
ACTIVE_PROFILE = {
    **PROFILE,
    "available_features": [],
    "api_model": "test",
    "owned_by": "ds4.c",
    "runtime_id": "worker-1",
}


@pytest.fixture
def core_http():
    catalog = deepcopy(CATALOG)
    jobs = {}
    cache_policy = {"budget_mib": None, "minimum_tokens": None}
    checkpoints = [
        {
            "name": f"{digest * 40}.kv",
            "path": f"/var/lib/core/kv/{digest * 40}.kv",
            "bytes": 2048,
            "kind": kind,
            "tokens": 120,
            "hits": hits,
        }
        for digest, kind, hits in (("a", "system_prompt", 12), ("b", "shutdown", 1))
    ]
    state = {
        "version": 1,
        "boot_id": "boot-1",
        "revision": 0,
        "state": "empty",
        "chat_ready": False,
    }

    class CoreFixture(BaseHTTPRequestHandler):
        def reply(self, data, status=200):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.partition("?")[0]
            if not state.get("reachable", True):
                self.reply({"error": {"message": "Server unavailable"}}, 503)
                return
            if state.get("manual"):
                if path == "/v1/models":
                    self.reply({"data": [{"id": "test", "context_length": 4096}]})
                else:
                    self.reply({}, 404)
                return
            data = {
                "/v1/manage/status": state,
                "/v1/manage/catalog": catalog,
                "/v1/manage/jobs": list(reversed(jobs.values())),
                "/v1/manage/hardware": catalog["hardware"],
                "/v1/manage/checkpoints": {
                    "durable": {
                        "files": len(checkpoints),
                        "bytes": sum(item["bytes"] for item in checkpoints),
                    },
                    "directory": "/var/lib/core/kv",
                    "checkpoints": checkpoints,
                    "agentic": {"files": 1, "bytes": 1024},
                    "system_prompts": {"files": 1, "bytes": 2048},
                    "system_prompt_hits": 12,
                    "policy": cache_policy,
                },
            }
            data.update(
                {f"/v1/manage/jobs/{job_id}": job for job_id, job in jobs.items()}
            )
            self.reply(data[path]) if path in data else self.reply({}, 404)

        def do_DELETE(self):
            for checkpoint in checkpoints:
                if self.path == f"/v1/manage/checkpoints/{checkpoint['name']}":
                    checkpoints.remove(checkpoint)
                    self.reply({"deleted": True})
                    return
            self.reply({}, 404)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            plan_id = f"plan-{state['revision']}"
            if self.path == "/v1/manage/checkpoints/settings":
                cache_policy.update(payload)
                self.reply(cache_policy)
            elif self.path == "/v1/manage/jobs/load-1/actions" and payload == {
                "action": "cancel"
            }:
                job = jobs["load-1"]
                assert "cancel" in job["allowed_actions"]
                job.update(state="cancelling", allowed_actions=[])
                self.reply(job)
            elif self.path == "/v1/manage/plans":
                assert payload == state.get("expected_profile", PROFILE)
                missing = 0 if catalog["models"][0]["installed"] else 1000
                self.reply({"id": plan_id, "missing_bytes": missing})
            elif self.path == "/v1/manage/jobs" and payload.get("kind") == "apply":
                if payload["plan_id"] != plan_id:
                    self.reply(
                        {
                            "error": {
                                "code": "PLAN_STALE",
                                "message": "Review the profile again before applying it.",
                            }
                        },
                        409,
                    )
                    return
                jobs["load-1"] = ACTIVITY
                state.update(state="starting", job_id="load-1")
                self.reply(ACTIVITY, 202)
            elif self.path == "/v1/manage/jobs" and payload == {"kind": "restore"}:
                job = {**ACTIVITY, "kind": "restore"}
                jobs[job["id"]] = job
                state.update(state="starting", job_id=job["id"], error=None)
                self.reply(job, 202)
            elif self.path == "/v1/manage/jobs" and payload == {
                "kind": "remove",
                "model_id": "embeddings",
            }:
                if state.get("block_removal"):
                    self.reply({"error": {"message": "Files are still in use."}}, 409)
                    return
                job = {
                    **ACTIVITY,
                    "id": "remove-1",
                    "model_id": "embeddings",
                    "kind": "remove",
                    "state": "queued",
                    "phase": "queued",
                }
                jobs[job["id"]] = job
                self.reply(job, 202)
            elif self.path == "/v1/manage/jobs" and payload == {
                "kind": "download",
                "model_id": "embeddings",
            }:
                job = {
                    **ACTIVITY,
                    "id": "download-1",
                    "kind": "download",
                    "model_id": "embeddings",
                    "state": "queued",
                    "phase": "queued",
                }
                jobs[job["id"]] = job
                self.reply(job, 202)
            else:
                self.reply({}, 404)

    with ThreadingHTTPServer(("127.0.0.1", 0), CoreFixture) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", state, jobs, catalog
        finally:
            server.shutdown()
            thread.join()


async def test_optional_models_inventory_and_profile_actions(tmp_path, core_http):
    base_url, state, jobs, catalog = core_http
    profile = {**PROFILE, "features": ["images"]}
    state.update(
        state="ready",
        chat_ready=True,
        saved_profile=profile,
        active_profile={**ACTIVE_PROFILE, "available_features": ["images"]},
    )
    catalog["profile"] = profile
    catalog["models"][0]["installed"] = True
    for feature in catalog["models"][0]["features"][1:]:
        feature.update(available=True, available_modes=["vram"], reason=None)
    image = {
        "id": "images",
        "name": "Qwen-Image-2.1-Turbo",
        "size_bytes": 1000,
        "missing_bytes": 0,
        "installed": False,
        "present": True,
        "managed": False,
        "active": True,
        "removable": False,
    }
    embedding = {
        **image,
        "id": "embeddings",
        "name": "EmbeddingGemma 2",
        "installed": True,
        "managed": True,
        "active": False,
        "removable": True,
    }
    catalog["optional_models"] = [image, embedding]
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent_url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page()
                models_url = f"{agent_url.rstrip('/')}/settings/models"
                await page.goto(models_url)
                await expect(page.get_by_role("tab")).to_have_count(0)
                image_row = page.locator(".core-item").filter(
                    has_text="Qwen-Image-2.1-Turbo"
                )
                embedding_row = page.locator(".core-item").filter(
                    has_text="EmbeddingGemma 2"
                )
                await expect(
                    image_row.get_by_text("In use", exact=True)
                ).to_be_visible()
                await expect(
                    image_row.get_by_role("button", name="Remove")
                ).to_be_disabled()
                await expect(
                    embedding_row.get_by_text("Already downloaded", exact=True)
                ).to_be_visible()
                await expect(
                    page.get_by_text("EmbeddingGemma 2", exact=True)
                ).to_be_visible()
                await expect(
                    page.get_by_text("Files managed outside Core", exact=False)
                ).to_be_visible()
                image_model = page.get_by_text("Qwen-Image-2.1-Turbo", exact=True)
                await expect(image_model).to_be_visible()
                state["expected_profile"] = {
                    **PROFILE,
                    "features": ["embeddings", "images"],
                }
                enable = page.get_by_role("link", name="Enable", exact=True)
                await expect(enable).to_have_attribute("data-tone", "accent")
                await expect(enable).to_have_css("text-decoration-line", "none")
                await enable.click()
                await expect(
                    page.get_by_role("button", name="Apply profile")
                ).to_be_visible()
                await expect(
                    page.get_by_text("Semantic search and embeddings", exact=False)
                ).to_be_visible()
                settings = page.get_by_role(
                    "navigation", name="System settings sections"
                )
                steps = settings.get_by_role("group", name="Startup profile")
                await expect(steps.locator('[aria-current="step"]')).to_have_text(
                    "Review"
                )
                await settings.get_by_role("link", name="Models", exact=True).click()
                await expect(embedding_row).to_be_visible()

                catalog["profile"] = state["expected_profile"]
                embedding["removable"] = False
                embedding["activation_error"] = (
                    "The native worker could not load the embedding model."
                )
                state["saved_profile"] = catalog["profile"]
                await page.goto(models_url)
                await expect(
                    page.get_by_text("Enabled in startup profile", exact=False)
                ).to_be_visible()
                await expect(
                    page.get_by_text(embedding["activation_error"], exact=True)
                ).to_be_visible()
                embedding.pop("activation_error")
                embedding["active"] = True
                entry = page.get_by_text("EmbeddingGemma 2", exact=True).locator(
                    "xpath=ancestor::div[.//a[normalize-space()='Disable']][1]"
                )
                state["expected_profile"] = profile
                disable = entry.get_by_role("link", name="Disable")
                await expect(disable).to_have_attribute("data-tone", "caution")
                await expect(disable).to_have_css("text-decoration-line", "none")
                await disable.click()
                await expect(
                    page.get_by_role("button", name="Apply profile")
                ).to_be_visible()
                await expect(
                    page.get_by_text("Semantic search and embeddings", exact=True)
                ).to_have_count(0)

                catalog["profile"] = profile
                state["saved_profile"] = profile
                embedding.update(active=False, removable=True)
                await page.goto(models_url)
                button = embedding_row.get_by_role("button", name="Remove")
                dialog = page.get_by_role("dialog")
                await expect(button).to_have_attribute("data-tone", "danger")
                await expect(button).to_have_css("border-top-style", "solid")
                await button.click()
                await expect(
                    dialog.get_by_text(
                        "Remove the downloaded files for EmbeddingGemma 2 from Core?"
                    )
                ).to_be_visible()
                await dialog.get_by_role("button", name="Keep model").click()
                await expect(dialog).to_be_hidden()
                assert not jobs
                state["block_removal"] = True
                await button.click()
                await dialog.get_by_role("button", name="Remove", exact=True).click()
                await expect(
                    page.get_by_text("Files are still in use.")
                ).to_be_visible()
                await expect(dialog).to_be_hidden()
                state["block_removal"] = False
                await button.click()
                await dialog.get_by_role("button", name="Remove", exact=True).click()
                await expect(page.get_by_text("Queued", exact=True)).to_be_visible()
                embedding.update(
                    installed=False, present=False, removable=False, missing_bytes=1000
                )
                jobs["remove-1"].update(state="completed", phase="completed")
                await expect(
                    embedding_row.get_by_text("Available to download")
                ).to_be_visible()
                await expect(
                    embedding_row.get_by_role("link", name="Enable", exact=True)
                ).to_have_count(0)
                await expect(
                    embedding_row.get_by_role("button", name="Remove")
                ).to_have_count(0)
                await embedding_row.get_by_role(
                    "button", name="Download", exact=True
                ).click()
                await expect(
                    embedding_row.get_by_text("Queued", exact=True)
                ).to_be_visible()
                assert jobs["download-1"]["model_id"] == "embeddings"
            finally:
                await browser.close()


async def test_activity_shows_dates_active_operations_and_paged_history(
    tmp_path, core_http
):
    base_url, state, jobs, _ = core_http
    state.update(state="ready", chat_ready=True, active_profile=ACTIVE_PROFILE)
    jobs.update(
        {
            f"history-{index}": {
                **ACTIVITY,
                "id": f"history-{index}",
                "kind": "remove",
                "model_name": f"Archived model {index:02d}",
                "state": "completed",
                "phase": "completed",
                "created_at": 1794564000 + index * 60,
            }
            for index in reversed(range(11))
        }
    )
    jobs["legacy"] = {
        **ACTIVITY,
        "id": "legacy",
        "model_name": "Legacy model",
        "state": "failed",
        "phase": "failed",
    }
    jobs["active"] = {
        **ACTIVITY,
        "id": "active",
        "model_name": "Live model",
        "created_at": 1794564000,
        "files": [{"name": "live-model.gguf", "size_bytes": 1024, "state": "queued"}],
    }
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page(
                    viewport={"width": 390, "height": 844}, timezone_id="Europe/Rome"
                )
                await page.goto(f"{agent.rstrip('/')}/settings/activity")
                await expect(
                    page.get_by_role("heading", name="Activity", level=1)
                ).to_be_visible()
                await expect(
                    page.get_by_role("heading", name="Active operations")
                ).to_be_visible()
                await expect(
                    page.get_by_role("heading", name="Operation history")
                ).to_be_visible()
                await expect(page.get_by_text("Showing 1–10 of 12")).to_be_visible()
                await expect(
                    page.get_by_text(re.compile("^Remove model files · Archived model"))
                ).to_have_count(10)
                archive_rows = page.locator(".core-item-title").filter(
                    has_text="Archived model"
                )
                await expect(archive_rows.first).to_have_text(
                    "Remove model files · Archived model 10"
                )
                await expect(
                    page.get_by_text(
                        "Requested 13 Nov 2026, 11:00 CET", exact=True
                    ).first
                ).to_be_visible()
                live_row = page.locator(".core-item").filter(has_text="Live model")
                await live_row.get_by_text("Model files", exact=True).click()
                await expect(live_row.get_by_text("live-model.gguf")).to_be_visible()
                await expect(page.get_by_role("button", name="Newer")).to_be_disabled()
                await page.get_by_role("button", name="Older").click()
                await expect(page.get_by_text("Showing 11–12 of 12")).to_be_visible()
                await expect(archive_rows).to_have_text(
                    ["Remove model files · Archived model 00"]
                )
                await expect(
                    page.get_by_text("Request date unavailable")
                ).to_be_visible()
                await expect(page.get_by_role("button", name="Older")).to_be_disabled()

                jobs["active"].update(phase="downloading")
                await expect(
                    live_row.get_by_text("Downloading", exact=True)
                ).to_be_visible()
                await expect(live_row.get_by_text("live-model.gguf")).to_be_visible()
                await expect(page.get_by_text("Showing 11–12 of 12")).to_be_visible()
                jobs["active"].update(state="completed", phase="completed")
                await expect(
                    page.get_by_role("heading", name="Active operations")
                ).to_have_count(0)
                await expect(page.get_by_text("Showing 11–13 of 13")).to_be_visible()
                await page.get_by_role("button", name="Newer").click()
                await expect(page.get_by_text("Showing 1–10 of 13")).to_be_visible()
                assert await page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
            finally:
                await browser.close()


async def test_context_estimate_refresh_and_vision_adjustment(tmp_path, core_http):
    base_url, state, _, catalog = core_http
    catalog["hardware"].update(
        execution_device_uuid="GPU-selected",
        devices=[
            {"uuid": "GPU-other", "name": "Other GPU", "free_bytes": 48 * 2**30},
            {"uuid": "GPU-selected", "name": "Selected GPU", "free_bytes": 22 * 2**30},
        ],
    )
    model = catalog["models"][0]
    model["features"][1].update(available=True, available_modes=["ssd"])
    model["max_context_tokens"] = 262144
    mode = model["modes"][0]
    mode["recommended_context_tokens"] = mode["estimated_max_context_tokens"]
    mode["estimated_max_context_tokens_with_vision"] = 4096
    state["expected_profile"] = {
        **PROFILE,
        "context_tokens": 3072,
        "features": ["vision"],
    }
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent_url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page(viewport={"width": 390, "height": 844})
                await page.goto(agent_url)
                await expect(
                    page.get_by_text("Selected GPU", exact=False)
                ).to_be_visible()
                await expect(page.get_by_text("Other GPU", exact=False)).to_have_count(
                    0
                )
                await page.get_by_role(
                    "button", name="Configure memory and context"
                ).click()
                await expect(page.get_by_text("262,144 tokens")).to_be_visible()
                await expect(
                    page.get_by_text("Estimated maximum · 8,192 tokens", exact=True)
                ).to_be_visible()
                context = page.get_by_role("spinbutton")
                presets = page.get_by_role("group", name="Quick context sizes")
                await expect(presets.get_by_role("button")).to_have_text(["4K", "8K"])
                await expect(
                    page.get_by_text(
                        "Recommended: 8,192 tokens · Maximum: 8,192 tokens", exact=True
                    )
                ).to_be_visible()
                four_k = presets.get_by_role("button", name="Use 4,096 tokens")
                eight_k = presets.get_by_role("button", name="Use 8,192 tokens")
                await expect(eight_k).to_have_attribute("aria-pressed", "true")
                await four_k.click()
                await expect(context).to_have_value("4096")
                await expect(four_k).to_have_attribute("aria-pressed", "true")
                await context.fill("0")
                await expect(four_k).to_have_attribute("aria-pressed", "false")
                await page.get_by_role("button", name="Continue", exact=True).click()
                await expect(
                    page.get_by_text("Enter a whole number from 1 to 8,192 tokens.")
                ).to_be_visible()
                await expect(context).to_have_value("0")
                await context.fill("3500")
                mode["estimated_max_context_tokens_with_vision"] = 3072
                await page.get_by_role("button", name="Refresh estimate").click()
                await expect(
                    page.get_by_text("3,072 tokens", exact=False)
                ).to_be_visible()
                await expect(context).to_have_value("3500")
                await context.fill("4096")
                await page.get_by_role("button", name="Continue", exact=True).click()
                await expect(
                    page.get_by_role("checkbox", name="Generate and edit images")
                ).to_be_disabled()
                await page.get_by_role(
                    "checkbox", name="Analyze images in chat"
                ).click()
                review = page.get_by_role("button", name="Review profile")
                await expect(review).to_be_disabled()
                await page.get_by_role("button", name="Use 3,072 tokens").click()
                await expect(review).to_be_enabled()
                steps = page.get_by_role("group", name="Startup profile")
                await steps.get_by_role("link", name="Memory and context").click()
                await expect(context).to_have_value("3072")
                await expect(
                    page.get_by_text(
                        "Recommended: 3,072 tokens · Maximum: 3,072 tokens", exact=True
                    )
                ).to_be_visible()
                await expect(presets.get_by_role("button")).to_have_text(["3K"])
                await page.get_by_role("button", name="Continue", exact=True).click()
                await review.click()
                await expect(
                    page.get_by_text("3,072 tokens", exact=True)
                ).to_be_visible()
                await expect(
                    page.get_by_role("button", name="Download and start")
                ).to_be_visible()
                mode["estimated_max_context_tokens"] = 262144
                await page.goto(
                    f"{agent_url.rstrip('/')}/setup/runtime?model=test&mode=vram"
                )
                await expect(presets.get_by_role("button")).to_have_text(
                    ["4K", "8K", "16K", "32K", "64K", "128K", "256K"]
                )
                await presets.get_by_role("button", name="Use 262,144 tokens").click()
                await expect(context).to_have_value("262144")
                assert await page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
            finally:
                await browser.close()


async def test_mtp_switch_recalculates_context_and_survives_skipping_features(
    tmp_path, core_http
):
    base_url, state, _, catalog = core_http
    model = catalog["models"][0]
    mode = model["modes"][0]
    mode.update(
        recommended_context_tokens=8192,
        estimated_max_context_tokens_with_vision=6144,
        estimated_max_context_tokens_with_mtp=4100,
        estimated_max_context_tokens_with_mtp_and_vision=3072,
    )
    state["expected_profile"] = {**PROFILE, "context_tokens": 4100, "mtp": True}
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent_url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page()
                runtime = f"{agent_url.rstrip('/')}/setup/runtime?model=test&mode=vram"
                await page.goto(runtime)
                label = "Multi-token prediction (MTP)"
                switch = page.get_by_role("switch", name=label)
                await expect(switch).to_have_attribute("aria-disabled", "true")
                model["mtp"] = {
                    "available_modes": ["vram"],
                    "installed": False,
                    "size_bytes": 1024,
                    "missing_bytes": 0,
                }
                mode["estimated_max_context_tokens_with_mtp"] = 0
                await page.reload()
                await expect(switch).to_have_attribute("aria-disabled", "true")
                mode["estimated_max_context_tokens_with_mtp"] = 4100
                await page.reload()
                context = page.get_by_role("spinbutton")
                await expect(context).to_have_value("8192")
                await switch.click()
                await expect(context).to_have_value("4100")
                await expect(
                    page.get_by_text(
                        "Recommended: 4,100 tokens · Maximum: 4,100 tokens", exact=True
                    )
                ).to_be_visible()
                presets = page.get_by_role("group", name="Quick context sizes")
                await expect(presets.get_by_role("button")).to_have_text(
                    ["4K", "4,100"]
                )
                await expect(
                    page.get_by_role("button", name="Use 8,192 tokens")
                ).to_be_hidden()
                await switch.click()
                await expect(context).to_have_value("8192")
                await context.fill("4000")
                await switch.click()
                await expect(context).to_have_value("4000")
                suggested = presets.get_by_role("button", name="Use 4,100 tokens")
                await suggested.click()
                await expect(suggested).to_have_attribute("aria-pressed", "true")
                await expect(context).to_have_value("4100")
                await switch.click()
                await expect(context).to_have_value("8192")
                await expect(
                    page.get_by_text(
                        "Recommended: 8,192 tokens · Maximum: 8,192 tokens", exact=True
                    )
                ).to_be_visible()
                await switch.click()
                await page.get_by_role("button", name="Continue", exact=True).click()
                await expect(page.get_by_text(label, exact=True)).to_be_visible()
                await expect(
                    page.get_by_text("Enabled in Memory and context")
                ).to_be_visible()
                await expect(
                    page.get_by_text("Available locally · verification required")
                ).to_be_visible()
                await expect(switch).to_have_count(0)
                vision = page.get_by_role("checkbox", name="Analyze images in chat")
                await vision.click()
                await expect(
                    page.get_by_role("button", name="Use 3,072 tokens")
                ).to_be_visible()
                await vision.click()
                await page.get_by_role("link", name="Memory and context").click()
                await expect(switch).to_have_attribute("aria-checked", "true")
                await expect(context).to_have_value("4100")
                await page.get_by_role("button", name="Continue", exact=True).click()
                await page.get_by_role("button", name="Skip optional features").click()
                await expect(
                    page.get_by_role("button", name="Download and start")
                ).to_be_visible()
                await expect(page.get_by_text(label, exact=True)).to_be_visible()
            finally:
                await browser.close()


async def test_qwen4_35b_setup_exposes_disabled_mtp_reason_and_keeps_mtp_off(
    tmp_path, core_http
):
    base_url, state, _, catalog = core_http
    reason = "Embedded MTP is disabled in production for Qwen4-35B-A3B."
    catalog["models"] = [
        {
            "id": "qwen4-35b",
            "name": "Qwen4-35B-A3B UD-Q8_K_XL",
            "filename": "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
            "files": [
                "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
                "Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf",
            ],
            "size_bytes": 59993231392,
            "installed": False,
            "importable": False,
            "features": FEATURES,
            "modes": [
                {
                    "mode_id": "tiered",
                    "label": "CUDA streaming (VRAM, RAM and SSD)",
                    "available": True,
                    "reason": None,
                    "recommended_context_tokens": 65536,
                    "estimated_max_context_tokens": 262144,
                    "estimated_max_context_tokens_with_vision": 262144,
                }
            ],
            "mtp": {
                "available_modes": [],
                "embedded": True,
                "reason": reason,
            },
        }
    ]
    state["expected_profile"] = {
        "model_id": "qwen4-35b",
        "mode_id": "tiered",
        "context_tokens": 65536,
        "features": [],
        "mtp": False,
    }
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent_url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page()
                await page.goto(f"{agent_url.rstrip('/')}/setup/model")
                await expect(
                    page.get_by_text("Qwen4-35B-A3B UD-Q8_K_XL", exact=True)
                ).to_be_visible()
                await page.get_by_role(
                    "button", name="Configure memory and context"
                ).click()
                switch = page.get_by_role(
                    "switch", name="Multi-token prediction (MTP)"
                )
                await expect(switch).to_have_attribute("aria-disabled", "true")
                await expect(switch).to_have_attribute("aria-checked", "false")
                await expect(page.get_by_text(reason, exact=True)).to_be_visible()
                await expect(page.get_by_role("spinbutton")).to_have_value("65536")

                # Even an explicit mtp=1 query parameter must keep MTP disabled and off.
                await page.goto(
                    f"{agent_url.rstrip('/')}/setup/runtime?model=qwen4-35b&mode=tiered&mtp=1"
                )
                await expect(switch).to_have_attribute("aria-disabled", "true")
                await expect(switch).to_have_attribute("aria-checked", "false")
                await page.get_by_role("button", name="Continue", exact=True).click()
                await page.get_by_role(
                    "button", name="Continue with chat only", exact=True
                ).click()
                await expect(
                    page.get_by_role("button", name="Download and start")
                ).to_be_visible()
                await expect(
                    page.get_by_text("Multi-token prediction (MTP)", exact=True)
                ).to_have_count(0)
            finally:
                await browser.close()


async def test_cancelled_startup_shows_its_final_download_queue(tmp_path, core_http):
    base_url, _, jobs, _ = core_http
    jobs["load-1"] = {
        **ACTIVITY,
        "phase": "downloading",
        "state": "cancelled",
        "files": [{"name": "test.gguf", "size_bytes": 1000, "state": "interrupted"}],
    }
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent_url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page()
                await page.goto(f"{agent_url.rstrip('/')}/startup?job=load-1")
                await expect(page).to_have_url(
                    re.compile(r"/settings/activity\?job=load-1&follow=1$")
                )
                await expect(page.get_by_text("Core startup cancelled")).to_be_visible()
                await expect(page.get_by_text("test.gguf")).to_be_visible()
                await expect(
                    page.get_by_text("Interrupted", exact=True)
                ).to_be_visible()
            finally:
                await browser.close()


@pytest.mark.parametrize("restore_failed", [False, True])
async def test_activity_shows_selected_profile_and_stops_native_loading(
    tmp_path, core_http, restore_failed
):
    base_url, state, jobs, _ = core_http
    job = jobs["load-1"] = {
        **ACTIVITY,
        "model_name": "Qwen4 35B",
        "profile": {**PROFILE, "mtp": True, "features": ["vision"]},
        "allowed_actions": ["cancel"],
    }
    state.update(state="starting", job_id="load-1")
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent_url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page(viewport={"width": 390, "height": 844})
                await page.goto(f"{agent_url.rstrip('/')}/startup?job=load-1")
                profile = page.locator(".core-startup-profile")
                await expect(profile.get_by_text("Fully in VRAM")).to_be_visible()
                await expect(profile.get_by_text("4,096 tokens")).to_be_visible()
                await expect(profile.get_by_text("Enabled", exact=True)).to_be_visible()
                await expect(
                    profile.get_by_text("Analyze images in chat", exact=True)
                ).to_be_visible()
                steps = page.get_by_role("list", name="Startup checklist").get_by_role(
                    "listitem"
                )
                await expect(steps.nth(1)).to_contain_text("Done")
                await expect(steps.nth(4)).to_have_attribute("aria-current", "step")
                await expect(steps.nth(5)).to_contain_text("Pending")
                await page.get_by_role("button", name="Stop model loading").click()
                await expect(page.get_by_text("Cancelling", exact=True)).to_be_visible()
                assert job["state"] == "cancelling"
                job["state"] = "cancelled"
                if restore_failed:
                    error = {
                        "code": "WORKER_RESTORE_FAILED",
                        "message": "Core could not restore the previous worker.",
                    }
                    job["error"] = error
                    state.update(
                        state="error", job_id=None, error=error, saved_profile=PROFILE
                    )
                    await expect(
                        page.get_by_text(error["message"], exact=True)
                    ).to_be_visible()
                    await expect(
                        page.get_by_role("button", name="Retry saved profile")
                    ).to_be_visible()
                else:
                    state.update(state="empty", job_id=None)
                await expect(page.get_by_text("Core startup cancelled")).to_be_visible()
                await expect(steps.nth(4)).to_contain_text("Stopped")
                assert await page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
            finally:
                await browser.close()


@pytest.mark.parametrize("installed", [False, True], ids=["empty", "downloaded"])
async def test_startup_gate_remounts_and_settings_are_separate(
    tmp_path, core_http, installed
):
    base_url, state, jobs, catalog = core_http
    catalog["models"][0]["installed"] = installed
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent_url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                browser_page = await browser.new_page(
                    viewport={"width": 390, "height": 844}
                )
                await browser_page.goto(agent_url)
                await expect(browser_page.get_by_text("Test model")).to_be_visible()
                await expect(
                    browser_page.get_by_role("radio", name="Test model", exact=False)
                ).to_be_checked()
                await expect(
                    browser_page.locator('nav [aria-current="step"]')
                ).to_have_text("Chat model")
                await expect(
                    browser_page.get_by_role(
                        "group", name="Startup profile"
                    ).get_by_text("Review", exact=True)
                ).to_have_attribute("aria-disabled", "true")
                assert await browser_page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                await browser_page.get_by_role(
                    "button", name="Configure memory and context", exact=True
                ).click()
                await expect(
                    browser_page.get_by_text("Estimated maximum · 8,192 tokens")
                ).to_be_visible()
                await browser_page.get_by_role(
                    "button", name="Continue", exact=True
                ).click()
                await expect(
                    browser_page.get_by_text("Analyze images in chat")
                ).to_be_visible()
                await browser_page.get_by_role(
                    "button", name="Continue with chat only"
                ).click()
                await browser_page.get_by_role(
                    "button", name="Start model" if installed else "Download and start"
                ).click()
                await expect(
                    browser_page.get_by_text("Opening model weights")
                ).to_be_visible()
                await expect(
                    browser_page.get_by_role("heading", name="Activity")
                ).to_be_visible()
                settings = browser_page.get_by_role(
                    "navigation", name="System settings sections"
                )
                await expect(settings.locator('[aria-current="page"]')).to_have_text(
                    "Activity"
                )
                await expect(
                    settings.get_by_role("group", name="Startup profile")
                ).to_have_count(0)
                await browser_page.get_by_role(
                    "link", name="Client", exact=True
                ).click()
                back_to_activity = browser_page.get_by_role(
                    "link", name="Back to activity"
                )
                await expect(back_to_activity).to_have_attribute(
                    "href", re.compile(r"/settings/activity\?job=load-1")
                )
                await back_to_activity.click()
                await expect(browser_page).to_have_url(
                    re.compile(r"/settings/activity\?job=load-1&follow=1$")
                )
                await browser_page.reload()
                await expect(
                    browser_page.get_by_text("Opening model weights")
                ).to_be_visible()
                await expect(
                    browser_page.get_by_role("button", name="Open chat")
                ).to_have_count(0)
                jobs["load-1"] = {
                    **ACTIVITY,
                    "state": "completed",
                    "phase": "completed",
                }
                state.update(
                    state="ready",
                    chat_ready=True,
                    job_id=None,
                    saved_profile=PROFILE,
                    active_profile=ACTIVE_PROFILE,
                )
                await expect(browser_page.locator(".lm-header")).to_be_visible()
                draft = browser_page.locator(".chat-input-textarea textarea")
                await draft.fill("Keep this draft")
                await browser_page.locator(
                    '.lm-header button:has(i:text-is("tune"))'
                ).click()
                await expect(
                    browser_page.get_by_role("link", name="Startup profile", exact=True)
                ).to_be_visible()
                await browser_page.get_by_role(
                    "link", name="Client", exact=True
                ).click()
                await expect(
                    browser_page.get_by_text("Defaults for conversations in Agent.")
                ).to_be_visible()
                assert await browser_page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                await browser_page.get_by_role("link", name="Back to chat").click()
                await expect(draft).to_have_value("Keep this draft")
                active = state["active_profile"]
                state.update(
                    boot_id="boot-2",
                    state="starting",
                    chat_ready=False,
                    active_profile=None,
                    saved_profile=PROFILE,
                    job_id="restore-2",
                    activation_job={
                        **ACTIVITY,
                        "id": "restore-2",
                        "kind": "restore",
                        "phase": "registering_image",
                        "model_name": "Qwen4-35B-A3B",
                        "profile": {**PROFILE, "mode_id": "tiered"},
                        "startup_phases": [
                            "opening_model",
                            "registering_embeddings",
                            "registering_image",
                            "initializing_runtime",
                            "ready",
                        ],
                        "elapsed_seconds": 87,
                        "progress": {
                            "percent": 66.7,
                            "unit": "milestones",
                            "eta_seconds": 4,
                            "elapsed_seconds": 7,
                        },
                    },
                )
                checklist = browser_page.get_by_role("list", name="Startup checklist")
                await expect(
                    checklist.locator('[aria-current="step"]')
                ).to_contain_text("Register Qwen Image for on-demand loading")
                await expect(
                    checklist.locator('[data-state="done"]').get_by_text(
                        "Register EmbeddingGemma for on-demand loading"
                    )
                ).to_be_visible()
                await expect(
                    checklist.get_by_text("Open Qwen4-35B-A3B chat weights")
                ).to_be_visible()
                await expect(
                    checklist.locator('[data-state="pending"]').get_by_text(
                        "Allocate chat memory and prepare the expert cache"
                    )
                ).to_be_visible()
                state["activation_job"]["phase"] = "initializing_runtime"
                await expect(
                    browser_page.get_by_text("Initializing the inference session")
                ).to_be_visible()
                await expect(
                    browser_page.get_by_text("7 s elapsed", exact=False)
                ).to_be_visible()
                await expect(
                    browser_page.get_by_text(
                        "66.7% of native startup milestones", exact=False
                    )
                ).to_be_visible()
                await expect(
                    browser_page.get_by_text(
                        "About 4 s remaining, based on a previous load", exact=False
                    )
                ).to_be_visible()
                await expect(
                    browser_page.get_by_role("button", name="Open chat")
                ).to_have_count(0)
                await expect(draft).to_have_count(0)
                state.update(
                    state="ready",
                    chat_ready=True,
                    job_id=None,
                    activation_job=None,
                    active_profile={**active, "runtime_id": "worker-2"},
                )
                await expect(draft).to_have_value("Keep this draft")
            finally:
                await browser.close()


async def test_failed_activation_stays_visible_when_previous_model_is_restored(
    tmp_path, core_http
):
    base_url, state, jobs, _ = core_http
    error = {
        "code": "WORKER_START_FAILED",
        "message": "The new profile could not load.",
    }
    jobs["load-1"] = {**ACTIVITY, "state": "failed", "error": error}
    state.update(
        state="ready",
        chat_ready=True,
        active_profile=ACTIVE_PROFILE,
        saved_profile=PROFILE,
        error=error,
    )
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent_url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page()
                await page.goto(f"{agent_url}/startup?job=load-1")
                await expect(page.get_by_text(error["message"])).to_be_visible()
                await expect(page.locator(".lm-header")).to_have_count(0)
                await page.get_by_role("button", name="Open chat").click()
                await expect(page.locator(".lm-header")).to_be_visible()
            finally:
                await browser.close()


async def test_agent_opened_before_core_follows_the_restore(tmp_path, core_http):
    base_url, state, jobs, _ = core_http
    state["reachable"] = False
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent_url:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page()
                await page.goto(agent_url)
                await expect(
                    page.get_by_role("heading", name="Connect to Core")
                ).to_be_visible()
                jobs["load-1"] = {**ACTIVITY, "kind": "restore"}
                state.update(
                    reachable=True,
                    state="starting",
                    saved_profile=PROFILE,
                    job_id="load-1",
                )
                await expect(page.get_by_text("Opening model weights")).to_be_visible()
                await expect(page.get_by_text("Core connected")).to_be_visible()
                await expect(page.locator(".lm-header")).to_have_count(0)
                activity = await browser.new_page()
                await activity.goto(f"{agent_url}/settings/activity")
                await expect(
                    activity.get_by_text("Opening model weights", exact=True)
                ).to_have_count(1)
                back = activity.get_by_role("link", name="Back to chat")
                await expect(back).to_be_hidden()
                jobs["load-1"] = {
                    **jobs["load-1"],
                    "state": "completed",
                    "phase": "completed",
                }
                state.update(
                    state="ready",
                    chat_ready=True,
                    active_profile=ACTIVE_PROFILE,
                    job_id=None,
                )
                await expect(page.locator(".lm-header")).to_be_visible()
                await expect(
                    activity.get_by_role("heading", name="Activity")
                ).to_be_visible()
                await expect(
                    activity.get_by_text("Restore startup profile · test")
                ).to_be_visible()
                await expect(
                    activity.get_by_text("Completed", exact=True)
                ).to_be_visible()
                await expect(back).to_be_visible()
                await expect(activity).to_have_url(re.compile(r"/settings/activity$"))
            finally:
                await browser.close()


@pytest.mark.parametrize(
    ("width", "theme"), [(1100, "dark"), (390, "light")], ids=["desktop", "mobile"]
)
async def test_settings_navigation_and_setup_layout(tmp_path, core_http, width, theme):
    base_url, state, _, catalog = core_http
    model = catalog["models"][0]
    model["installed"] = True
    catalog["models"].append(
        {
            **model,
            "id": "stream",
            "name": "Streaming model",
            "installed": False,
            "modes": [
                {
                    **model["modes"][0],
                    "mode_id": "ssd",
                    "label": "SSD streaming",
                    "recommended_context_tokens": 2048,
                    "estimated_max_context_tokens": 4096,
                },
                *model["modes"],
            ],
        }
    )
    state.update(
        state="ready",
        chat_ready=True,
        saved_profile=PROFILE,
        active_profile={**ACTIVE_PROFILE, "available_features": ["images"]},
    )
    environment = {"BASE_URL": base_url, "API_KEY": "", "PYTHON_DOTENV_DISABLED": "1"}
    with BrowserTestServer(tmp_path / "agent", environment=environment) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                page = await browser.new_page(
                    viewport={"width": width, "height": 844},
                    has_touch=width == 390,
                )
                await page.add_init_script(
                    f"localStorage.setItem('exmekh-theme', '{theme}')"
                )
                await page.goto(agent)
                await page.locator('.lm-header button:has(i:text-is("tune"))').click()
                settings = page.get_by_role(
                    "navigation", name="System settings sections"
                )
                groups = page.get_by_role("navigation", name="System settings groups")
                await expect(groups.locator('[aria-current="page"]')).to_have_text(
                    "Server"
                )
                await expect(settings.locator('[aria-current="page"]')).to_have_text(
                    "Server"
                )
                await expect(settings.get_by_text("Conversations")).to_have_count(0)
                await groups.get_by_role("link", name="Client", exact=True).click()
                await expect(groups.locator('[aria-current="page"]')).to_have_text(
                    "Client"
                )
                await expect(
                    settings.get_by_role("link", name="Temporary files")
                ).to_be_visible()
                await expect(settings.get_by_text("Models")).to_have_count(0)
                await groups.get_by_role("link", name="Server", exact=True).click()
                profile_menu = settings.get_by_role(
                    "link", name="Startup profile", exact=True
                )
                await expect(profile_menu).to_have_attribute("aria-expanded", "false")
                await expect(profile_menu.locator(".q-icon")).to_have_text(
                    "chevron_right"
                )
                await expect(
                    settings.get_by_role("link", name="Features", exact=True)
                ).to_have_count(0)
                await profile_menu.click()
                await expect(
                    settings.locator(".core-setup-parent .q-icon")
                ).to_have_text("expand_more")
                steps = settings.get_by_role("group", name="Startup profile")
                await expect(steps.locator('[aria-current="step"]')).to_have_text(
                    "Chat model"
                )
                await steps.get_by_role(
                    "link", name="Memory and context", exact=True
                ).click()
                await expect(
                    page.get_by_role("spinbutton", name="Context tokens")
                ).to_have_value("4096")
                for label in ("Server", "Connection", "Models", "Activity"):
                    await expect(
                        settings.get_by_role("link", name=label, exact=True)
                    ).to_be_visible()
                await expect(steps.locator('[aria-current="step"]')).to_have_text(
                    "Memory and context"
                )
                await settings.get_by_role("link", name="Models", exact=True).click()
                await expect(steps).to_have_count(0)
                await expect(page.get_by_role("tab")).to_have_count(0)
                model_row = page.locator(".core-item").filter(has_text="Test model")
                await expect(
                    model_row.get_by_text("In use", exact=True)
                ).to_be_visible()
                await expect(
                    model_row.get_by_role("button", name="Remove")
                ).to_be_disabled()
                await expect(
                    model_row.get_by_role("link", name="Use model")
                ).to_have_count(0)
                streaming = page.locator(".core-item").filter(
                    has_text="Streaming model"
                )
                await expect(
                    streaming.get_by_role("button", name="Download")
                ).to_be_visible()
                await expect(
                    streaming.get_by_role("link", name="Use model")
                ).to_have_count(0)
                assert await page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                model_contrast = await page.locator(".core-console").evaluate(PROBE)
                assert not [
                    item
                    for item in model_contrast["findings"]
                    if item["status"] == "NOT PASS"
                ], model_contrast["findings"]
                await page.goto(f"{agent}/settings/features")
                await expect(steps.locator('[aria-current="step"]')).to_have_text(
                    "Optional features"
                )
                await expect(
                    settings.get_by_role("link", name="Features", exact=True)
                ).to_have_count(0)
                await settings.get_by_role("link", name="Activity", exact=True).click()
                await expect(page.get_by_text("No recent activity.")).to_be_visible()
                await settings.get_by_role("link", name="Server", exact=True).click()
                await expect(
                    page.get_by_role("link", name="Reconfigure startup")
                ).to_have_count(0)
                await expect(profile_menu).to_have_css("text-decoration-line", "none")
                await profile_menu.click()

                heading = page.get_by_role("heading", name="Choose your chat model")
                await expect(heading).to_be_visible()
                await expect(steps.locator('[aria-current="step"]')).to_have_text(
                    "Chat model"
                )
                await expect(
                    settings.get_by_text("Startup profile", exact=True)
                ).to_be_visible()
                await expect(
                    steps.get_by_role("link", name="Review", exact=True)
                ).to_be_visible()
                await expect(groups.locator('[aria-current="page"]')).to_have_text(
                    "Server"
                )
                assert await page.evaluate("window.exmekhTheme.mode") == theme
                assert await page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                await page.wait_for_function(
                    """mobile => {
                        const nav = document.querySelector('.core-navigation');
                        const heading = document.querySelector('.core-heading');
                        if (!nav || !heading) return false;
                        const sidebar = nav.getBoundingClientRect();
                        const content = heading.getBoundingClientRect();
                        return mobile ? sidebar.bottom <= content.top : sidebar.right <= content.left;
                    }""",
                    arg=width == 390,
                )

                installed = page.get_by_role("radio", name=re.compile("^Test model"))
                await expect(installed).to_be_checked()
                await installed.press("ArrowDown")
                await expect(
                    page.get_by_role("radio", name=re.compile("^Streaming model"))
                ).to_be_checked()
                next_step = page.get_by_role(
                    "button", name="Configure memory and context"
                )
                await expect(next_step).to_be_enabled()
                button_box = await next_step.bounding_box()
                assert button_box and button_box["height"] >= 44
                contrast = await page.locator(".core-console").evaluate(PROBE)
                assert contrast["checked"] > 0
                assert not [
                    item
                    for item in contrast["findings"]
                    if item["status"] == "NOT PASS"
                ], contrast["findings"]
                await page.screenshot(
                    path=tmp_path / "model-selection.png", full_page=True
                )
                memory_step = steps.get_by_role("link", name="Memory and context")
                await expect(memory_step).to_have_attribute(
                    "href", re.compile(r"model=stream")
                )
                await memory_step.click()
                await expect(steps.locator('[aria-current="step"]')).to_have_text(
                    "Memory and context"
                )
                await expect(
                    page.get_by_text("Estimated maximum · 4,096 tokens", exact=False)
                ).to_be_visible()
                context = page.get_by_role("spinbutton", name="Context tokens")
                await expect(context).to_have_value("2048")
                presets = page.get_by_role("group", name="Quick context sizes")
                await expect(presets.get_by_role("button")).to_have_text(["4K", "2K"])
                await expect(
                    page.get_by_text(
                        "Recommended: 2,048 tokens · Maximum: 4,096 tokens", exact=True
                    )
                ).to_be_visible()
                await context.fill("4097")
                await expect(steps.get_by_text("Review", exact=True)).to_have_attribute(
                    "aria-disabled", "true"
                )
                await page.get_by_role("button", name="Continue", exact=True).click()
                await expect(
                    page.get_by_text("Enter a whole number from 1 to 4,096 tokens.")
                ).to_be_visible()
                await presets.get_by_role("button", name="Use 2,048 tokens").click()
                await expect(context).to_have_value("2048")
                modes = page.get_by_role("radiogroup", name="Memory mode")
                vram_mode = modes.get_by_role(
                    "radio", name=re.compile("^Fully in VRAM")
                )
                ssd_mode = modes.get_by_role("radio", name=re.compile("^SSD streaming"))
                await vram_mode.click()
                await expect(context).to_have_value("4096")
                await expect(presets.get_by_role("button")).to_have_text(["4K", "8K"])
                await ssd_mode.click()
                await expect(context).to_have_value("2048")
                await expect(presets.get_by_role("button")).to_have_text(["4K", "2K"])
                await context.fill("3000")
                await vram_mode.click()
                await expect(context).to_have_value("3000")
                await steps.get_by_role("link", name="Optional features").click()
                await expect(steps.locator('[aria-current="step"]')).to_have_text(
                    "Optional features"
                )
                vision = page.get_by_role("checkbox", name="Analyze images in chat")
                await vision.click()
                await steps.get_by_role("link", name="Memory and context").click()
                await expect(context).to_have_value("3000")
                await steps.get_by_role("link", name="Optional features").click()
                await expect(vision).to_be_checked()
                await settings.get_by_role(
                    "link", name="Connection", exact=True
                ).click()
                await page.get_by_role(
                    "button", name="Verify and save connection"
                ).click()
                await expect(
                    page.get_by_text("Connection verified and saved.")
                ).to_be_visible()
                settings_file = tmp_path / "agent" / ".env"
                assert (
                    f"EXMEKH_AGENT_PORT={agent.rsplit(':', 1)[1]}"
                    in settings_file.read_text()
                )
                await expect(settings.locator('[aria-current="page"]')).to_have_text(
                    "Connection"
                )
            finally:
                await browser.close()


async def test_inventory_tracks_the_running_chat_model(tmp_path, core_http):
    base_url, state, _, catalog = core_http
    model = catalog["models"][0]
    model["installed"] = True
    catalog["models"].append(
        {**model, "id": "other", "name": "Other chat model", "removable": True}
    )
    catalog["profile"] = PROFILE
    state.update(
        state="ready",
        chat_ready=True,
        saved_profile=PROFILE,
        active_profile=ACTIVE_PROFILE,
    )
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page()
                await page.goto(f"{agent.rstrip('/')}/settings/models")
                test_model = page.locator(".core-item").filter(has_text="Test model")
                other_model = page.locator(".core-item").filter(
                    has_text="Other chat model"
                )
                action = "Use model"
                await expect(test_model.get_by_role("link", name=action)).to_have_count(
                    0
                )
                await expect(
                    test_model.get_by_role("button", name="Remove")
                ).to_be_disabled()
                remove_other = other_model.get_by_role("button", name="Remove")
                await expect(remove_other).to_be_enabled()
                await expect(remove_other.locator(".q-icon")).to_have_text(
                    "delete_outline"
                )
                await expect(
                    other_model.get_by_role("link", name=action)
                ).to_have_attribute("href", re.compile(r"model=other"))

                state["active_profile"] = {**ACTIVE_PROFILE, "model_id": "other"}
                await expect(
                    other_model.get_by_text("In use", exact=True)
                ).to_be_visible()
                await expect(remove_other).to_be_disabled()
                await expect(
                    other_model.get_by_role("link", name=action)
                ).to_have_count(0)
                configure_saved = test_model.get_by_role("link", name=action)
                await expect(configure_saved).to_have_attribute(
                    "href", re.compile(r"tokens=4096")
                )

                state.update(state="error", chat_ready=False)
                await expect(
                    other_model.get_by_role("link", name=action)
                ).to_be_enabled()
                await configure_saved.click()
                await expect(
                    page.get_by_role("spinbutton", name="Context tokens")
                ).to_have_value("4096")
            finally:
                await browser.close()


async def test_inventory_updates_the_same_row_when_download_finishes(
    tmp_path, core_http
):
    base_url, _, _, catalog = core_http
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            try:
                page = await browser.new_page()
                await page.goto(f"{agent.rstrip('/')}/settings/models")
                row = page.locator(".core-item").filter(has_text="Test model")
                await expect(row.get_by_text("Available to download")).to_be_visible()
                await expect(
                    page.get_by_role("button", name="Download")
                ).to_be_visible()
                catalog["models"][0].update(installed=True, removable=True)
                await expect(
                    row.get_by_text("Already downloaded", exact=True)
                ).to_be_visible()
                await expect(row.get_by_role("link", name="Use model")).to_be_visible()
                await expect(row.get_by_role("button", name="Remove")).to_be_enabled()
                await expect(row.get_by_role("button", name="Download")).to_have_count(
                    0
                )
                await expect(row).to_have_count(1)
            finally:
                await browser.close()


async def test_failed_restore_offers_retry_and_keeps_chat_blocked(tmp_path, core_http):
    base_url, state, jobs, _ = core_http
    state.update(
        state="error",
        saved_profile=PROFILE,
        error={
            "code": "ARTIFACT_MISSING",
            "message": "Place the expected file on Core and retry.",
        },
    )
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                page = await browser.new_page()
                await page.goto(agent)
                await expect(
                    page.get_by_text("Place the expected file on Core and retry.")
                ).to_be_visible()
                await expect(
                    page.get_by_role("button", name="Open chat")
                ).to_have_count(0)
                await page.get_by_role("button", name="Retry saved profile").click()
                await expect(
                    page.get_by_role("progressbar", name="Opening model weights")
                ).to_be_visible()
                await expect(page.locator(".chat-input-textarea")).to_have_count(0)
                jobs["load-1"] = {
                    **jobs["load-1"],
                    "state": "completed",
                    "phase": "completed",
                }
                state.update(
                    state="ready",
                    chat_ready=True,
                    active_profile=ACTIVE_PROFILE,
                    job_id=None,
                )
                await expect(
                    page.locator(".chat-input-textarea textarea")
                ).to_be_visible()
            finally:
                await browser.close()


async def test_expired_plan_can_be_reviewed_and_applied_again(tmp_path, core_http):
    base_url, state, _, catalog = core_http
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                page = await browser.new_page()
                await page.goto(
                    f"{agent}/setup/review?model=test&mode=vram&tokens=4096"
                )
                apply = page.get_by_role("button", name="Download and start")
                await expect(apply).to_be_visible()
                catalog["models"][0]["installed"] = True
                state["revision"] += 1
                await apply.click()
                await expect(apply).to_be_hidden()
                await page.get_by_role("button", name="Review updated profile").click()
                await expect(
                    page.get_by_text("4,096 tokens", exact=True)
                ).to_be_visible()
                await page.get_by_role("button", name="Start model").click()
                await expect(
                    page.get_by_role("progressbar", name="Opening model weights")
                ).to_be_visible()
            finally:
                await browser.close()


async def test_model_row_keeps_the_controls_for_a_paused_download(tmp_path, core_http):
    base_url, _, jobs, _ = core_http
    jobs["download"] = {
        **ACTIVITY,
        "id": "download",
        "kind": "download",
        "state": "paused",
        "phase": "downloading",
        "allowed_actions": ["resume"],
    }
    jobs["import"] = {
        **ACTIVITY,
        "id": "import",
        "kind": "import",
        "state": "failed",
        "phase": "verifying",
    }
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                page = await browser.new_page()
                await page.goto(agent)
                await expect(
                    page.get_by_role("button", name="Resume", exact=True)
                ).to_be_visible()
                await expect(
                    page.get_by_role("button", name="Download", exact=True)
                ).to_have_count(0)
            finally:
                await browser.close()


async def test_setup_can_select_a_local_embedding_bundle_pending_verification(
    tmp_path, core_http
):
    base_url, _, _, catalog = core_http
    embeddings = next(
        item for item in catalog["models"][0]["features"] if item["id"] == "embeddings"
    )
    embeddings.update(
        available=True, reason=None, installed=False, size_bytes=4096, missing_bytes=0
    )
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                page = await browser.new_page()
                await page.goto(
                    f"{agent}/setup/features?model=test&mode=vram&tokens=4096"
                )
                checkbox = page.get_by_role(
                    "checkbox", name="Semantic search and embeddings"
                )
                await expect(checkbox).to_be_enabled()
                await expect(
                    page.get_by_text("Available locally · verification required")
                ).to_be_visible()
                await checkbox.click()
                await expect(checkbox).to_be_checked()
            finally:
                await browser.close()


@pytest.mark.parametrize("gemma_available", [True, False])
async def test_agent_menu_selects_optional_models_for_streamed_flash(
    tmp_path, core_http, gemma_available
):
    base_url, state, _, catalog = core_http
    profile = {**ACTIVE_PROFILE, "model_id": "flash", "mode_id": "tiered"}
    state.update(state="ready", chat_ready=True, active_profile=profile)
    model = catalog["models"][0]
    model.update(id="flash", name="Flash Next")
    model["modes"][0].update(mode_id="tiered", label="CUDA streaming")
    for feature in model["features"]:
        feature.update(available=True, reason=None, available_modes=["tiered"])

    if not gemma_available:
        model["features"][-1].update(
            available=False,
            reason="Gemma media asset is unavailable",
            available_modes=[],
        )

    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                page = await browser.new_page()
                await page.goto(agent)
                await page.get_by_role("button", name="Chat agent settings").click()
                await page.get_by_role("checkbox", name="Qwen Image 2.1 Turbo").click()
                gemma = page.get_by_role("checkbox", name="Google EmbeddingGemma 2")
                if gemma_available:
                    await gemma.click()
                else:
                    await expect(gemma).to_be_disabled()
                await page.get_by_role(
                    "button", name="Review optional features"
                ).click()
                await expect(page).to_have_url(re.compile(r"/setup/features\?"))
                settings = page.get_by_role(
                    "navigation", name="System settings sections"
                )
                await expect(
                    settings.get_by_role("link", name="Server", exact=True)
                ).to_be_visible()
                await expect(
                    settings.get_by_role("group", name="Startup profile").locator(
                        '[aria-current="step"]'
                    )
                ).to_have_text("Optional features")
                await expect(
                    page.get_by_role("checkbox", name="Generate and edit images")
                ).to_be_checked()
                gemma = page.get_by_role(
                    "checkbox", name="Semantic search and embeddings"
                )
                if gemma_available:
                    await expect(gemma).to_be_checked()
                else:
                    await expect(gemma).to_be_disabled()
            finally:
                await browser.close()


@pytest.mark.parametrize("manual", [False, True], ids=["empty-core", "manual-server"])
async def test_startup_reconnects_when_the_server_mode_changes(
    tmp_path, core_http, manual
):
    base_url, state, _, _ = core_http
    state.update(state="ready", chat_ready=True, active_profile=ACTIVE_PROFILE)
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=get_edge_executable()
            )
            try:
                page = await browser.new_page()
                await page.goto(agent)
                chat = page.locator(".chat-input-textarea textarea")
                await expect(chat).to_be_visible()
                state.update(reachable=False)
                await expect(
                    page.get_by_text("Reconnecting to Core", exact=True)
                ).to_be_visible()
                await expect(chat).to_have_count(0)
                await page.get_by_role("link", name="Connection settings").click()
                await expect(
                    page.get_by_role("heading", name="Connect to Core")
                ).to_be_visible()
                await page.get_by_role("link", name="Back to activity").click()
                await expect(
                    page.get_by_text("Reconnecting to Core", exact=True)
                ).to_be_visible()
                state.update(
                    reachable=True,
                    boot_id="boot-2",
                    state="empty",
                    chat_ready=False,
                    active_profile=None,
                    manual=manual,
                )
                if manual:
                    await expect(chat).to_be_visible()
                    await page.goto(f"{agent}/settings/activity")
                    await expect(
                        page.get_by_text("External provider", exact=True)
                    ).to_be_visible()
                    await expect(
                        page.get_by_text(
                            "Operations are available for managed Core servers."
                        )
                    ).to_be_visible()
                    await expect(page.get_by_text("Core disconnected")).to_have_count(0)
                else:
                    await expect(
                        page.get_by_role("heading", name="Choose your chat model")
                    ).to_be_visible()
                    await expect(chat).to_have_count(0)
            finally:
                await browser.close()


async def test_settings_navigation_shows_skeletons_and_disconnected_server(
    tmp_path, core_http
):
    base_url, state, _, _ = core_http
    state.update(
        state="ready",
        chat_ready=True,
        saved_profile=PROFILE,
        active_profile=ACTIVE_PROFILE,
    )
    with BrowserTestServer(tmp_path, environment={"BASE_URL": base_url}) as agent:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch()
            page = await browser.new_page(viewport={"width": 390, "height": 844})

            async def delay(route):
                await asyncio.sleep(0.25)
                await route.continue_()

            async def observe_outgoing_page():
                await page.evaluate("""() => {
                    document.addEventListener('click', () => {
                        const skeleton = document.querySelector(
                            '#exmekh-startup, .core-loading-skeleton'
                        );
                        const status = skeleton?.matches('[role=status]')
                            ? skeleton : skeleton?.querySelector('[role=status]');
                        if (status?.getBoundingClientRect().height > 0) {
                            console.info(status.getAttribute('aria-label'));
                        }
                    }, {capture: true, once: true});
                }""")

            try:
                await page.goto(f"{agent}/settings/server")
                await expect(
                    page.get_by_text("Core connected", exact=True)
                ).to_be_visible()
                await expect(
                    page.get_by_role("link", name="Startup profile", exact=True)
                ).to_have_count(1)
                await expect(
                    page.get_by_role("link", name="Change startup profile", exact=True)
                ).to_be_visible()
                await expect(
                    page.get_by_role("link", name="Edit connection", exact=True)
                ).to_be_visible()
                await page.route(f"{agent}/settings/models", delay)
                await observe_outgoing_page()
                async with page.expect_console_message(
                    lambda message: message.text == "Loading settings…"
                ):
                    await page.get_by_role("link", name="Models").click()
                await expect(
                    page.get_by_role("heading", name="Models", level=1, exact=True)
                ).to_be_visible()

                await page.route(f"{agent}/", delay)
                await observe_outgoing_page()
                async with page.expect_console_message(
                    lambda message: message.text == "Loading conversation…"
                ):
                    await page.get_by_role("link", name="Back to chat").click()
                await expect(
                    page.locator(".chat-input-textarea textarea")
                ).to_be_visible()
                await expect(page.locator("#exmekh-startup")).to_have_count(0)

                await page.goto(f"{agent}/settings/agent-files")
                await expect(
                    page.get_by_role("heading", name="Core checkpoints")
                ).to_be_visible()
                await expect(page.get_by_text("File count 2 · 4.0 KB")).to_be_visible()
                await expect(
                    page.get_by_text("Private agent checkpoints", exact=True)
                ).to_be_visible()
                await expect(page.get_by_text("File count 1 · 1.0 KB")).to_be_visible()

                await expect(
                    page.get_by_text("12 recorded disk hits", exact=False)
                ).to_be_visible()
                await page.get_by_role(
                    "spinbutton", name="Maximum disk cache size (MiB, up to 9,216)"
                ).fill("6144")
                await page.get_by_role(
                    "spinbutton", name="Minimum cached prefix (tokens)"
                ).fill("64")
                await page.get_by_role(
                    "button", name="Save checkpoint settings"
                ).click()
                await expect(
                    page.get_by_text(
                        "Settings saved. They apply the next time a model starts."
                    )
                ).to_be_visible()
                await page.reload()
                await expect(
                    page.get_by_role(
                        "spinbutton", name="Maximum disk cache size (MiB, up to 9,216)"
                    )
                ).to_have_value("6144")

                file_limit = page.get_by_role(
                    "switch", name="Limit the number of system prompt checkpoints"
                )
                byte_limit = page.get_by_role(
                    "switch", name="Limit total disk cache size"
                )
                files = page.get_by_role(
                    "spinbutton", name="Maximum system prompt checkpoints"
                )
                budget = page.get_by_role(
                    "spinbutton", name="Maximum disk cache size (MiB, up to 9,216)"
                )
                save = page.get_by_role("button", name="Save checkpoint settings")
                await expect(files).to_have_value("10")
                await files.fill("3")
                await byte_limit.click()
                await expect(budget).to_be_disabled()
                await expect(files).to_be_enabled()
                await save.click()
                await expect(
                    page.get_by_text("Settings saved.", exact=False)
                ).to_be_visible()
                await page.reload()
                await expect(byte_limit).to_have_attribute("aria-checked", "false")
                await expect(files).to_have_value("3")
                await expect(budget).to_have_value("6144")
                await byte_limit.click()
                await file_limit.click()
                await expect(files).to_be_disabled()
                await expect(budget).to_be_enabled()
                await save.click()
                await expect(
                    page.get_by_text("Settings saved.", exact=False)
                ).to_be_visible()
                await page.reload()
                await expect(byte_limit).to_have_attribute("aria-checked", "true")
                await expect(file_limit).to_have_attribute("aria-checked", "false")

                selected_name = f"{'a' * 40}.kv"
                other_name = f"{'b' * 40}.kv"
                selected = f"/var/lib/core/kv/{selected_name}"
                await expect(
                    page.get_by_text(selected_name, exact=True)
                ).to_be_visible()
                await expect(page.get_by_text(other_name, exact=True)).to_be_visible()
                await page.get_by_role(
                    "button", name=f"Remove checkpoint {selected_name}"
                ).click()
                dialog = page.get_by_role("dialog")
                await expect(dialog.get_by_text(selected, exact=True)).to_be_visible()
                await dialog.get_by_role("button", name="Remove", exact=True).click()
                await expect(page.get_by_text(selected_name, exact=True)).to_have_count(
                    0
                )
                await expect(page.get_by_text(other_name, exact=True)).to_be_visible()
                assert await page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )

                state["reachable"] = False
                await page.goto(f"{agent}/settings/server")
                await expect(page.get_by_text("Core disconnected")).to_have_attribute(
                    "data-state", "unavailable"
                )
                alert = page.get_by_role("alert").filter(
                    has_text="Cannot connect to Core"
                )
                await expect(alert).to_be_visible()
                await expect(alert.get_by_text(base_url, exact=True)).to_be_visible()
                await expect(
                    page.get_by_role("link", name="Connection", exact=True)
                ).to_be_visible()
                await expect(
                    page.get_by_role("link", name="Back to chat")
                ).to_have_count(0)
            finally:
                await browser.close()
