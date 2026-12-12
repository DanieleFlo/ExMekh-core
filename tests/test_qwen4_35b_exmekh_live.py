"""Opt-in ExMekh-Lib live compatibility suite for Qwen4-35B-A3B Q8_0.

Set DS4_SUITE_HTTP_URL to a running Qwen4-35B ds4-server-suite /v1 endpoint
(for example started via DS4_MODEL_PROFILE=qwen4-35b ./start-ds4-server.sh --manual).
"""

import os
import threading
import unittest

import httpx
from exmekh_lib.core.models.client import Client
from exmekh_lib.core.models.client_request import ClientRequest
from exmekh_lib.core.models.native_suite import EmbeddingItem, TextContent
from exmekh_lib.core.models.system_message import SystemMessage
from exmekh_lib.core.models.tool import CalledTool, Tool
from exmekh_lib.core.models.tool_message import ToolMessage
from exmekh_lib.core.models.tools import Tools
from exmekh_lib.core.models.user_message import ImagesUserMessage, UserMessage
from exmekh_lib.providers.local import LocalProvider
from httpx2 import Client as HTTPClient
from PIL import Image, ImageDraw, ImageFont

URL = os.getenv("DS4_SUITE_HTTP_URL")
MODEL = os.getenv("DS4_SUITE_LLM_MODEL", "qwen4-35b-a3b")
TIMEOUT = float(os.getenv("DS4_SUITE_HTTP_TIMEOUT_SECONDS", "600"))


def lookup_code(key: str) -> str:
    """Look up a secret verification code by key."""
    return {"alpha": "ORION-741", "beta": "LYRA-902"}.get(key, "UNKNOWN")


def open_diagnostic_skill(target: str) -> str:
    """Open the nested diagnostic skill for the given target."""
    return f"skill_opened:{target}"


def inspect_nested_metric(metric: str) -> str:
    """Inspect a metric inside the nested skill context."""
    return f"metric:{metric}=GREEN-42"


@unittest.skipUnless(URL, "set DS4_SUITE_HTTP_URL for live Qwen4-35B ExMekh-Lib checks")
class Qwen4ExmekhLibLiveTests(unittest.TestCase):
    def _provider(self, *, reasoning_effort: str = "none") -> LocalProvider:
        provider = LocalProvider(
            model=MODEL,
            base_url=URL,
            api_key="local",
            api="responses",
            reasoning_effort=reasoning_effort,
            http_client=HTTPClient(timeout=TIMEOUT),
        )
        self.addCleanup(provider.close)
        return provider

    def test_01_models_contract_and_reasoning_efforts(self):
        response = httpx.get(f"{URL.rstrip('/')}/models", timeout=30)
        self.assertEqual(response.status_code, 200)
        models = {item["id"]: item for item in response.json()["data"]}
        self.assertIn(MODEL, models)
        self.assertEqual(models[MODEL]["owned_by"], "ds4.c")

        for effort in ("none", "low"):
            with self.subTest(effort=effort):
                client = Client(
                    self._provider(reasoning_effort=effort),
                    SystemMessage("Answer concisely with the requested token."),
                )
                reply = client.call(
                    ClientRequest(
                        UserMessage("Reply with exactly the word PONG."),
                        extra={"max_output_tokens": 96 if effort == "low" else 24, "temperature": 0},
                    )
                )
                self.assertIn("PONG", (reply.get_message() or "").upper())

    def test_02_tool_and_nested_skill_roundtrip(self):
        tools = Tools(
            [
                Tool(lookup_code, description="Look up a verification code by key."),
                Tool(
                    open_diagnostic_skill,
                    description="Open the nested diagnostic skill for a target.",
                ),
                Tool(
                    inspect_nested_metric,
                    description="Inspect a metric inside a nested skill.",
                ),
            ]
        )
        client = Client(
            self._provider(reasoning_effort="none"),
            SystemMessage(
                "Call the requested tools in order. Do not invent tool outputs."
            ),
            tools,
        )
        first = client.call(
            ClientRequest(
                UserMessage(
                    "Step 1: call lookup_code with key 'alpha' and remember the result."
                ),
                tool_choice="required",
                extra={"max_output_tokens": 256, "temperature": 0},
            )
        )
        calls = first.get_tool_calls() or []
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].get_name(), "lookup_code")
        result = CalledTool.from_tool_call(
            tools.get_tool("lookup_code"), calls[0]
        ).execute()
        client.add_tool_response(
            ToolMessage(str(result), calls[0].get_id(), calls[0].get_name())
        )

        # Nested tool turn within the same session context.
        second = client.call(
            ClientRequest(
                UserMessage(
                    "Step 2: call inspect_nested_metric with metric 'health', "
                    "then report both codes."
                ),
                tool_choice="required",
                extra={"max_output_tokens": 256, "temperature": 0},
            )
        )
        nested_calls = second.get_tool_calls() or []
        self.assertEqual(len(nested_calls), 1)
        self.assertEqual(nested_calls[0].get_name(), "inspect_nested_metric")
        nested_result = CalledTool.from_tool_call(
            tools.get_tool("inspect_nested_metric"), nested_calls[0]
        ).execute()
        client.add_tool_response(
            ToolMessage(
                str(nested_result),
                nested_calls[0].get_id(),
                nested_calls[0].get_name(),
            )
        )
        final = client.continue_after_tools(
            extra={"max_output_tokens": 96, "temperature": 0}
        )
        text = final.get_message() or ""
        self.assertIn("ORION-741", text)
        self.assertIn("GREEN-42", text)

    def test_03_multimodal_vision_and_embeddings(self):
        provider = self._provider(reasoning_effort="none")
        client = Client(provider, SystemMessage("Describe images accurately in one word."))
        red = Image.new("RGB", (128, 128), color=(230, 20, 20))
        reply = client.call(
            ClientRequest(
                UserMessage(
                    [
                        "What single primary color fills this image? Reply with one word.",
                        ImagesUserMessage([red]),
                    ]
                ),
                extra={"max_output_tokens": 32, "temperature": 0},
            )
        )
        self.assertIn("RED", (reply.get_message() or "").upper())

        suite = client.native_suite()
        response = suite.embeddings(
            [
                EmbeddingItem(content=[TextContent(text="red square geometry")]),
                EmbeddingItem(content=[TextContent(text="crimson rectangle shape")]),
            ],
            dimensions=128,
        )
        self.assertEqual(response["model"], "google/embeddinggemma-2")
        rows = response["data"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(rows[0]["embedding"]), 128)
        self.assertEqual(len(rows[1]["embedding"]), 128)

    def test_05_reads_screenshot_and_compares_chart(self):
        image = Image.new("RGB", (640, 480), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=40)
        draw.text((36, 22), "Report ID: LIMA-729", fill="black", font=font)
        draw.line((55, 390, 590, 390), fill="black", width=4)
        draw.rectangle((125, 260, 255, 387), fill="#4477aa")
        draw.rectangle((385, 135, 515, 387), fill="#4477aa")
        draw.text((120, 410), "Alpha", fill="black", font=font)
        draw.text((385, 410), "Beta", fill="black", font=font)

        client = Client(
            self._provider(), SystemMessage("Answer accurately from the image.")
        )
        response = client.call(
            ClientRequest(
                UserMessage([
                    (
                        "Read the report ID and name the category with the taller bar. "
                        "Use the format ID, CATEGORY."
                    ),
                    ImagesUserMessage([image]),
                ]),
                extra={"max_output_tokens": 64, "temperature": 0},
            )
        )
        answer = (response.get_message() or "").upper()
        self.assertIn("LIMA-729", answer)
        self.assertIn("BETA", answer)
        self.assertNotIn("ALPHA", answer)

    def test_04_cancellation_and_retry_recovery(self):
        # Cancel an in-flight streaming response mid-generation, then verify
        # a subsequent ExMekh-Lib Client retry succeeds cleanly on the same server.
        stream_started = threading.Event()
        with (
            httpx.Client(timeout=TIMEOUT) as http,
            http.stream(
                "POST",
                f"{URL.rstrip('/')}/responses",
                json={
                    "model": MODEL,
                    "input": "Write a 300 word essay about astronomy.",
                    "stream": True,
                    "max_output_tokens": 256,
                    "reasoning": {"effort": "none"},
                },
            ) as response,
        ):
            self.assertEqual(response.status_code, 200)
            for chunk in response.iter_lines():
                if chunk.startswith(("data:", "event:")):
                    stream_started.set()
                    break
        self.assertTrue(stream_started.is_set())

        client = Client(
            self._provider(reasoning_effort="none"),
            SystemMessage("Reply concisely."),
        )
        recovered = client.call(
            ClientRequest(
                UserMessage("Reply with exactly RECOVERED."),
                extra={"max_output_tokens": 24, "temperature": 0},
            )
        )
        self.assertIn("RECOVERED", (recovered.get_message() or "").upper())


if __name__ == "__main__":
    unittest.main(verbosity=2)
