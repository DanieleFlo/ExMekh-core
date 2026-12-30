"""Regression coverage for the headless management HTTP and artifact receipt."""

import hashlib
import http.client
import json
import os
import re
import select
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import product
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from managed_assets import Artifact, PinnedStore, Problem
from managed_catalog import (
    MODELS,
    SUITE_MANIFESTS,
    ModelCatalog,
    modes,
)
from managed_checkpoints import HEADER, CheckpointStore
from managed_hardware import HardwareProbe, cuda_device
from managed_http import ManagedHTTP
from managed_memory import (
    CUDA_RESERVE,
    GIB,
    MODEL_MEMORY,
    PREFILL_ROWS,
    QWEN4_35B_DENSE_RESERVE,
    ReplacementMemory,
    context_bytes,
    max_context,
    prefill_rows,
)
from managed_server import Core, PreparedProfile
from managed_startup import StartupEstimate
from managed_worker import NativeLaunch, NativeModel, NativeWorker, Stopped
from qwen_flash_launcher import (
    FLASH_CUDA_STANDARD,
    QWEN4_35B_CUDA_STANDARD,
)


class ServerFixture:
    def __init__(self, server):
        self.server = server
        self.thread = threading.Thread(target=server.serve_forever)

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    def __exit__(self, *_):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()


class ManagedMemoryTests(unittest.TestCase):
    def cuda_host(self, free=22 * GIB):
        return {
            "backend": "cuda",
            "system": "Linux",
            "execution_device_uuid": "GPU-example",
            "devices": [
                {
                    "compute": "8.6",
                    "uuid": "GPU-example",
                    "total_bytes": 24 * GIB,
                    "free_bytes": free,
                }
            ],
        }

    def test_cuda_limit_is_maximal_and_vision_uses_the_same_budget(self):
        host = self.cuda_host()
        weights = ModelCatalog.model_size("qwen27")
        vision = ModelCatalog.vision_file("qwen27").size
        mode = next(item for item in modes("qwen27", host) if item["mode_id"] == "vram")
        limit = mode["estimated_max_context_tokens"]
        self.assertEqual(mode["recommended_context_tokens"], limit)
        self.assertGreater(limit, 22593)
        budget = host["devices"][0]["free_bytes"] - weights - CUDA_RESERVE
        for tokens, fits in ((limit, True), (limit + 1, False)):
            scores = tokens * 2048 * 4
            self.assertEqual(
                context_bytes("qwen27", "vram", tokens) + scores <= budget, fits
            )
        vision_limit = max_context("qwen27", "vram", host, weights, vision)
        self.assertEqual(vision_limit, limit)
        self.assertEqual(mode["estimated_max_context_tokens_with_vision"], vision_limit)
        self.assertEqual(max_context("qwen27", "vram", self.cuda_host(GIB), weights), 0)
        large = self.cuda_host(128 * GIB)
        large["devices"][0]["total_bytes"] = 128 * GIB
        self.assertEqual(max_context("qwen27", "vram", large, weights, vision), 262144)
        self.assertEqual(max_context("flash", "vram", large, weights), 0)

        profile = {
            "model_id": "qwen27",
            "mode_id": "vram",
            "context_tokens": limit,
            "features": [],
            "mtp": False,
        }
        catalog = ModelCatalog(None, None, suite_store=None, native_stores={})
        catalog.validate(profile, host)
        catalog.validate({**profile, "features": ["vision"]}, host)
        constrained = self.cuda_host(weights + CUDA_RESERVE + vision)
        self.assertGreater(max_context("qwen27", "vram", constrained, weights), 0)
        self.assertEqual(max_context("qwen27", "vram", constrained, weights, vision), 0)
        with self.assertRaisesRegex(Problem, "262,144 tokens"):
            catalog.parse_profile({**profile, "context_tokens": 262145})

    def test_rtx3090_budget_accepts_the_measured_24k_mtp_profile(self):
        host = self.cuda_host(free=23_374_856_192)
        gpu = host["devices"][0]
        gpu["name"] = "NVIDIA GeForce RTX 3090"
        option = next(
            item for item in modes("qwen27", host) if item["mode_id"] == "vram"
        )
        limit = option["estimated_max_context_tokens_with_mtp_and_vision"]
        self.assertGreaterEqual(limit, 24 * 1024)
        self.assertEqual(option["estimated_max_context_tokens_with_mtp"], limit)
        catalog = ModelCatalog(None, None, suite_store=None, native_stores={})
        profile = catalog.parse_profile(
            {
                "model_id": "qwen27",
                "mode_id": "vram",
                "context_tokens": 24 * 1024,
                "features": ["vision"],
                "mtp": True,
            }
        )
        catalog.validate(profile, host)
        with self.assertRaisesRegex(Problem, f"{limit:,} tokens"):
            catalog.validate({**profile, "context_tokens": limit + 1}, host)
        gpu["name"] = "Different GPU"
        with self.assertRaises(Problem):
            catalog.validate(profile, host)

    def test_flash_cuda_streaming_uses_available_vram_and_ram(self):
        host = {**self.cuda_host(), "ram_available_bytes": 24 * GIB}
        weights = ModelCatalog.model_size("flash")
        vision = ModelCatalog.vision_file("flash").size
        option = next(
            item for item in modes("flash", host) if item["mode_id"] == "tiered"
        )
        self.assertEqual(option["estimated_max_context_tokens"], 262144)
        self.assertEqual(option["recommended_context_tokens"], 65536)
        self.assertTrue(option["mtp_default"])
        self.assertEqual(option["estimated_max_context_tokens_with_vision"], 262144)

        host["ram_available_bytes"] = 4 * GIB
        limit = max_context("flash", "tiered", host, weights, vision)
        self.assertEqual(limit, ((2 * GIB) // (13 * 4 * 2048)) * 4)
        host["devices"][0]["free_bytes"] = 6 * GIB
        self.assertEqual(
            max_context("flash", "tiered", host, weights), 0
        )

    def test_qwen4_35b_tiered_budget_mtp_guard_and_launch(self):
        host = {**self.cuda_host(), "ram_available_bytes": 24 * GIB}
        shards = ModelCatalog.model_files("qwen4-35b")
        self.assertEqual(len(shards), 2)
        self.assertEqual(ModelCatalog.model_name("qwen4-35b"), "Qwen4-35B-A3B UD-Q8_K_XL")
        self.assertEqual(
            [shard.path for shard in shards],
            [
                "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
                "Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf",
            ],
        )
        self.assertEqual(
            shards[1].reuse_paths,
            ("Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"),
        )
        self.assertEqual(
            ModelCatalog.model_size("qwen4-35b"), 41651081312 + 21760487616
        )
        # Account for the pinned variant's dense weights, staging and active experts.
        self.assertEqual(
            QWEN4_35B_DENSE_RESERVE, 4_679_062_016 + 320_864_256 + 26_738_688 + GIB // 2
        )
        option = next(
            item for item in modes("qwen4-35b", host) if item["mode_id"] == "tiered"
        )
        self.assertTrue(option["available"])
        self.assertEqual(option["estimated_max_context_tokens"], 262144)
        self.assertEqual(option["recommended_context_tokens"], 65536)
        self.assertEqual(option["estimated_max_context_tokens_with_vision"], 262144)
        self.assertNotIn("estimated_max_context_tokens_with_mtp", option)

        # Boundary assertions: exact VRAM ceiling, threshold monotonicity, and RAM ceiling.
        weights = ModelCatalog.model_size("qwen4-35b")
        boundary_32k = (
            QWEN4_35B_DENSE_RESERVE
            + CUDA_RESERVE
            + context_bytes("qwen4-35b", "tiered", 32768)
        )
        tight_32k_host = {
            **self.cuda_host(boundary_32k),
            "ram_available_bytes": 24 * GIB,
        }
        self.assertEqual(
            max_context("qwen4-35b", "tiered", tight_32k_host, weights), 32768
        )
        # Just below the 65536 (rows=2048) peak must not advertise a larger limit
        # from the rows=1024 segment that would admit an OOM at 65536.
        below_64k_host = {
            **self.cuda_host(
                QWEN4_35B_DENSE_RESERVE
                + CUDA_RESERVE
                + context_bytes("qwen4-35b", "tiered", 65536)
                - 1
            ),
            "ram_available_bytes": 24 * GIB,
        }
        self.assertEqual(
            max_context("qwen4-35b", "tiered", below_64k_host, weights), 65535
        )
        boundary_free = (
            QWEN4_35B_DENSE_RESERVE
            + CUDA_RESERVE
            + context_bytes("qwen4-35b", "tiered", 65536)
        )
        tight_vram_host = {
            **self.cuda_host(boundary_free),
            "ram_available_bytes": 24 * GIB,
        }
        vram_limit = max_context("qwen4-35b", "tiered", tight_vram_host, weights)
        self.assertGreater(vram_limit, 65536)
        vram_budget = boundary_free - QWEN4_35B_DENSE_RESERVE - CUDA_RESERVE
        self.assertLessEqual(
            context_bytes("qwen4-35b", "tiered", 65536), vram_budget
        )
        self.assertLessEqual(
            context_bytes("qwen4-35b", "tiered", vram_limit), vram_budget
        )
        self.assertGreater(
            context_bytes("qwen4-35b", "tiered", vram_limit + 1), vram_budget
        )
        zero_budget_host = {
            **self.cuda_host(QWEN4_35B_DENSE_RESERVE + CUDA_RESERVE),
            "ram_available_bytes": 24 * GIB,
        }
        self.assertEqual(
            max_context("qwen4-35b", "tiered", zero_budget_host, weights), 0
        )
        tight_ram_host = {**self.cuda_host(), "ram_available_bytes": 4 * GIB}
        self.assertEqual(
            max_context("qwen4-35b", "tiered", tight_ram_host, weights),
            ((2 * GIB) // (10 * 4 * 2048)) * 4,
        )

        with tempfile.TemporaryDirectory() as directory:
            media = Path(directory) / "gemma-media.ds4p"
            media.touch()
            catalog = ModelCatalog(None, media, suite_store=None, native_stores={})
            profile = catalog.parse_profile(
                {
                    "model_id": "qwen4-35b",
                    "mode_id": "tiered",
                    "context_tokens": 65536,
                    "features": ["vision", "images", "embeddings"],
                }
            )
            self.assertFalse(profile["mtp"])
            catalog.validate(profile, host)
            catalog.validate({**profile, "features": []}, tight_vram_host)
            with self.assertRaises(Problem) as over_boundary:
                catalog.validate(
                    {**profile, "features": [], "context_tokens": vram_limit + 1},
                    tight_vram_host,
                )
            self.assertEqual(over_boundary.exception.code, "CONTEXT_LIMIT")
            with self.assertRaises(Problem) as mtp_blocked:
                catalog.validate({**profile, "mtp": True}, host)
            self.assertEqual(mtp_blocked.exception.code, "MTP_UNAVAILABLE")

        for tokens, expected_chunk in (
            (32768, "2048"),
            (65536, "2048"),
            (131072, "1024"),
            (262144, "512"),
        ):
            with self.subTest(tokens=tokens):
                profile = ModelCatalog.parse_profile(
                    {
                        "model_id": "qwen4-35b",
                        "mode_id": "tiered",
                        "context_tokens": tokens,
                    }
                )
                launch = NativeLaunch.for_profile(
                    Path("ds4-server"),
                    "cuda",
                    profile,
                    Path(shards[0].path),
                    None,
                    None,
                    Path("kv"),
                )
                self.assertIn("--no-mtp", launch.argv)
                self.assertEqual(
                    launch.argv[launch.argv.index("--prefill-chunk") + 1],
                    expected_chunk,
                )
                self.assertEqual(dict(launch.environment), QWEN4_35B_CUDA_STANDARD)

    def test_mtp_context_limits_and_launch_selection(self):
        catalog = ModelCatalog(None, None, suite_store=None, native_stores={})
        host = self.cuda_host()
        option = next(
            item for item in modes("qwen27", host) if item["mode_id"] == "vram"
        )
        limit = option["estimated_max_context_tokens_with_mtp"]
        combined = option["estimated_max_context_tokens_with_mtp_and_vision"]
        self.assertGreater(combined, 0)
        self.assertEqual(combined, limit)
        self.assertLess(limit, option["estimated_max_context_tokens"])
        profile = catalog.parse_profile(
            {
                "model_id": "qwen27",
                "mode_id": "vram",
                "context_tokens": combined,
                "features": ["vision"],
                "mtp": True,
            }
        )
        catalog.validate(profile, host)
        with self.assertRaisesRegex(Problem, f"{combined:,} tokens"):
            catalog.validate({**profile, "context_tokens": combined + 1}, host)
        with self.assertRaisesRegex(Problem, "whether to enable MTP"):
            catalog.parse_profile({**profile, "mtp": "false"})

        flash = catalog.parse_profile(
            {**profile, "model_id": "flash", "mode_id": "tiered"}
        )
        legacy = catalog.parse_profile(
            {key: value for key, value in flash.items() if key != "mtp"}
        )
        self.assertTrue(legacy["mtp"])
        self.assertEqual(catalog.files_for("flash", "mtp")[1], [])
        flash_host = {**self.cuda_host(12 * GIB), "ram_available_bytes": 24 * GIB}
        tiered = next(
            item for item in modes("flash", flash_host) if item["mode_id"] == "tiered"
        )
        self.assertGreater(tiered["estimated_max_context_tokens_with_mtp"], 0)
        self.assertLess(
            tiered["estimated_max_context_tokens_with_mtp"],
            tiered["estimated_max_context_tokens"],
        )
        for enabled in (True, False):
            configured = catalog.parse_profile({**legacy, "mtp": enabled})
            self.assertIs(configured["mtp"], enabled)
            launch = NativeLaunch.for_profile(
                Path("ds4-server"),
                "cuda",
                configured,
                Path("flash.gguf"),
                None,
                None,
                Path("kv"),
            )
            self.assertEqual("--mtp" in launch.argv, enabled)
            self.assertEqual("--no-mtp" in launch.argv, not enabled)

    def test_flash_streaming_accepts_native_suite_features(self):
        cuda = {**self.cuda_host(), "ram_available_bytes": 24 * GIB}
        metal = {
            "backend": "metal",
            "system": "Darwin",
            "unified_memory": True,
            "ram_bytes": 24 * GIB,
            "ram_available_bytes": 16 * GIB,
            "ram_stream_available_bytes": 16 * GIB,
            "metal": {"working_set_bytes": 18 * GIB, "max_buffer_bytes": 2 * GIB},
        }
        with tempfile.TemporaryDirectory() as directory:
            media = Path(directory) / "gemma-media.ds4p"
            catalog = ModelCatalog(None, media, suite_store=None, native_stores={})
            for host, mode in ((cuda, "tiered"), (metal, "ssd")):
                with self.subTest(mode=mode):
                    profile = {
                        "model_id": "flash",
                        "mode_id": mode,
                        "context_tokens": 8192,
                        "features": ["images"],
                        "mtp": mode == "tiered",
                    }
                    catalog.validate(profile, host)
                    both = {**profile, "features": ["images", "embeddings"]}
                    with self.assertRaisesRegex(Problem, "media asset"):
                        catalog.validate(both, host)
                    media.touch()
                    catalog.validate(both, host)
                    media.unlink()

    def test_managed_launch_preserves_qualified_prefill_and_memory_geometry(self):
        profiles = (
            ("qwen27", "cuda", "vram", 2048, None),
            ("qwen27", "metal", "unified", 64, "64"),
            ("qwen27", "metal", "ssd", 64, "64"),
            ("flash", "cuda", "tiered", 2048, "2048"),
            ("flash", "metal", "ssd", 64, "64"),
        )
        for model, backend, mode, rows, override in profiles:
            with self.subTest(model=model, backend=backend, mode=mode):
                profile = ModelCatalog.parse_profile(
                    {"model_id": model, "mode_id": mode, "context_tokens": 8192}
                )
                launch = NativeLaunch.for_profile(
                    Path("ds4-server"),
                    backend,
                    profile,
                    Path("weights.gguf"),
                    None,
                    None,
                    Path("kv"),
                )
                self.assertEqual(PREFILL_ROWS[mode], rows)
                self.assertIn(f"--{backend}", launch.argv)
                if override is None:
                    self.assertNotIn("--prefill-chunk", launch.argv)
                else:
                    index = launch.argv.index("--prefill-chunk")
                    self.assertEqual(launch.argv[index + 1], override)
                self.assertEqual("--ssd-streaming" in launch.argv, mode == "ssd")
                self.assertEqual("--ssd-streaming-cold" in launch.argv, mode == "ssd")
                self.assertEqual("--warm-weights" in launch.argv, mode == "unified")
                self.assertEqual("--mtp" in launch.argv, mode == "tiered")
                self.assertEqual(
                    dict(launch.environment),
                    FLASH_CUDA_STANDARD if mode == "tiered" else {},
                )

    @patch.dict(os.environ, {"DS4_METAL_HOST_RESERVE_BYTES": str(2 * GIB)})
    def test_metal_resident_and_streaming_use_separate_ram_samples(self):
        host = {
            "backend": "metal",
            "system": "Darwin",
            "unified_memory": True,
            "ram_bytes": 24 * GIB,
            "ram_available_bytes": 20 * GIB,
            "ram_stream_available_bytes": 14 * GIB,
            "metal": {"working_set_bytes": 18 * GIB, "max_buffer_bytes": 2 * GIB},
            "devices": [],
        }
        weights = ModelCatalog.model_size("qwen27")
        resident = max_context("qwen27", "unified", host, weights)
        stream = max_context("qwen27", "ssd", host, weights)
        flash_weights = ModelCatalog.model_size("flash")
        self.assertGreater(resident, 4096)
        self.assertGreater(stream, resident)
        self.assertGreater(max_context("flash", "ssd", host, flash_weights), 8192)
        self.assertEqual(max_context("flash", "unified", host, flash_weights), 0)
        small = {
            **host,
            "ram_bytes": 16 * GIB,
            "ram_available_bytes": 12 * GIB,
            "ram_stream_available_bytes": 9 * GIB,
            "metal": {**host["metal"], "working_set_bytes": 11 * GIB},
        }
        self.assertEqual(max_context("qwen27", "unified", small, weights), 0)
        self.assertGreater(max_context("qwen27", "ssd", small, weights), 0)
        self.assertLess(max_context("qwen27", "ssd", small, weights), stream)
        pressured = {
            **host,
            "ram_available_bytes": 0,
            "ram_stream_available_bytes": GIB,
        }
        self.assertEqual(max_context("qwen27", "unified", pressured, weights), 0)
        self.assertEqual(max_context("qwen27", "ssd", pressured, weights), 0)
        small_buffer = {
            **host,
            "metal": {**host["metal"], "max_buffer_bytes": GIB // 2},
        }
        self.assertEqual(max_context("flash", "ssd", small_buffer, flash_weights), 0)
        large = {
            **host,
            "ram_bytes": 128 * GIB,
            "ram_available_bytes": 110 * GIB,
            "ram_stream_available_bytes": 100 * GIB,
            "metal": {"working_set_bytes": 96 * GIB, "max_buffer_bytes": 2 * GIB},
        }
        self.assertEqual(
            max_context("flash", "ssd", large, flash_weights),
            MODEL_MEMORY["flash"].max_tokens,
        )

    def test_replacement_recovers_only_memory_of_the_worker_on_the_same_gpu(self):
        weights = ModelCatalog.model_size("qwen27")
        profile = ModelCatalog.parse_profile(
            {"model_id": "qwen27", "mode_id": "vram", "context_tokens": 16384}
        )
        resident = weights + context_bytes("qwen27", "vram", profile["context_tokens"])
        cold = self.cuda_host()
        active = self.cuda_host(22 * GIB - resident)
        replacement = ReplacementMemory.observed(
            cold, active, profile, weights, 0, device_bytes=resident
        )
        replacement.credit(active)
        self.assertEqual(active, cold)
        busy = self.cuda_host(21 * GIB - resident)
        replacement.credit(busy)
        self.assertEqual(busy, self.cuda_host(21 * GIB))
        changed = self.cuda_host(GIB)
        changed["devices"][0]["uuid"] = "GPU-other"
        changed["execution_device_uuid"] = "GPU-other"
        replacement.credit(changed, worker_vram=resident)
        self.assertEqual(changed["devices"][0]["free_bytes"], GIB)
        live = self.cuda_host(GIB)
        replacement.credit(live, worker_vram=20 * GIB)
        self.assertEqual(live["devices"][0]["free_bytes"], 21 * GIB)
        warm = self.cuda_host(21 * GIB - resident)
        replacement.credit(warm, device_bytes=resident + GIB)
        self.assertEqual(warm, cold)

    def test_flash_replacement_credits_anonymous_ram_to_the_plan(self):
        profile = ModelCatalog.parse_profile(
            {"model_id": "flash", "mode_id": "tiered", "context_tokens": 65536}
        )
        cold = self.cuda_host()
        active = {
            **self.cuda_host(3 * GIB),
            "ram_bytes": 24 * GIB,
            "ram_available_bytes": 6 * GIB,
        }
        replacement = ReplacementMemory.observed(
            cold, active, profile, ModelCatalog.model_size("flash"), 0
        )
        with (
            patch.object(HardwareProbe, "worker_vram", return_value=18 * GIB),
            patch.object(
                HardwareProbe, "worker_anonymous_ram", return_value=8 * GIB
            ) as ram,
        ):
            replacement.credit(active, *replacement.sample(HardwareProbe, None, 123))
        ram.assert_called_once_with(123)
        self.assertEqual(active["ram_available_bytes"], 14 * GIB)
        self.assertEqual(active["devices"][0]["free_bytes"], 21 * GIB)

    def test_streaming_cache_growth_is_credited_once_in_unified_memory(self):
        profile = ModelCatalog.parse_profile(
            {"model_id": "flash", "mode_id": "ssd", "context_tokens": 4096}
        )
        cold = {
            "devices": [],
            "unified_memory": True,
            "ram_bytes": 24 * GIB,
            "ram_available_bytes": 20 * GIB,
            "ram_stream_available_bytes": 14 * GIB,
        }
        active = {
            **cold,
            "ram_available_bytes": 19 * GIB,
            "ram_stream_available_bytes": 13 * GIB,
        }
        replacement = ReplacementMemory.observed(
            cold, active, profile, ModelCatalog.model_size("flash"), 0, device_bytes=GIB
        )
        warm = {
            **active,
            "ram_available_bytes": 15 * GIB,
            "ram_stream_available_bytes": 9 * GIB,
        }
        replacement.credit(warm, device_bytes=5 * GIB)
        self.assertEqual(warm, cold)
        critical = {**active, "ram_available_bytes": 0, "ram_stream_available_bytes": 0}
        replacement.credit(critical, device_bytes=5 * GIB)
        self.assertEqual(critical["ram_available_bytes"], 0)
        self.assertEqual(critical["ram_stream_available_bytes"], 0)

    def test_worker_memory_probe_accepts_only_positive_device_bytes(self):
        worker = NativeWorker()
        with patch.object(worker, "_request_json", return_value={"device_bytes": GIB}):
            self.assertEqual(worker.device_memory(), GIB)
        with patch.object(worker, "_request_json", return_value={"device_bytes": True}):
            self.assertIsNone(worker.device_memory())
        with patch.object(worker, "_request_json", side_effect=ValueError("older worker")):
            self.assertIsNone(worker.device_memory())

    @patch(
        "managed_hardware.command_output",
        return_value="77, GPU-other, 500\n88, GPU-example, 600\n77, GPU-example, 12000",
    )
    def test_nvml_sample_uses_only_the_managed_pid_and_device(self, _):
        self.assertEqual(HardwareProbe.worker_vram(77, "GPU-example"), 12000 * 2**20)
        self.assertIsNone(HardwareProbe.worker_vram(33, "GPU-example"))

    @patch("managed_hardware.platform.system", return_value="Linux")
    @patch(
        "managed_hardware.Path.read_text",
        return_value="MemTotal: 67108864 kB\nMemAvailable: 50331648 kB\n",
    )
    @patch("managed_hardware.cuda_device_uuid", return_value="GPU-second")
    @patch(
        "managed_hardware.command_output",
        return_value="Large GPU, 49152, 48000, 9.0, GPU-first\n"
        "Selected GPU, 24576, 22528, 8.6, GPU-second",
    )
    def test_cuda_capacity_uses_driver_device_with_multiple_gpus(
        self, _, selected, _meminfo, _system
    ):
        probe = HardwareProbe("auto", ROOT)
        host = probe.snapshot()
        self.assertEqual(len(host["devices"]), 2)
        device = cuda_device(host)
        self.assertEqual(device["uuid"], "GPU-second")
        weights = ModelCatalog.model_size("qwen27")
        limit = max_context("qwen27", "vram", host, weights)
        self.assertEqual(
            limit, max_context("qwen27", "vram", self.cuda_host(), weights)
        )

        active = probe.snapshot()
        cuda_device(active)["free_bytes"] -= 16 * GIB
        profile = ModelCatalog.parse_profile(
            {"model_id": "qwen27", "mode_id": "vram", "context_tokens": 8192}
        )
        replacement = ReplacementMemory.observed(host, active, profile, weights, 0)
        replacement.credit(active, worker_vram=16 * GIB)
        self.assertEqual(active, host)

        selected.return_value = "GPU-first"
        self.assertGreater(
            max_context("qwen27", "vram", probe.snapshot(refresh=True), weights), limit
        )
        selected.return_value = None
        self.assertEqual(
            max_context("qwen27", "vram", probe.snapshot(refresh=True), weights), 0
        )


class ManagedCoreTests(unittest.TestCase):
    def test_native_suite_config_makes_local_images_and_embeddings_plannable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifests = root / "config" / "suite-bundles"
            manifests.mkdir(parents=True)
            native = root / "native-models"
            config = {"version": 1, "models": []}
            media = root / "gemma-media.ds4p"
            for filename in SUITE_MANIFESTS.values():
                spec = json.loads(
                    (ROOT / "config" / "suite-bundles" / filename).read_text()
                )
                for item in spec["files"]:
                    source = native / item["path"]
                    source.parent.mkdir(parents=True, exist_ok=True)
                    payload = item["path"].encode()
                    source.write_bytes(payload)
                    item["bytes"] = len(payload)
                    item["sha256"] = hashlib.sha256(payload).hexdigest()
                (manifests / filename).write_text(json.dumps(spec))
                config["models"].append(
                    {"model": spec["model"], "root": "native-models"}
                )
            config["models"][-1]["media_asset"] = media.name
            config_path = root / "native.json"
            config_path.write_text(json.dumps(config))
            host = {
                "backend": "cuda",
                "system": "Linux",
                "ram_bytes": 64 * 2**30,
                "disk_free_bytes": 100 * 2**30,
                "execution_device_uuid": "GPU-test",
                "devices": [
                    {
                        "uuid": "GPU-test",
                        "compute": "8.6",
                        "free_bytes": 24 * GIB,
                        "total_bytes": 24 * GIB,
                    }
                ],
            }
            profile = {"model_id": "qwen27", "mode_id": "vram", "context_tokens": 512}
            with (
                patch("managed_catalog.ROOT", root),
                patch("managed_suite.ROOT", root),
                patch.object(Core, "host", return_value=host),
            ):
                core = Core(
                    root / "state", root / "models", "cuda", suite_config=config_path
                )
                try:

                    def features():
                        model = next(
                            item
                            for item in core.catalog()["models"]
                            if item["id"] == "qwen27"
                        )
                        return {item["id"]: item for item in model["features"]}

                    self.assertFalse(features()["embeddings"]["available"])
                    self.assertIn("media asset", features()["embeddings"]["reason"])
                    optional = {
                        item["id"]: item for item in core.catalog()["optional_models"]
                    }
                    self.assertTrue(optional["embeddings"]["present"])
                    self.assertFalse(optional["embeddings"]["removable"])
                    self.assertFalse(optional["embeddings"]["active"])
                    media.write_bytes(b"fixture media processor")
                    for feature in ("images", "embeddings"):
                        entry = features()[feature]
                        self.assertTrue(entry["available"])
                        self.assertEqual(entry["missing_bytes"], 0)
                        self.assertFalse(entry["installed"])
                    self.assertEqual(
                        core.plan({**profile, "features": ["images", "embeddings"]})[
                            "missing_bytes"
                        ],
                        core.plan(profile)["missing_bytes"],
                    )
                    (native / "google/embeddinggemma-2/model.safetensors").unlink()
                    self.assertGreater(features()["embeddings"]["missing_bytes"], 0)
                    self.assertEqual(features()["images"]["missing_bytes"], 0)
                    self.assertEqual(
                        features()["embeddings"]["available_modes"], ["vram"]
                    )
                    spec = json.loads(
                        (manifests / SUITE_MANIFESTS["embeddings"]).read_text()
                    )
                    managed_files = [
                        root / "models" / "suite" / item["path"]
                        for item in spec["files"]
                    ]

                    def download(_store, artifact, partial, _offset, _report, _check):
                        partial.write_bytes(artifact.path.encode())

                    with patch.object(
                        PinnedStore, "_download", autospec=True, side_effect=download
                    ):
                        job = core.submit(
                            {"kind": "download", "model_id": "embeddings"}
                        )
                        deadline = time.monotonic() + 5
                        while core.get_jobs(job["id"])["state"] not in {
                            "completed",
                            "failed",
                        }:
                            self.assertLess(time.monotonic(), deadline)
                            time.sleep(0.02)
                    downloaded = core.get_jobs(job["id"])
                    self.assertEqual(downloaded["state"], "completed")
                    self.assertEqual(len(downloaded["files"]), len(managed_files))
                    self.assertTrue(
                        all(item["state"] == "verified" for item in downloaded["files"])
                    )
                    self.assertTrue(features()["embeddings"]["installed"])
                    self.assertIsNone(core.status()["saved_profile"])
                    managed_files[0].write_bytes(b"corrupt")
                    damaged = next(
                        item
                        for item in core.catalog()["optional_models"]
                        if item["id"] == "embeddings"
                    )
                    self.assertFalse(damaged["present"])
                    self.assertTrue(damaged["removable"])
                    removal = {"kind": "remove", "model_id": "embeddings"}
                    with core._lock:
                        core._saved = {**profile, "features": ["embeddings"]}
                    with self.assertRaises(Problem) as in_use:
                        core.submit(removal)
                    self.assertEqual(in_use.exception.code, "MODEL_IN_USE")
                    with core._lock:
                        core._saved = {**profile, "features": []}
                    optional = {
                        item["id"]: item for item in core.catalog()["optional_models"]
                    }
                    self.assertTrue(optional["embeddings"]["removable"])
                    job = core.submit(removal)
                    deadline = time.monotonic() + 5
                    while core.get_jobs(job["id"])["state"] not in {
                        "completed",
                        "failed",
                    }:
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.02)
                    self.assertEqual(core.get_jobs(job["id"])["state"], "completed")
                    self.assertFalse(any(path.exists() for path in managed_files))
                    self.assertTrue(
                        (native / "google/embeddinggemma-2/tokenizer.json").is_file()
                    )
                    (manifests / SUITE_MANIFESTS["images"]).write_text("[]")
                    self.assertFalse(features()["images"]["available"])
                    self.assertTrue(features()["embeddings"]["available"])
                    with self.assertRaises(Problem) as invalid:
                        core.plan({**profile, "features": ["images"]})
                    self.assertEqual(invalid.exception.code, "SUITE_MANIFEST_INVALID")
                finally:
                    core.close()

    def test_local_suite_store_verifies_in_place_and_never_modifies_the_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "native"
            native.mkdir()
            source = native / "model.safetensors"
            source.write_bytes(b"verified weights")
            artifact = Artifact(
                source.name,
                "",
                source.stat().st_size,
                hashlib.sha256(source.read_bytes()).hexdigest(),
            )
            store = PinnedStore(native, local_receipts=root / "verification")
            reports = []
            self.assertEqual(store.remaining(artifact), 0)
            self.assertEqual(
                store.ensure(
                    artifact, lambda phase, *_: reports.append(phase), lambda: None
                ),
                source,
            )
            self.assertTrue(store.installed(artifact))
            self.assertEqual(reports, ["verifying"])
            self.assertEqual(list(native.iterdir()), [source])
            with self.assertRaises(Problem) as read_only:
                store.remove(artifact)
            self.assertEqual(read_only.exception.code, "ARTIFACT_READ_ONLY")
            source.write_bytes(b"corrupted bytes!")
            with self.assertRaises(Problem) as invalid:
                store.ensure(artifact, lambda *_: None, lambda: None)
            self.assertEqual(invalid.exception.code, "CHECKSUM_MISMATCH")
            self.assertEqual(source.read_bytes(), b"corrupted bytes!")

    def test_root_launcher_opens_managed_http_with_or_without_saved_profile(self):
        for configured, native_env, bind in product((False, True), repeat=3):
            with (
                self.subTest(configured=configured, native_env=native_env, bind=bind),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                state = root / "state"
                profile = {
                    "model_id": "qwen27",
                    "mode_id": "vram",
                    "context_tokens": 512,
                }
                env = {
                    key: value
                    for key, value in os.environ.items()
                    if not key.startswith("DS4_")
                }
                env.update(
                    DS4_STATE_DIR=str(state),
                    DS4_GGUF_DIR=os.path.relpath(root / "gguf", ROOT),
                    DS4_BACKEND="cpu",
                    DS4_SERVER_PORT="0",
                )
                if native_env:
                    env["DS4_MODEL_PROFILE"] = "flash"
                if configured:
                    state.mkdir()
                    (state / "profile.json").write_text(
                        json.dumps({"version": 1, "revision": 1, "profile": profile})
                    )
                command = ["bash", str(ROOT / "start-ds4-server.sh")]
                if bind:
                    command.extend(["--port", "0.0.0.0:0"])
                with subprocess.Popen(
                    command,
                    cwd=root,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                ) as process:
                    try:
                        self.assertTrue(select.select([process.stdout], [], [], 5)[0])
                        line = process.stdout.readline()
                        host = "0.0.0.0" if bind else "127.0.0.1"
                        address = re.search(rf"http://{re.escape(host)}:(\d+)/v1", line)
                        self.assertIsNotNone(address, line)
                        endpoint = f"http://127.0.0.1:{address[1]}/v1"
                        with urllib.request.urlopen(
                            endpoint + "/manage/status", timeout=2
                        ) as response:
                            status = json.load(response)
                        self.assertFalse(status["chat_ready"])
                        self.assertTrue((root / "gguf").is_dir())
                        if configured:
                            self.assertIn(status["state"], {"starting", "error"})
                            self.assertEqual(
                                status["saved_profile"]["context_tokens"], 512
                            )
                        else:
                            self.assertEqual(status["state"], "empty")
                            self.assertIsNone(status["saved_profile"])
                            self.assertEqual(list((root / "gguf").glob("*.gguf*")), [])
                        with self.assertRaises(urllib.error.HTTPError) as unavailable:
                            urllib.request.urlopen(endpoint + "/models", timeout=2)
                        self.assertEqual(unavailable.exception.code, 503)
                    finally:
                        process.terminate()
                        process.communicate(timeout=5)

    def test_invalid_bind_does_not_fall_back_to_native_or_listen_on_all_hosts(self):
        for bind in (":8080", "127.0.0.1:", "localhost:abc", "localhost:65536"):
            with self.subTest(bind=bind), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    ["bash", str(ROOT / "start-ds4-server.sh"), "--port", bind],
                    env=dict(
                        os.environ, DS4_STATE_DIR=directory, DS4_GGUF_DIR=directory
                    ),
                    text=True,
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("HOST:PORT", result.stderr)

    def test_http_reports_saved_profile_restore_while_model_work_is_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "state"
            state.mkdir()
            profile = {"model_id": "qwen27", "mode_id": "vram", "context_tokens": 512}
            (state / "profile.json").write_text(
                json.dumps({"version": 1, "revision": 1, "profile": profile})
            )
            entered = threading.Event()
            release = threading.Event()

            def prepare(_core, _job):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("Test did not release the restore")

            with patch.object(Core, "_run_job", prepare):
                core = Core(state, root / "gguf", "cpu")
                try:
                    server = ManagedHTTP(("127.0.0.1", 0), core, None)
                    core.restore_saved_profile()
                    self.assertTrue(entered.wait(2))
                    with ServerFixture(server) as base:
                        with urllib.request.urlopen(
                            base + "/v1/manage/status", timeout=2
                        ) as response:
                            status = json.load(response)
                        self.assertEqual(status["state"], "starting")
                        self.assertFalse(status["chat_ready"])
                        job = status["activation_job"]
                        self.assertEqual(job["id"], status["job_id"])
                        self.assertEqual(job["kind"], "restore")
                        self.assertEqual(job["model_id"], profile["model_id"])
                        with urllib.request.urlopen(
                            base + "/v1/manage/jobs/" + job["id"], timeout=2
                        ) as response:
                            self.assertEqual(json.load(response)["id"], job["id"])
                        with self.assertRaises(urllib.error.HTTPError) as unavailable:
                            urllib.request.urlopen(base + "/v1/models", timeout=2)
                        self.assertEqual(unavailable.exception.code, 503)
                finally:
                    release.set()
                    core.close()

    def test_saved_profile_can_repair_an_inactive_corrupt_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state, models = root / "state", root / "gguf"
            state.mkdir()
            models.mkdir()
            model = models / "Qwen3.8-27B-UD-Q4_K_S.gguf"
            model.write_bytes(b"broken")
            (state / "profile.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "revision": 1,
                        "profile": {
                            "model_id": "qwen27",
                            "mode_id": "vram",
                            "context_tokens": 512,
                        },
                    }
                )
            )
            core = Core(state, models, "cpu")
            try:
                entry = next(
                    item for item in core.catalog()["models"] if item["id"] == "qwen27"
                )
                self.assertTrue(entry["removable"])
                job = core.submit(
                    {"kind": "remove", "model_id": "qwen27"}, "repair-key"
                )
                self.assertNotIn("idempotency", job)
                for _ in range(100):
                    result = core.get_jobs(job["id"])
                    if result["state"] == "completed":
                        break
                    time.sleep(0.01)
                self.assertEqual(result["state"], "completed")
                self.assertEqual(result["allowed_actions"], [])
                self.assertFalse(model.exists())
                self.assertEqual(core.status()["saved_profile"]["model_id"], "qwen27")
            finally:
                core.close()

    def test_cancel_startup_keeps_or_restores_the_previous_worker(self):
        profile = {
            "model_id": "qwen27",
            "mode_id": "vram",
            "context_tokens": 512,
            "features": [],
            "mtp": False,
        }
        previous = NativeLaunch(("previous-worker",))
        target = NativeLaunch(("new-worker",))

        cases = (
            ("draining", False),
            ("initializing_runtime", False),
            ("initializing_runtime", True),
        )

        def exercise(phase, restore_fails):
            with (
                self.subTest(phase=phase, restore_fails=restore_fails),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                core = Core(root / "state", root / "models", "cuda")
                previous_profile = {**profile, "context_tokens": 1024}
                core._active = {**previous_profile, "api_model": "previous-model"}
                core._previous_launch = (previous, previous_profile)
                core._saved = profile
                core._inflight = int(phase == "draining")
                launched = []
                recovery_snapshots = []

                def start(launch, report, check):
                    launched.append(launch)
                    if launch == target:
                        report("initializing_runtime", 0)
                        deadline = time.monotonic() + 5
                        while time.monotonic() < deadline:
                            check()
                            time.sleep(0.01)
                        self.fail("Native startup did not receive cancellation")
                    check()
                    if restore_fails:
                        recovery_snapshots.append(core.get_jobs(key))
                        raise Problem("WORKER_START_FAILED", "Previous worker failed")
                    return NativeModel("previous-model", "test", frozenset({"chat"}))

                def apply(job, restore):
                    prepared = PreparedProfile(profile, root / "model.gguf", {})
                    core._activate_profile(job, profile, prepared, "cuda")

                with (
                    patch.object(core, "_apply", side_effect=apply),
                    patch.object(
                        core, "host", return_value={"backend": "cuda", "devices": []}
                    ),
                    patch.object(core, "_revalidate_prepared"),
                    patch.object(core, "_prepared_launch", return_value=target),
                    patch.object(core._worker, "start", side_effect=start),
                    patch.object(core._worker, "is_running", return_value=True),
                    patch("managed_server.build_native_server"),
                ):
                    try:
                        key = core.submit({"kind": "restore"})["id"]
                        deadline = time.monotonic() + 5
                        while core.get_jobs(key)["phase"] != phase:
                            self.assertLess(time.monotonic(), deadline)
                            time.sleep(0.01)
                        self.assertEqual(
                            core.get_jobs(key)["allowed_actions"], ["cancel"]
                        )
                        with ServerFixture(
                            ManagedHTTP(("127.0.0.1", 0), core, None)
                        ) as base:
                            request = urllib.request.Request(
                                f"{base}/v1/manage/jobs/{key}/actions",
                                data=b'{"action":"cancel"}',
                                headers={"Content-Type": "application/json"},
                            )
                            with urllib.request.urlopen(request, timeout=2) as response:
                                self.assertEqual(
                                    json.load(response)["state"], "cancelling"
                                )
                        deadline = time.monotonic() + 5
                        while core.get_jobs(key)["state"] != "cancelled":
                            self.assertLess(time.monotonic(), deadline)
                            time.sleep(0.01)
                        cancelled = core.get_jobs(key)
                        self.assertEqual(cancelled["phase"], phase)
                        self.assertNotIn("activation_phase", cancelled)
                        status = core.status()
                        self.assertEqual(status["saved_profile"], profile)
                        if restore_fails:
                            (rollback,) = recovery_snapshots
                            self.assertEqual(rollback["phase"], "rolling_back")
                            self.assertEqual(rollback["activation_phase"], phase)
                            self.assertEqual(rollback["allowed_actions"], [])
                            self.assertEqual(status["state"], "error")
                            self.assertEqual(status["error"], cancelled["error"])
                            self.assertEqual(
                                status["error"]["code"], "WORKER_RESTORE_FAILED"
                            )
                            status["error"]["code"] = "changed by caller"
                            self.assertEqual(core.status()["error"], cancelled["error"])
                        else:
                            self.assertIsNone(cancelled["error"])
                            self.assertTrue(status["chat_ready"])
                            self.assertEqual(
                                status["active_profile"]["context_tokens"], 1024
                            )
                        self.assertEqual(
                            launched, [] if phase == "draining" else [target, previous]
                        )
                    finally:
                        core.close()

        for phase, restore_fails in cases:
            exercise(phase, restore_fails)

    def test_activation_waits_for_a_conflicting_removal(self):
        profile = {"model_id": "qwen27", "mode_id": "vram", "context_tokens": 512}
        payload = b"model fixture"
        artifact = Artifact(
            "model.gguf", "", len(payload), hashlib.sha256(payload).hexdigest()
        )
        host = {
            "backend": "cuda",
            "system": "Linux",
            "disk_free_bytes": 100 * GIB,
            "execution_device_uuid": "GPU-test",
            "devices": [
                {
                    "uuid": "GPU-test",
                    "compute": "8.6",
                    "free_bytes": 24 * GIB,
                    "total_bytes": 24 * GIB,
                }
            ],
        }
        entered = threading.Event()
        release = threading.Event()
        remove_files = PinnedStore.remove_all

        def remove(store, items):
            entered.set()
            release.wait(5)
            remove_files(store, items)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Core, "host", return_value=host),
            patch.object(PinnedStore, "remove_all", remove),
            patch.dict(MODELS["qwen27"], artifacts=(artifact,)),
        ):
            root = Path(directory)
            core = Core(root / "state", root / "gguf", "cuda")
            try:
                (root / "gguf" / artifact.path).write_bytes(payload)
                plan = core.plan(profile)
                self.assertEqual(plan["missing_bytes"], 0)
                job = core.submit({"kind": "remove", "model_id": profile["model_id"]})
                self.assertTrue(entered.wait(2))
                with self.assertRaises(Problem) as conflict:
                    core.submit({"kind": "apply", "plan_id": plan["id"]})
                self.assertEqual(conflict.exception.code, "MODEL_BUSY")
                release.set()
                deadline = time.monotonic() + 5
                while core.get_jobs(job["id"])["state"] != "completed":
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
                with self.assertRaises(Problem) as stale:
                    core.submit({"kind": "apply", "plan_id": plan["id"]})
                self.assertEqual(stale.exception.code, "PLAN_STALE")
                self.assertEqual(core.plan(profile)["missing_bytes"], len(payload))
            finally:
                release.set()
                core.close()

    def test_memory_change_at_launch_preserves_chat_when_only_vision_no_longer_fits(
        self,
    ):
        payload = b"fixture"
        digest = hashlib.sha256(payload).hexdigest()
        model = Artifact("model.gguf", "", len(payload), digest)
        vision = Artifact("vision.gguf", "", len(payload), digest)
        tokens = 512
        profile = {
            "model_id": "qwen27",
            "mode_id": "vram",
            "context_tokens": tokens,
            "features": ["vision"],
        }
        host = {
            "backend": "cuda",
            "system": "Linux",
            "disk_free_bytes": GIB,
            "execution_device_uuid": "GPU-test",
        }
        device = {
            "uuid": "GPU-test",
            "compute": "8.6",
            "free_bytes": 24 * GIB,
            "total_bytes": 24 * GIB,
        }
        chat_budget = (
            model.size
            + CUDA_RESERVE
            + context_bytes("qwen27", "vram", tokens)
            + tokens * 2048 * 4
        )
        enough = {**host, "devices": [device]}
        reduced = {**host, "devices": [{**device, "free_bytes": chat_budget}]}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(
                MODELS,
                {"qwen27": {**MODELS["qwen27"], "artifacts": (model,), "vision": vision}},
            ),
            patch.object(
                Core, "host", side_effect=[enough, enough, reduced, reduced, reduced]
            ),
            patch.dict(os.environ, {"DS4_MANAGED_SERVER_BIN": sys.executable}),
            patch.object(
                NativeWorker,
                "start",
                return_value=NativeModel("test", "ds4.c", frozenset()),
            ) as start,
            patch.object(NativeWorker, "is_running", return_value=True),
        ):
            root = Path(directory)
            models = root / "gguf"
            models.mkdir()
            for artifact in (model, vision):
                (models / artifact.path).write_bytes(payload)
            core = Core(root / "state", models, "cuda")
            try:
                plan = core.plan(profile)
                job = core.submit({"kind": "apply", "plan_id": plan["id"]})
                for _ in range(100):
                    if core.get_jobs(job["id"])["state"] == "completed":
                        break
                    time.sleep(0.01)
                status = core.status()
                self.assertTrue(status["chat_ready"], status)
                self.assertEqual(status["saved_profile"]["features"], ["vision"])
                self.assertEqual(status["active_profile"]["available_features"], [])
                self.assertIn("vision", status["feature_errors"])
                self.assertNotIn("--vision", start.call_args.args[0].argv)
            finally:
                core.close()

    def test_mtp_sidecar_downloads_once_and_restores_from_the_model_directory(self):
        payload = b"pinned sidecar"
        digest = hashlib.sha256(payload).hexdigest()
        model = Artifact("target.gguf", "", len(payload), digest)
        mtp = Artifact("mtp.gguf", "https://example.test/mtp", len(payload), digest)
        profile = {
            "model_id": "qwen27",
            "mode_id": "vram",
            "context_tokens": 8192,
            "features": [],
            "mtp": True,
        }
        host = {
            **ManagedMemoryTests().cuda_host(),
            "disk_free_bytes": GIB,
        }

        def download(store, artifact, path, offset, report, check):
            self.assertEqual(artifact, mtp)
            path.write_bytes(payload)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(MODELS["qwen27"], artifacts=(model,), mtp=mtp),
            patch.object(Core, "host", return_value=host),
            patch.dict(os.environ, {"DS4_MANAGED_SERVER_BIN": sys.executable}),
            patch.object(NativeWorker, "is_running", return_value=True),
            patch.object(
                NativeWorker,
                "start",
                return_value=NativeModel("test", "ds4.c", frozenset()),
            ) as start,
            patch.object(
                PinnedStore, "_download", autospec=True, side_effect=download
            ) as transfer,
        ):
            root = Path(directory)
            models = root / "gguf"
            models.mkdir()
            (models / model.path).write_bytes(payload)
            core = Core(root / "state", models, "cuda")
            try:
                plan = core.plan(profile)
                self.assertEqual(plan["missing_bytes"], mtp.size)
                self.assertEqual(
                    core.plan({**profile, "mtp": False})["missing_bytes"], 0
                )
                job = core.submit({"kind": "apply", "plan_id": plan["id"]})
                deadline = time.monotonic() + 5
                while core.get_jobs(job["id"])["state"] not in ("completed", "failed"):
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                status = core.status()
                self.assertTrue(status["active_profile"]["mtp"])
                self.assertTrue(status["saved_profile"]["mtp"])
                launch = start.call_args.args[0]
                self.assertEqual(
                    launch.argv[launch.argv.index("--mtp-model") + 1],
                    str(models / mtp.path),
                )
                transfer.assert_called_once()

                (models / (mtp.path + ".verified.json")).unlink()
                local_plan = core.plan(profile)
                self.assertEqual(local_plan["missing_bytes"], 0)
                self.assertFalse(local_plan["files"][1]["installed"])
                restored = core.submit({"kind": "restore"})
                deadline = time.monotonic() + 5
                while core.get_jobs(restored["id"])["state"] not in (
                    "completed",
                    "failed",
                ):
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                self.assertEqual(core.get_jobs(restored["id"])["state"], "completed")
                self.assertTrue(core.plan(profile)["files"][1]["installed"])
                transfer.assert_called_once()
            finally:
                core.close()

    def test_other_store_cannot_mutate_an_artifact_during_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = b"fixture"
            artifact = Artifact(
                "model.gguf", "", len(payload), hashlib.sha256(payload).hexdigest()
            )
            (root / artifact.path).write_bytes(payload)
            verifier, other = PinnedStore(root), PinnedStore(root)

            def report(*_):
                with self.assertRaises(Problem) as busy:
                    other.remove(artifact)
                self.assertEqual(busy.exception.code, "ARTIFACT_BUSY")

            verifier.ensure(artifact, report, lambda: None, import_only=True)
            self.assertTrue(verifier.installed(artifact))

    def test_worker_releases_its_listener_on_invalid_discovery(self):
        script = """
import os
import socket

with socket.socket(fileno=int(os.environ["DS4_MANAGED_LISTENER_FD"])) as listener:
    os.write(int(os.environ["DS4_MANAGED_CONTROL_FD"]), b"opening_model\\nready\\n")
    connection, _ = listener.accept()
    with connection:
        connection.recv(1024)
        connection.sendall(b"HTTP/1.1 200 OK\\r\\nContent-Length: 2\\r\\n\\r\\n{}")
    listener.accept()
"""
        worker = NativeWorker()
        phases = []
        with self.assertRaises(Problem) as error:
            worker.start(
                NativeLaunch((sys.executable, "-c", script)),
                lambda phase, _: phases.append(phase) if phase else None,
                lambda: None,
            )
        self.assertEqual(error.exception.code, "WORKER_DISCOVERY_FAILED")
        self.assertEqual(phases, ["opening_model"])
        self.assertFalse(worker.is_running())
        with self.assertRaises(OSError):
            worker.connect()

    def test_worker_reports_ordered_milestones_through_catalog_discovery(self):
        script = r"""
import os
import socket

with socket.socket(fileno=int(os.environ["DS4_MANAGED_LISTENER_FD"])) as listener:
    os.write(int(os.environ["DS4_MANAGED_CONTROL_FD"]),
             b"opening_model\ninitializing_runtime\nopening_model\nready\n")
    connection, _ = listener.accept()
    with connection:
        connection.recv(1024)
        body = b'{"data":[{"id":"test-model"}]}'
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: " +
                           str(len(body)).encode() + b"\r\n\r\n" + body)
    listener.accept()
"""
        worker = NativeWorker()
        self.addCleanup(worker.stop)
        phases = []

        def report(phase, _):
            if phase:
                phases.append(phase)

        model = worker.start(
            NativeLaunch((sys.executable, "-c", script)), report, lambda: None
        )
        self.assertEqual(model.name, "test-model")
        self.assertEqual(phases, ["opening_model", "initializing_runtime", "ready"])

    def test_worker_releases_its_listener_when_loading_is_cancelled(self):
        script = """
import os
import signal

os.write(int(os.environ["DS4_MANAGED_CONTROL_FD"]), b"opening_model\\n")
signal.pause()
"""
        worker = NativeWorker()
        loading = threading.Event()

        def report(phase, _):
            if phase == "opening_model":
                loading.set()

        def check():
            if loading.is_set():
                raise Stopped

        with self.assertRaises(Stopped):
            worker.start(NativeLaunch((sys.executable, "-c", script)), report, check)
        self.assertTrue(loading.is_set())
        self.assertFalse(worker.is_running())
        with self.assertRaises(OSError):
            worker.connect()

    def test_native_model_exposes_configured_operations_with_request_admission(self):
        models = [
            {"id": "flash"},
            {
                "id": "image",
                "ds4": {
                    "ready": False,
                    "configured": True,
                    "operations": ["image_generate", "image_edit"],
                    "limits": {"admission_required": True},
                },
            },
            {
                "id": "gemma",
                "ds4": {
                    "configured": True,
                    "ready": False,
                    "accepting_requests": False,
                    "operations": ["embed"],
                    "limits": {"admission_required": True},
                },
            },
        ]
        native = NativeModel.from_catalog(models)
        self.assertEqual(native.name, "flash")
        self.assertEqual(
            native.available_features(["vision", "images", "embeddings"]),
            ["vision", "images"],
        )
        self.assertEqual(native.available_features(["embeddings"]), [])
        models[-1]["ds4"]["accepting_requests"] = True
        self.assertEqual(
            NativeModel.from_catalog(models).available_features(["embeddings"]),
            ["embeddings"],
        )

    def test_core_index_only_publishes_endpoints_and_readiness(self):
        class FakeCore:
            ready = False

            def is_chat_ready(self):
                return self.ready

        core = FakeCore()
        with ServerFixture(ManagedHTTP(("127.0.0.1", 0), core, "secret")) as base:
            for path in ("/", "/v1", "/v1/"):
                with (
                    self.subTest(path=path),
                    urllib.request.urlopen(base + path, timeout=2) as response,
                ):
                    self.assertEqual(response.status, 200)
                    self.assertEqual(
                        json.load(response),
                        {
                            "service": "ExMekh Core",
                            "chat_ready": False,
                            "api_base": "/v1",
                            "models": "/v1/models",
                            "management_status": "/v1/manage/status",
                        },
                    )
            core.ready = True
            with urllib.request.urlopen(base + "/?check=1", timeout=2) as response:
                self.assertTrue(json.load(response)["chat_ready"])
            with self.assertRaises(urllib.error.HTTPError) as missing:
                urllib.request.urlopen(base + "/missing", timeout=2)
            self.assertEqual(missing.exception.code, 404)

    def test_empty_core_and_authentication(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            core = Core(path / "state", path / "gguf", "cpu")
            try:
                with ServerFixture(
                    ManagedHTTP(("127.0.0.1", 0), core, "secret")
                ) as base:

                    def read(path, **headers):
                        return urllib.request.urlopen(
                            urllib.request.Request(base + path, headers=headers),
                            timeout=5,
                        )

                    with self.assertRaises(urllib.error.HTTPError) as unauthenticated:
                        read("/v1/manage/status")
                    self.assertEqual(unauthenticated.exception.code, 401)
                    with read(
                        "/v1/manage/status", Authorization="Bearer secret"
                    ) as result:
                        self.assertEqual(json.load(result)["state"], "empty")
                    with self.assertRaises(urllib.error.HTTPError) as unavailable:
                        read("/v1/models")
                    self.assertEqual(unavailable.exception.code, 503)
                    self.assertEqual(
                        json.load(unavailable.exception)["error"]["code"],
                        "MODEL_NOT_READY",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as wrong_origin:
                        read(
                            "/v1/manage/status",
                            Authorization="Bearer secret",
                            Origin="https://other.example",
                        )
                    self.assertEqual(wrong_origin.exception.code, 403)
            finally:
                core.close()

    def test_explicit_lan_management_requires_token_and_numeric_address(self):
        def authorize(server, host, authorization="", peer="192.168.10.2"):
            server.authorize_management(
                host=host, origin=None, authorization=authorization, peer=peer
            )

        with ManagedHTTP(("0.0.0.0", 0), None, None) as local:
            authorize(local, "127.0.0.1:18080", peer="127.0.0.1")
            with self.assertRaises(Problem) as rejected:
                authorize(local, "192.168.10.10")
            self.assertEqual(rejected.exception.status, 401)
            with self.assertRaises(Problem):
                authorize(local, "127.0.0.1")

        with ManagedHTTP(("0.0.0.0", 0), None, "secret") as lan:
            authorize(lan, "192.168.10.10", authorization="Bearer secret")
            with self.assertRaises(Problem) as rejected:
                authorize(
                    lan, "192.168.attacker.example", authorization="Bearer secret"
                )
            self.assertEqual(rejected.exception.status, 403)

    def test_checkpoint_storage_reports_only_managed_regular_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cache = path / "state" / "kv"
            private = cache / "agentic.abcdef"
            private.mkdir(parents=True)
            checkpoint = (
                HEADER.pack(b"KVC\x01", 4, 5, 0, 4, 125, 3, 4096, 3, 10, 11, 5, 0)
                + b"cache"
            )
            saved = cache / ("a" * 40 + ".kv")
            saved.write_bytes(checkpoint)
            (private / "skill.dsk").write_bytes(b"skill")
            (private / "context.dsh").write_bytes(b"context")
            (private / "pending.dsk.tmp.1").write_bytes(b"ignored")
            (cache / "untitled.kv").write_bytes(b"ignored")
            (cache / ("b" * 40 + ".kv")).symlink_to(cache / "untitled.kv")
            (path / "state" / "checkpoint-settings.json").write_text(
                json.dumps({"version": 1, "budget_mib": None, "minimum_tokens": None})
            )
            core = Core(path / "state", path / "gguf", "cpu")
            try:
                with ServerFixture(
                    ManagedHTTP(("127.0.0.1", 0), core, "secret")
                ) as base:
                    url = base + "/v1/manage/checkpoints"
                    with self.assertRaises(urllib.error.HTTPError) as error:
                        urllib.request.urlopen(url, timeout=5)
                    self.assertEqual(error.exception.code, 401)
                    request = urllib.request.Request(
                        url, headers={"Authorization": "Bearer secret"}
                    )
                    with urllib.request.urlopen(request, timeout=5) as response:
                        self.assertEqual(
                            json.load(response),
                            {
                                "durable": {"files": 1, "bytes": len(checkpoint)},
                                "system_prompts": {
                                    "files": 1,
                                    "bytes": len(checkpoint),
                                },
                                "system_prompt_hits": 3,
                                "agentic": {"files": 2, "bytes": 12},
                                "directory": str(cache),
                                "checkpoints": [
                                    {
                                        "name": saved.name,
                                        "path": str(saved),
                                        "bytes": len(checkpoint),
                                        "kind": "system_prompt",
                                        "tokens": 125,
                                        "hits": 3,
                                        "last_used": 11,
                                    }
                                ],
                                "policy": {
                                    "budget_mib": None,
                                    "minimum_tokens": None,
                                    "budget_enabled": True,
                                    "file_limit_enabled": True,
                                    "system_file_limit": 10,
                                },
                            },
                        )
                    headers = {
                        "Authorization": "Bearer secret",
                        "Content-Type": "application/json",
                    }
                    policy = {
                        "budget_mib": 6144,
                        "minimum_tokens": 64,
                        "budget_enabled": False,
                        "file_limit_enabled": True,
                        "system_file_limit": 3,
                    }
                    request = urllib.request.Request(
                        url + "/settings",
                        data=json.dumps(policy).encode(),
                        headers=headers,
                    )
                    with urllib.request.urlopen(request, timeout=5) as response:
                        self.assertEqual(json.load(response), policy)
                    restored = CheckpointStore(path / "state").policy()
                    launch = NativeLaunch.for_profile(
                        path / "ds4-server",
                        "cuda",
                        {"mode_id": "tiered", "mtp": True, "context_tokens": 4096},
                        path / "model",
                        None,
                        None,
                        cache,
                        cache_policy=restored,
                    )
                    self.assertEqual(
                        launch.argv[-5:],
                        (
                            "--kv-cache-system-files",
                            "3",
                            "--kv-cache-no-byte-limit",
                            "--kv-cache-min-tokens",
                            "64",
                        ),
                    )
                    policy.update(budget_enabled=True, file_limit_enabled=False)
                    request = urllib.request.Request(
                        url + "/settings",
                        data=json.dumps(policy).encode(),
                        headers=headers,
                    )
                    with urllib.request.urlopen(request, timeout=5) as response:
                        self.assertEqual(json.load(response), policy)
                    restored = CheckpointStore(path / "state").policy()
                    self.assertEqual(
                        restored.launch_arguments("tiered"),
                        [
                            "--kv-cache-system-files",
                            "0",
                            "--kv-disk-space-mb",
                            "6144",
                            "--kv-cache-min-tokens",
                            "64",
                        ],
                    )
                    request = urllib.request.Request(
                        url + "/settings",
                        data=json.dumps(
                            {"budget_mib": 10000, "minimum_tokens": 64}
                        ).encode(),
                        headers=headers,
                    )
                    with self.assertRaises(urllib.error.HTTPError) as error:
                        urllib.request.urlopen(request, timeout=5)
                    self.assertEqual(error.exception.code, 400)

                    def delete(name, status=200):
                        request = urllib.request.Request(
                            f"{url}/{name}", headers=headers, method="DELETE"
                        )
                        if status == 200:
                            with urllib.request.urlopen(request, timeout=5) as response:
                                self.assertEqual(json.load(response), {"deleted": True})
                        else:
                            with self.assertRaises(urllib.error.HTTPError) as error:
                                urllib.request.urlopen(request, timeout=5)
                            self.assertEqual(error.exception.code, status)

                    unauthenticated = urllib.request.Request(
                        f"{url}/{saved.name}", method="DELETE"
                    )
                    with self.assertRaises(urllib.error.HTTPError) as error:
                        urllib.request.urlopen(unauthenticated, timeout=5)
                    self.assertEqual(error.exception.code, 401)
                    delete("%2E%2E%2Funtitled.kv", 400)
                    delete("b" * 40 + ".kv", 404)
                    delete(saved.name)
                    delete(saved.name, 404)
                    self.assertFalse(saved.exists())
                    self.assertTrue((cache / "untitled.kv").is_file())
                    self.assertTrue((cache / ("b" * 40 + ".kv")).is_symlink())
                self.assertTrue((private / "context.dsh").is_file())
            finally:
                core.close()

    def test_startup_estimate_reuses_context_neighbors_and_rebases_by_phase(self):
        profile = {
            "model_id": "qwen27",
            "mode_id": "vram",
            "mtp": True,
            "context_tokens": 12000,
            "features": ["images", "vision"],
        }

        def job(seconds, context, *, features=None, initializing=None):
            return {
                "state": "completed",
                "native_load_seconds": seconds,
                "loaded_profile": {
                    **profile,
                    "context_tokens": context,
                    "features": features
                    if features is not None
                    else profile["features"],
                },
                "native_phase_offsets": {"initializing_runtime": initializing}
                if initializing is not None
                else {},
            }

        estimate = StartupEstimate(
            [
                job(5, 12000, features=[]),
                job(100, 9973, initializing=7),
                job(90, 13000, initializing=6),
                {**job(2, 12000), "state": "failed"},
            ],
            profile,
        )
        estimate.record("opening_model", 0)
        self.assertEqual(estimate.remaining(10), (85, False))
        estimate.record("initializing_runtime", 13)
        self.assertEqual(estimate.remaining(15), (87, False))
        self.assertEqual(estimate.remaining(120), (None, True))
        self.assertEqual(StartupEstimate([], profile).remaining(0), (None, False))
        after_deferred_loading = {
            **job(4, 12000),
            "native_phase_offsets": {"registering_image": 2},
        }
        estimate = StartupEstimate(
            [
                job(90, 12000),
                after_deferred_loading,
                {**after_deferred_loading, "native_phase_offsets": {"registering_image": 9}},
                {
                    **after_deferred_loading,
                    "loaded_profile": {**profile, "context_tokens": None},
                },
            ],
            profile,
            required_phases=("registering_image",),
        )
        self.assertEqual(estimate.remaining(0), (4, False))

    def test_resume_download_and_require_verified_receipt(self):
        payload = b"fixture GGUF bytes"
        requests = []

        class Downloads(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.headers.get("Range"))
                offset = 5
                self.send_response(206)
                self.send_header(
                    "Content-Range", f"bytes {offset}-{len(payload) - 1}/{len(payload)}"
                )
                self.send_header("Content-Length", str(len(payload) - offset))
                self.end_headers()
                self.wfile.write(payload[offset:])

        with tempfile.TemporaryDirectory() as directory:
            store = PinnedStore(Path(directory))
            with ServerFixture(ThreadingHTTPServer(("127.0.0.1", 0), Downloads)) as url:
                artifact = Artifact(
                    "model.gguf", url, len(payload), hashlib.sha256(payload).hexdigest()
                )
                partial = store.root / "model.gguf.part"
                partial.write_bytes(payload[:5])
                states = []
                self.assertFalse(store.installed(artifact))
                self.assertEqual(store.remaining(artifact), len(payload) - 5)
                final = store.ensure(
                    artifact, lambda phase, *_: states.append(phase), lambda: None
                )
                self.assertEqual(requests, ["bytes=5-"])
                self.assertIn("downloading", states)
                self.assertIn("verifying", states)
                self.assertTrue(store.installed(artifact))
                receipt_path = final.with_suffix(".gguf.verified.json")
                self.assertEqual(
                    store.verification_receipts([artifact]),
                    {artifact.path: json.loads(receipt_path.read_text())},
                )
                self.assertFalse(partial.exists())
                final.write_bytes(b"!" * len(payload))
                self.assertFalse(store.installed(artifact))
                self.assertEqual(store.verification_receipts([artifact]), {})
                with self.assertRaises(Problem) as mismatch:
                    store.ensure(
                        artifact, lambda *_: None, lambda: None, import_only=True
                    )
                self.assertEqual(mismatch.exception.code, "CHECKSUM_MISMATCH")

    def test_changed_partial_is_not_certified_after_checksum(self):
        payload = b"fixture weights"
        artifact = Artifact(
            "model.gguf", "", len(payload), hashlib.sha256(payload).hexdigest()
        )
        with tempfile.TemporaryDirectory() as directory:
            store = PinnedStore(Path(directory))
            partial = store.root / "model.gguf.part"
            partial.write_bytes(payload)
            verified = False

            def report(phase, completed, total):
                nonlocal verified
                verified = phase == "verifying" and completed == total

            def check():
                if verified:
                    partial.write_bytes(b"!" * len(payload))

            with self.assertRaises(Problem) as changed:
                store.ensure(artifact, report, check)
            self.assertEqual(changed.exception.code, "ARTIFACT_CHANGED")
            self.assertFalse(store.installed(artifact))
            self.assertFalse((store.root / artifact.path).exists())

    def test_proxy_preserves_multipart_and_propagates_disconnect(self):
        multipart = (
            b'--fixture\r\nContent-Disposition: form-data; name="image";'
            b' filename="sample.png"\r\n\r\n\x00\xff\r\n--fixture--\r\n'
        )
        received = []
        disconnect = threading.Event()

        with (
            tempfile.TemporaryDirectory() as directory,
            socket.socket(socket.AF_UNIX) as native,
        ):
            path = str(Path(directory) / "native.sock")
            native.bind(path)
            native.listen()
            native.settimeout(5)

            class WorkerCore:
                def is_closing(self):
                    return False

                @contextmanager
                def open_inference(self, *, processing=False):
                    with socket.socket(socket.AF_UNIX) as connection:
                        connection.settimeout(5)
                        connection.connect(path)
                        yield connection

            def accept():
                connection, _ = native.accept()
                with connection, connection.makefile("rb") as reader:
                    connection.settimeout(5)
                    request_line = reader.readline()
                    headers = http.client.parse_headers(reader)
                    body = reader.read(int(headers["Content-Length"]))
                    received.append(
                        (
                            request_line,
                            headers["Content-Type"],
                            headers["Idempotency-Key"],
                            body,
                        )
                    )
                    connection.sendall(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                        b"event: operation.started\ndata: {}\n\n"
                    )
                    if connection.recv(1) == b"":
                        disconnect.set()

            worker = threading.Thread(target=accept)
            worker.start()
            with ServerFixture(
                ManagedHTTP(("127.0.0.1", 0), WorkerCore(), None)
            ) as base:
                request = urllib.request.Request(
                    base + "/v1/images/edits",
                    data=multipart,
                    headers={
                        "Content-Type": "multipart/form-data; boundary=fixture",
                        "Idempotency-Key": "test-upload",
                    },
                )
                with urllib.request.urlopen(request, timeout=5) as response:
                    self.assertEqual(response.readline(), b"event: operation.started\n")
                self.assertTrue(disconnect.wait(5))
            worker.join(5)
            self.assertEqual(
                received,
                [
                    (
                        b"POST /v1/images/edits HTTP/1.1\r\n",
                        "multipart/form-data; boundary=fixture",
                        "test-upload",
                        multipart,
                    )
                ],
            )

    def test_qwen4_35b_multi_shard_download_import_apply_and_remove(self):
        shard1_data = b"qwen4-backbone-shard-1"
        shard2_data = b"qwen4-engram-shard-2"
        shard1 = Artifact(
            "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
            "https://example.test/shard1",
            len(shard1_data),
            hashlib.sha256(shard1_data).hexdigest(),
        )
        shard2 = Artifact(
            "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
            "https://example.test/shard2",
            len(shard2_data),
            hashlib.sha256(shard2_data).hexdigest(),
            reuse_paths=("Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",),
        )
        payloads = {shard1.path: shard1_data, shard2.path: shard2_data}
        host = {
            "backend": "cuda",
            "system": "Linux",
            "ram_bytes": 64 * GIB,
            "ram_available_bytes": 32 * GIB,
            "disk_free_bytes": 200 * GIB,
            "execution_device_uuid": "GPU-test",
            "devices": [
                {
                    "uuid": "GPU-test",
                    "compute": "8.6",
                    "free_bytes": 22 * GIB,
                    "total_bytes": 24 * GIB,
                }
            ],
        }

        def fake_download(_store, artifact, partial, _offset, _report, _check):
            partial.write_bytes(payloads[artifact.path])

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Core, "host", return_value=host),
            patch.dict(
                MODELS["qwen4-35b"], artifacts=(shard1, shard2)
            ),
            patch.object(
                PinnedStore, "_download", autospec=True, side_effect=fake_download
            ),
        ):
            root = Path(directory)
            core = Core(root / "state", root / "gguf", "cuda")
            try:
                def model_entry():
                    return next(
                        item
                        for item in core.catalog()["models"]
                        if item["id"] == "qwen4-35b"
                    )

                entry = model_entry()
                self.assertEqual(entry["files"], [shard1.path, shard2.path])
                self.assertEqual(entry["size_bytes"], len(shard1_data) + len(shard2_data))
                self.assertFalse(entry["installed"])
                self.assertFalse(entry["importable"])
                self.assertEqual(entry["mtp"]["available_modes"], [])
                self.assertIn("disabled", entry["mtp"]["reason"])

                # Only shard 1 present on disk -> not importable yet, but removable.
                (root / "gguf" / shard1.path).write_bytes(shard1_data)
                partial_entry = model_entry()
                self.assertFalse(partial_entry["importable"])
                self.assertTrue(partial_entry["has_files"])

                # Download verifies shard 1 and downloads shard 2.
                job = core.submit({"kind": "download", "model_id": "qwen4-35b"})
                deadline = time.monotonic() + 5
                while core.get_jobs(job["id"])["state"] not in {"completed", "failed"}:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
                done = core.get_jobs(job["id"])
                self.assertEqual(done["state"], "completed")
                self.assertEqual(len(done["files"]), 2)
                self.assertTrue(all(f["state"] == "verified" for f in done["files"]))
                self.assertTrue(model_entry()["installed"])

                # Apply prepares both shards and passes shard 1 to the worker.
                plan = core.plan(
                    {
                        "model_id": "qwen4-35b",
                        "mode_id": "tiered",
                        "context_tokens": 32768,
                    }
                )
                self.assertEqual(plan["missing_bytes"], 0)
                self.assertEqual(len(plan["files"]), 2)

                # Remove deletes both shards atomically.
                remove_job = core.submit({"kind": "remove", "model_id": "qwen4-35b"})
                deadline = time.monotonic() + 5
                while core.get_jobs(remove_job["id"])["state"] not in {
                    "completed",
                    "failed",
                }:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.02)
                self.assertEqual(
                    core.get_jobs(remove_job["id"])["state"], "completed"
                )
                self.assertFalse((root / "gguf" / shard1.path).exists())
                self.assertFalse((root / "gguf" / shard2.path).exists())
                self.assertFalse(model_entry()["has_files"])
            finally:
                core.close()

    def test_qwen4_35b_reuses_q6_ple_safely_across_upgrade_import_and_source_removal(
        self,
    ):
        shard1_data = b"qwen4-q8-backbone-shard-1"
        ple_data = b"qwen4-shared-engram-ple-shard-2"
        q6_ple_name = "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
        shard1 = Artifact(
            "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
            "https://example.test/q8-shard1",
            len(shard1_data),
            hashlib.sha256(shard1_data).hexdigest(),
        )
        shard2 = Artifact(
            "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
            "https://example.test/q8-shard2",
            len(ple_data),
            hashlib.sha256(ple_data).hexdigest(),
            reuse_paths=(q6_ple_name,),
        )
        host = {
            "backend": "cuda",
            "system": "Linux",
            "ram_bytes": 64 * GIB,
            "ram_available_bytes": 32 * GIB,
            "disk_free_bytes": 200 * GIB,
            "execution_device_uuid": "GPU-test",
            "devices": [
                {
                    "uuid": "GPU-test",
                    "compute": "8.6",
                    "free_bytes": 22 * GIB,
                    "total_bytes": 24 * GIB,
                }
            ],
        }
        downloads = []

        def fake_download(_store, artifact, partial, _offset, _report, _check):
            downloads.append(artifact.path)
            partial.write_bytes(shard1_data if artifact == shard1 else ple_data)

        def wait_job(core, job_id):
            deadline = time.monotonic() + 5
            while core.get_jobs(job_id)["state"] not in {"completed", "failed"}:
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.02)
            return core.get_jobs(job_id)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(Core, "host", return_value=host),
            patch.dict(
                MODELS["qwen4-35b"], artifacts=(shard1, shard2)
            ),
            patch.object(
                PinnedStore, "_download", autospec=True, side_effect=fake_download
            ),
        ):
            root = Path(directory)
            state, models = root / "state", root / "gguf"
            state.mkdir()
            models.mkdir()
            # Pre-existing saved profile from Q6 installation + Q6 shards on disk.
            (state / "profile.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "revision": 1,
                        "profile": {
                            "model_id": "qwen4-35b",
                            "mode_id": "tiered",
                            "context_tokens": 32768,
                            "features": [],
                            "mtp": False,
                        },
                    }
                )
            )
            q6_shard1 = models / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
            q6_ple = models / q6_ple_name
            q6_shard1.write_bytes(b"q6-backbone")
            q6_ple.write_bytes(ple_data)

            core = Core(state, models, "cuda")
            try:
                def model_entry():
                    return next(
                        item
                        for item in core.catalog()["models"]
                        if item["id"] == "qwen4-35b"
                    )

                # With only Q6 files present, Q8 is not installed, not importable,
                # has_files is False, and plan only counts shard 1 as missing bytes.
                entry = model_entry()
                self.assertFalse(entry["installed"])
                self.assertFalse(entry["importable"])
                self.assertFalse(entry["has_files"])
                plan = core.plan(
                    {
                        "model_id": "qwen4-35b",
                        "mode_id": "tiered",
                        "context_tokens": 32768,
                    }
                )
                self.assertEqual(plan["missing_bytes"], len(shard1_data))

                # Startup restore with only Q6 files fails cleanly without deleting Q6.
                restore = core.submit({"kind": "restore"})
                restored = wait_job(core, restore["id"])
                self.assertEqual(restored["state"], "failed")
                self.assertEqual(restored["error"]["code"], "ARTIFACT_MISSING")
                self.assertTrue(q6_shard1.is_file() and q6_ple.is_file())

                # Once Q8 shard 1 is placed locally, Q8 becomes importable using Q6 PLE.
                q8_shard1 = models / shard1.path
                q8_shard2 = models / shard2.path
                q8_shard1.write_bytes(shard1_data)
                entry = model_entry()
                self.assertTrue(entry["importable"])
                self.assertTrue(entry["has_files"])
                q8_profile = {
                    "model_id": "qwen4-35b",
                    "mode_id": "tiered",
                    "context_tokens": 32768,
                }
                # Non-CoW preflight: download missing_bytes is 0, but disk_bytes
                # charges the copy size so insufficient free space is caught in plan().
                with patch.object(
                    PinnedStore, "_supports_reflink", return_value=False
                ):
                    non_cow_plan = core.plan(q8_profile)
                    self.assertEqual(non_cow_plan["missing_bytes"], 0)
                    self.assertEqual(
                        non_cow_plan["files"][1]["disk_bytes"], len(ple_data)
                    )
                    tight_host = {**host, "disk_free_bytes": len(ple_data) - 1}
                    with (
                        patch.object(Core, "host", return_value=tight_host),
                        self.assertRaises(Problem) as preflight_full,
                    ):
                        core.plan(q8_profile)
                    self.assertEqual(
                        preflight_full.exception.code, "DISK_SPACE_REQUIRED"
                    )
                # CoW preflight: reflink needs 0 extra disk bytes even with 0 free space.
                with (
                    patch.object(PinnedStore, "_supports_reflink", return_value=True),
                    patch.object(Core, "host", return_value={**host, "disk_free_bytes": 0}),
                ):
                    cow_plan = core.plan(q8_profile)
                    self.assertEqual(cow_plan["missing_bytes"], 0)
                    self.assertEqual(cow_plan["files"][1]["disk_bytes"], 0)

                imported = wait_job(
                    core, core.submit({"kind": "import", "model_id": "qwen4-35b"})["id"]
                )
                self.assertEqual(imported["state"], "completed", imported)
                self.assertEqual(downloads, [])
                self.assertTrue(model_entry()["installed"])
                self.assertTrue(q8_shard2.is_file() and not q8_shard2.is_symlink())
                st_q6 = q6_ple.lstat()
                st_q8_before = q8_shard2.lstat()
                self.assertNotEqual(st_q6.st_ino, st_q8_before.st_ino)
                self.assertEqual(st_q8_before.st_nlink, 1)

                # Removing Q6 source files must leave Q8 installed with stable ctime.
                q6_shard1.unlink()
                q6_ple.unlink()
                st_q8_after = q8_shard2.lstat()
                self.assertEqual(st_q8_after.st_ctime_ns, st_q8_before.st_ctime_ns)
                self.assertTrue(model_entry()["installed"])
                self.assertEqual(q8_shard2.read_bytes(), ple_data)

                # Store-level guards: symlinked or corrupt Q6 PLE, disk full, and CoW clone.
                store = PinnedStore(models)
                store.remove(shard2)
                external = root / "external-ple.gguf"
                external.write_bytes(ple_data)
                q6_ple.symlink_to(external)
                self.assertFalse(store.inspect(shard2).reusable)
                with self.assertRaises(Problem) as missing:
                    store.ensure(
                        shard2, lambda *_: None, lambda: None, import_only=True
                    )
                self.assertEqual(missing.exception.code, "ARTIFACT_MISSING")

                q6_ple.unlink()
                corrupt = b"!" * len(ple_data)
                q6_ple.write_bytes(corrupt)
                with self.assertRaises(Problem) as bad_sha:
                    store.ensure(
                        shard2, lambda *_: None, lambda: None, import_only=True
                    )
                self.assertEqual(bad_sha.exception.code, "CHECKSUM_MISMATCH")
                self.assertEqual(q6_ple.read_bytes(), corrupt)
                self.assertFalse(q8_shard2.exists())
                # Download mode falls back to upstream if legacy Q6 PLE is corrupt.
                store.ensure(shard2, lambda *_: None, lambda: None, import_only=False)
                self.assertEqual(downloads, [shard2.path])
                self.assertTrue(store.installed(shard2))

                # Insufficient free space for non-CoW fallback copy fails cleanly.
                store.remove(shard2)
                q6_ple.write_bytes(ple_data)
                no_space = type("Usage", (), {"total": 1, "used": 1, "free": 0})()
                with (
                    patch.object(PinnedStore, "_try_ficlone", return_value=False),
                    patch("managed_assets.shutil.disk_usage", return_value=no_space),
                    self.assertRaises(Problem) as full,
                ):
                    store.ensure(
                        shard2, lambda *_: None, lambda: None, import_only=True
                    )
                self.assertEqual(full.exception.code, "DISK_SPACE_REQUIRED")
                self.assertFalse(q8_shard2.exists())
                self.assertFalse((models / (shard2.path + ".reuse.tmp")).exists())

                # When CoW clone succeeds, reuse succeeds even without full copy headroom.
                def fake_ficlone(src_fd, dst_fd):
                    os.lseek(src_fd, 0, os.SEEK_SET)
                    os.write(dst_fd, os.read(src_fd, len(ple_data) + 1))
                    return True

                with (
                    patch.object(
                        PinnedStore, "_try_ficlone", side_effect=fake_ficlone
                    ),
                    patch("managed_assets.shutil.disk_usage", return_value=no_space),
                ):
                    store.ensure(
                        shard2, lambda *_: None, lambda: None, import_only=True
                    )
                self.assertTrue(store.installed(shard2))
                self.assertEqual(q8_shard2.read_bytes(), ple_data)

                # FD leak guard via public API: errors after opening src_fd still close it.
                store.remove(shard2)
                opened_src_fds = []
                closed_fds = []
                real_open = os.open
                real_close = os.close
                real_mkdir = Path.mkdir

                def track_open(path, *args, **kwargs):
                    fd = real_open(path, *args, **kwargs)
                    if Path(path) == q6_ple:
                        opened_src_fds.append(fd)
                    return fd

                def track_close(fd):
                    closed_fds.append(fd)
                    real_close(fd)

                def fail_after_src_open(self_path, *args, **kwargs):
                    if opened_src_fds:
                        raise OSError("boom")
                    return real_mkdir(self_path, *args, **kwargs)

                with (
                    patch("managed_assets.os.open", side_effect=track_open),
                    patch("managed_assets.os.close", side_effect=track_close),
                    patch.object(Path, "mkdir", autospec=True, side_effect=fail_after_src_open),
                    self.assertRaises(OSError),
                ):
                    store.ensure(
                        shard2, lambda *_: None, lambda: None, import_only=True
                    )
                self.assertEqual(len(opened_src_fds), 1)
                self.assertIn(opened_src_fds[0], closed_fds)
                self.assertEqual(
                    MODEL_MEMORY["qwen4-35b"].tiered_prefill_rows,
                    int(QWEN4_35B_CUDA_STANDARD["DS4_PREFILL_CHUNK"]),
                )
                self.assertEqual(prefill_rows("unknown-model", "vram", 128), 128)
            finally:
                core.close()


if __name__ == "__main__":
    unittest.main()
