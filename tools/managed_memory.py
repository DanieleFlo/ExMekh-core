"""Memory bounds for the pinned managed models and their native launch profiles."""

import os
from collections.abc import Callable
from dataclasses import dataclass

from managed_hardware import cuda_device
from qwen_flash_launcher import FLASH_CUDA_STANDARD, QWEN4_35B_CUDA_STANDARD

GIB = 2**30
CUDA_RESERVE = 2 * GIB  # Driver, dynamic workspaces and checkpoints outside the graph.
QWEN27_RTX3090_MTP_RESERVE = 1280 * 2**20
METAL_RUNTIME = GIB // 4
VISION_RUNTIME = GIB // 2
PREFILL_ROWS = {
    "vram": 2048,
    "unified": 64,
    "ssd": 64,
    "tiered": int(FLASH_CUDA_STANDARD["DS4_PREFILL_CHUNK"]),
}
CUDA_MODES = frozenset({"vram", "tiered"})
FLASH_DENSE_RESERVE = 21 * GIB // 4  # Pinned Flash Q2 has 5.14 GiB fixed CUDA weights.
# Pinned UD-Q8_K_XL trunk only. NextN is disabled for this profile.
# One Q8_0 projection, double-buffered staging and one active top-8 layer.
_QWEN4_35B_PROJECTION = 2048 * 512 // 32 * 34
QWEN4_35B_DENSE_RESERVE = (
    4_679_062_016 + (2 * (128 + 8 * 2) + 8 * 3) * _QWEN4_35B_PROJECTION + GIB // 2
)


def qwen27_graph_bytes(tokens, rows, mtp=False):
    # ds4.c:qwen_graph_context_memory_estimate. Graph tensors and GDN are FP32.
    kv = 16 * 2 * tokens * 4 * 256 * 4
    projection = max(10240 + 6144 + 48 + 48, 12288 + 1024 + 1024)
    scratch = rows * (7 * 5120 + projection + 6144 + 2 * 17408 + 1) * 4
    recurrent = 48 * ((6144 + 2 * 16 * 128) * 4 + 48 * 128 * 128) * 4
    graph = kv + scratch + recurrent + (5120 + 248320) * 4
    if mtp:
        # qwen_graph_mtp_memory_estimate at the native default of two drafts.
        graph += 2 * tokens * 4 * 256 * 4
        graph += ((rows + 6) * 5120 + 3 * 248320) * 4 + 3 * recurrent
    return graph


def flash_graph_bytes(tokens, rows, mtp=False):
    # ds4.c:ds4_context_memory_estimate_with_prefill_mode includes snapshot headroom.
    blocks = tokens // 4 + 1
    raw = 13 * tokens * 2 * 2 * 256 * 2 + tokens * 16
    index = 13 * (tokens * 128 * 4 + blocks * 128 * 2)
    scratch = rows * (12 * 10240 + 24 * 2560 + 11 * (2560 + 2 * 640) + 2 * blocks) * 4
    recurrent = 3 * 36 * (48 * 128 * 128 + 3 * 10240) * 4
    if mtp:
        # The native admission estimate already reserves NextN KV and two
        # recurrent snapshots. Add the private NextN workspace and PLE history.
        embeddings, vocab, channels = 2560, 248320, 4
        logits = 2 * vocab
        hidden = 3 * (1 + 3 * (channels + 1) + channels) * embeddings
        argmax = 1 + 2 * ((vocab + 4095) // 4096)
        ple_snapshots = 2 * 3 * 3 * channels * embeddings
        scratch += (logits + hidden + argmax + ple_snapshots) * 4
    return raw + index + scratch + recurrent


def qwen4_35b_graph_bytes(tokens, rows, mtp=False):
    # ds4.c:ds4_context_memory_estimate_with_prefill_mode for Qwen4-35B-A3B
    # (10 trunk QSA attention layers, 30 GDN linear layers, E=2048, n_hc=4,
    # n_experts_used=8, ff_exp=512, lin_v_head=32, lin_conv_dim=8192).
    blocks = tokens // 4 + 1
    raw = 10 * tokens * 2 * 2 * 256 * 2 + tokens * 16
    index = 10 * (tokens * 128 * 4 + blocks * 128 * 2)
    scratch = (
        rows * (12 * 8192 + 24 * 2048 + 9 * (2048 + 2 * 512) + 2 * blocks) * 4
    )
    recurrent = 3 * 30 * (32 * 128 * 128 + 3 * 8192) * 4
    return raw + index + scratch + recurrent


@dataclass(frozen=True)
class ModelMemory:
    max_tokens: int
    stream_binding_bytes: int
    metal_kv_row_bytes: int
    modes: frozenset[str]
    graph_bytes: Callable[[int, int, bool], int]
    vision_modes: frozenset[str] = frozenset()
    cuda_vision_parks_text: bool = False
    cuda_suite_mode: str = "vram"
    metal_suite_modes: frozenset[str] = frozenset()
    tiered_dense_reserve: int = 0
    tiered_attn_layers: int = 0
    tiered_recommended_tokens: int = 65536
    tiered_prefill_rows: int = 0
    tiered_prefill_thresholds: tuple[tuple[int, int], ...] = ()

    def prefill_rows(self, mode, tokens):
        rows = (
            self.tiered_prefill_rows or PREFILL_ROWS[mode]
            if mode == "tiered"
            else PREFILL_ROWS[mode]
        )
        if mode == "tiered":
            for min_tokens, cap in self.tiered_prefill_thresholds:
                if tokens > min_tokens:
                    rows = min(rows, cap)
                    break
        return min(tokens, rows)

    def worst_case_graph_bytes(self, mode, tokens, mtp=False):
        """Monotonic upper bound over 1..tokens so slider validation never hides an OOM step."""
        peak = self.graph_bytes(tokens, self.prefill_rows(mode, tokens), mtp)
        if mode == "tiered":
            for min_tokens, _ in self.tiered_prefill_thresholds:
                if tokens > min_tokens:
                    peak = max(
                        peak,
                        self.graph_bytes(
                            min_tokens, self.prefill_rows(mode, min_tokens), mtp
                        ),
                    )
        return peak


# GGUF metadata and tensor sizes for the exact hashes pinned in managed_catalog.
MODEL_MEMORY = {
    "qwen27": ModelMemory(
        max_tokens=262144,
        stream_binding_bytes=1042944000,
        metal_kv_row_bytes=4096,
        modes=frozenset({"vram", "unified", "ssd"}),
        graph_bytes=qwen27_graph_bytes,
        vision_modes=frozenset({"vram", "unified", "ssd"}),
        cuda_vision_parks_text=True,
        cuda_suite_mode="vram",
    ),
    "flash": ModelMemory(
        max_tokens=262144,
        stream_binding_bytes=675430400,
        metal_kv_row_bytes=1024,
        modes=frozenset({"ssd", "tiered"}),
        graph_bytes=flash_graph_bytes,
        vision_modes=frozenset({"tiered"}),
        cuda_suite_mode="tiered",
        metal_suite_modes=frozenset({"ssd"}),
        tiered_dense_reserve=FLASH_DENSE_RESERVE,
        tiered_attn_layers=13,
        tiered_recommended_tokens=65536,
        tiered_prefill_rows=int(FLASH_CUDA_STANDARD["DS4_PREFILL_CHUNK"]),
    ),
    "qwen4-35b": ModelMemory(
        max_tokens=262144,
        stream_binding_bytes=0,
        metal_kv_row_bytes=2048,
        modes=frozenset({"tiered"}),
        graph_bytes=qwen4_35b_graph_bytes,
        vision_modes=frozenset({"tiered"}),
        cuda_suite_mode="tiered",
        tiered_dense_reserve=QWEN4_35B_DENSE_RESERVE,
        tiered_attn_layers=10,
        tiered_recommended_tokens=65536,
        tiered_prefill_rows=int(QWEN4_35B_CUDA_STANDARD["DS4_PREFILL_CHUNK"]),
        tiered_prefill_thresholds=((131072, 512), (65536, 1024)),
    ),
}


def _cuda_runtime_reserve(model, device, mtp):
    # The measured reserve applies to the pinned Qwen27 + MTP CUDA profile.
    if (
        model == "qwen27"
        and mtp
        and device
        and device.get("name") == "NVIDIA GeForce RTX 3090"
        and device.get("compute") == "8.6"
        and device.get("total_bytes") == 24 * GIB
    ):
        return QWEN27_RTX3090_MTP_RESERVE
    return CUDA_RESERVE


@dataclass(frozen=True)
class ReplacementMemory:
    gpu_uuid: str | None = None
    vram_bytes: int = 0
    ram_bytes: int = 0
    stream_ram_bytes: int = 0
    startup_device_bytes: int | None = None
    sample_anonymous_ram: bool = False

    @classmethod
    def observed(
        cls, before, after, profile, weights, vision, device_bytes=None, *, mtp_bytes=0
    ):
        model, mode, tokens = (
            profile[key] for key in ("model_id", "mode_id", "context_tokens")
        )
        descriptor = MODEL_MEMORY[model]
        if mode == "ssd":
            weights = descriptor.stream_binding_bytes
        mtp = profile["mtp"]
        reserve = (
            _cuda_runtime_reserve(model, cuda_device(before), mtp)
            if mode in CUDA_MODES
            else METAL_RUNTIME
        )
        vision_resident = vision + VISION_RUNTIME if vision else 0
        if descriptor.cuda_vision_parks_text and mode == "vram":
            # Resident CUDA vision maps the encoder only while the text graph is parked.
            vision_resident = 0
        resident = (
            weights
            + vision_resident
            + mtp_bytes
            + context_bytes(model, mode, tokens, mtp)
            + reserve
        )

        def released(old, current):
            return (
                min(resident, max(0, old - current))
                if old is not None and current is not None
                else 0
            )

        if mode in CUDA_MODES:
            previous, current = cuda_device(before), cuda_device(after)
            if previous and current and previous["uuid"] == current["uuid"]:
                return cls(
                    gpu_uuid=previous["uuid"],
                    vram_bytes=released(previous["free_bytes"], current["free_bytes"]),
                    startup_device_bytes=device_bytes,
                    sample_anonymous_ram=mode == "tiered",
                )
        if (
            mode in {"unified", "ssd"}
            and before.get("unified_memory")
            and after.get("unified_memory")
        ):
            return cls(
                ram_bytes=released(
                    before.get("ram_available_bytes"), after.get("ram_available_bytes")
                ),
                stream_ram_bytes=released(
                    before.get("ram_stream_available_bytes"),
                    after.get("ram_stream_available_bytes"),
                ),
                startup_device_bytes=device_bytes,
            )
        return cls()

    def sample(self, hardware, worker, pid):
        vram = hardware.worker_vram(pid, self.gpu_uuid) if self.gpu_uuid else None
        device_bytes = (
            worker.device_memory()
            if vram is None and self.startup_device_bytes is not None
            else None
        )
        ram = hardware.worker_anonymous_ram(pid) if self.sample_anonymous_ram else None
        return vram, device_bytes, ram

    def credit(self, host, worker_vram=None, device_bytes=None, worker_ram=None):
        delta = (
            device_bytes - self.startup_device_bytes
            if device_bytes is not None and self.startup_device_bytes is not None
            else 0
        )
        if self.gpu_uuid:
            device = cuda_device(host)
            if device and device["uuid"] == self.gpu_uuid:
                reclaim = (
                    max(0, self.vram_bytes + delta)
                    if worker_vram is None
                    else worker_vram
                )
                device["free_bytes"] = min(
                    device["total_bytes"], device["free_bytes"] + reclaim
                )
        if (
            worker_ram is not None
            and host.get("ram_available_bytes") is not None
            and host.get("ram_bytes")
        ):
            host["ram_available_bytes"] = min(
                host["ram_bytes"], host["ram_available_bytes"] + worker_ram
            )
        if host.get("unified_memory") and host.get("ram_bytes"):
            for key, reclaim in (
                ("ram_available_bytes", self.ram_bytes),
                ("ram_stream_available_bytes", self.stream_ram_bytes),
            ):
                if host.get(key):
                    host[key] = min(
                        host["ram_bytes"], host[key] + max(0, reclaim + delta)
                    )


def prefill_rows(model, mode, tokens):
    """Return the qualified prefill chunk size for a model, mode and context."""
    descriptor = MODEL_MEMORY.get(model)
    if descriptor is None:
        return min(tokens, PREFILL_ROWS[mode])
    return descriptor.prefill_rows(mode, tokens)


def context_bytes(model, mode, tokens, mtp=False):
    """Use the native graph geometry, including the launcher's prefill capacity."""
    descriptor = MODEL_MEMORY[model]
    return descriptor.graph_bytes(tokens, descriptor.prefill_rows(mode, tokens), mtp)


def metal_reserve():
    value = os.environ.get("DS4_METAL_HOST_RESERVE_BYTES", "")
    if value.isascii() and value.isdecimal() and len(value) <= 20:
        reserve = int(value)
        if reserve <= 2**64 - 1:
            return reserve
    return 2 * GIB


def max_context(
    model, mode, host, weight_bytes, vision_bytes=0, *, mtp=False, mtp_bytes=0
):
    """Find the greatest fitting integer at or below the model's own maximum."""
    descriptor = MODEL_MEMORY[model]
    if mode not in descriptor.modes:
        return 0
    vision = vision_bytes + VISION_RUNTIME if vision_bytes else 0
    auxiliary = mtp_bytes + vision
    if mode == "vram":
        device = cuda_device(host)
        if not device:
            return 0
        budget = (
            min(device["free_bytes"], device["total_bytes"])
            - weight_bytes
            - mtp_bytes
            - _cuda_runtime_reserve(model, device, mtp)
        )
        if descriptor.cuda_vision_parks_text:
            # On CUDA, ds4.c parks the text and MTP graphs before running
            # Vision and releases the encoder mapping before restoring them.
            if vision > budget:
                return 0
        else:
            budget -= vision

        def fits(tokens):
            rows = min(tokens, PREFILL_ROWS[mode])
            # ds4_cuda.cu:qwen35_attention_gemm_rows_launch reuses one FP32 score matrix.
            scores = tokens * rows * 4 if rows >= 512 else 0
            return context_bytes(model, mode, tokens, mtp) + scores <= budget

    elif mode == "tiered":
        device = cuda_device(host)
        available_ram = host.get("ram_available_bytes")
        if not device or device["compute"] != "8.6" or not available_ram:
            return 0
        budget = (
            min(device["free_bytes"], device["total_bytes"])
            - descriptor.tiered_dense_reserve
            - CUDA_RESERVE
            - auxiliary
        )

        def fits(tokens):
            # Budget host K/V for every attention layer. Count full raw KV
            # in the GPU estimate too, allowing for transfer workspaces.
            host_kv = descriptor.tiered_attn_layers * ((tokens + 3) // 4 * 4) * 2048
            return (
                host_kv + CUDA_RESERVE <= available_ram
                and descriptor.worst_case_graph_bytes(mode, tokens, mtp) <= budget
            )

    elif mode in {"ssd", "unified"}:
        metal = host.get("metal") or {}
        available = host.get(
            "ram_stream_available_bytes" if mode == "ssd" else "ram_available_bytes"
        )
        if (
            host["backend"] != "metal"
            or host["system"] != "Darwin"
            or not host["unified_memory"]
            or not host["ram_bytes"]
            or not available
            or not metal.get("working_set_bytes")
            or not metal.get("max_buffer_bytes")
        ):
            return 0
        minimum_weights = (
            descriptor.stream_binding_bytes if mode == "ssd" else weight_bytes
        )
        if descriptor.stream_binding_bytes > metal["max_buffer_bytes"]:
            return 0
        budget = (
            min(available, host["ram_bytes"], metal["working_set_bytes"])
            - metal_reserve()
            - METAL_RUNTIME
            - minimum_weights
            - auxiliary
        )
        graphs = (
            2 if mode == "ssd" else 1
        )  # Live graph and the transactional restore graph.

        def fits(tokens):
            # Per-layer K/V and Flash QSA keys are separate buffers.
            return (
                tokens * descriptor.metal_kv_row_bytes <= metal["max_buffer_bytes"]
                and graphs * context_bytes(model, mode, tokens, mtp) <= budget
            )

    else:
        return 0

    low, high = 0, descriptor.max_tokens
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    return low
