"""Differential conformance tests pairing Lean 4 proofs (`formal/DS4/`) with live DS4 code."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from managed_memory import (  # noqa: E402
    GIB,
    MODEL_MEMORY,
    ModelMemory,
    ReplacementMemory,
    max_context,
    qwen4_35b_graph_bytes,
)


def test_thm001_worst_case_graph_bytes_monotonic_and_unsorted_counterexample() -> None:
    """Differential check for THM001 (`DS4.ManagedMemory.worst_case_graph_bytes_*`)."""
    desc = MODEL_MEMORY["qwen4-35b"]
    probe_points = [
        1,
        512,
        1024,
        4096,
        65535,
        65536,
        65537,
        100000,
        131071,
        131072,
        131073,
        200000,
        262144,
    ]
    envelope = [desc.worst_case_graph_bytes("tiered", t, False) for t in probe_points]
    assert envelope == sorted(envelope), "worst_case_graph_bytes must be non-decreasing"

    for idx, t in enumerate(probe_points):
        for s in probe_points[: idx + 1]:
            actual = desc.graph_bytes(s, desc.prefill_rows("tiered", s), False)
            assert actual <= envelope[idx]

    # Lean counterexample witness: ascending threshold list makes (131072, 512) dead code.
    bad_desc = ModelMemory(
        max_tokens=262144,
        stream_binding_bytes=0,
        metal_kv_row_bytes=2048,
        modes=frozenset({"tiered"}),
        graph_bytes=qwen4_35b_graph_bytes,
        tiered_prefill_rows=2048,
        tiered_prefill_thresholds=((65536, 1024), (131072, 512)),
    )
    assert bad_desc.prefill_rows("tiered", 200000) == 1024
    assert desc.prefill_rows("tiered", 200000) == 512


def test_thm002_max_context_binary_search_exact_boundary() -> None:
    """Differential check for THM002 (`DS4.ManagedMemory.max_context_binary_search_exact`)."""
    host = {
        "backend": "cuda",
        "system": "Linux",
        "unified_memory": False,
        "ram_bytes": 64 * GIB,
        "ram_available_bytes": 48 * GIB,
        "execution_device_uuid": "GPU-TEST",
        "devices": [
            {
                "uuid": "GPU-TEST",
                "name": "NVIDIA GeForce RTX 3090",
                "compute": "8.6",
                "total_bytes": 24 * GIB,
                "free_bytes": 18 * GIB,
            }
        ],
    }
    k = max_context("qwen4-35b", "tiered", host, weight_bytes=0)
    desc = MODEL_MEMORY["qwen4-35b"]
    assert 0 < k <= desc.max_tokens
    budget = 18 * GIB - desc.tiered_dense_reserve - 2 * GIB
    assert desc.worst_case_graph_bytes("tiered", k, False) <= budget
    if k < desc.max_tokens:
        host_kv_next = desc.tiered_attn_layers * ((k + 1 + 3) // 4 * 4) * 2048
        assert (
            host_kv_next + 2 * GIB > host["ram_available_bytes"]
            or desc.worst_case_graph_bytes("tiered", k + 1, False) > budget
        )


def test_thm003_replacement_memory_credit_zero_ram_defect_witness() -> None:
    """Differential check for THM003: confirms live falsy-zero bug in `ReplacementMemory.credit`."""
    rm = ReplacementMemory(ram_bytes=8 * GIB, stream_ram_bytes=4 * GIB)

    # Exact Lean 4 counterexample: free == 0 is falsy on tools/managed_memory.py:287.
    host_zero = {
        "unified_memory": True,
        "ram_bytes": 32 * GIB,
        "ram_available_bytes": 0,
        "ram_stream_available_bytes": 0,
    }
    rm.credit(host_zero)
    assert host_zero["ram_available_bytes"] == 0
    assert host_zero["ram_stream_available_bytes"] == 0

    # With 1 byte free, the exact same credit call adds +8 GiB / +4 GiB and respects ram_bytes cap.
    host_one = {
        "unified_memory": True,
        "ram_bytes": 32 * GIB,
        "ram_available_bytes": 1,
        "ram_stream_available_bytes": 1,
    }
    rm.credit(host_one)
    assert host_one["ram_available_bytes"] == 1 + 8 * GIB
    assert host_one["ram_stream_available_bytes"] == 1 + 4 * GIB
    assert host_one["ram_available_bytes"] <= host_one["ram_bytes"]


def test_thm004_vision_budget_elongated_overshoot_witness() -> None:
    """Differential check for THM004 against live `vision_budget.qwen_image_tokens`."""
    agent_python = ROOT / "agent" / ".venv" / "bin" / "python"
    if not agent_python.is_file():
        pytest.skip("agent/.venv not available")
    script = (
        "import json; "
        "from exmekh_agent.exmekh_bridge.providers.vision_budget import qwen_image_tokens; "
        "print(json.dumps({"
        "'elongated_200_to_1': qwen_image_tokens(10000, 50, 100), "
        "'extreme': qwen_image_tokens(10000, 1, 10), "
        "'square': qwen_image_tokens(1024, 1024, 100)"
        "}))"
    )
    proc = subprocess.run(
        [str(agent_python), "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout)
    # Lean 4 counterexample confirmed on live Python code: 10000x50 @ max=100 yields 141 > 100.
    assert res["elongated_200_to_1"] == 141
    assert res["elongated_200_to_1"] > 100
    assert res["extreme"] == 316
    assert res["square"] <= 100


def test_thm005_thm006_reclaim_plan_cpp_differential_conformance(tmp_path: Path) -> None:
    """Compile and run live C++ `ds4_qwen4_reclaim_plan.h` against Lean 4 THM005/THM006 witnesses."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")

    cpp_src = tmp_path / "check_reclaim.cpp"
    cpp_bin = tmp_path / "check_reclaim"
    cpp_src.write_text(
        f"""
#include <cassert>
#include <iostream>
#include "{(ROOT / "ds4_qwen4_reclaim_plan.h").as_posix()}"

int main() {{
    // THM006 witness 1: [100, 900, 100] skips colder arena 1 and picks [0, 2]
    std::vector<qwen4_reclaim::candidate> xs = {{
        {{0, 100, 100, 1, false}},
        {{1, 900, 900, 2, false}},
        {{2, 100, 100, 3, false}},
        {{3, 500, 500, 0, true}},
        {{4, 0, 0, 0, false}},
    }};
    auto p1 = qwen4_reclaim::build_plan(xs, 32);
    assert(p1.eligible_bytes == 1100);
    assert(p1.offered_bytes == 200);
    assert(p1.groups.size() == 2);
    assert(p1.groups[0].indices.size() == 1 && p1.groups[0].indices[0] == 0);
    assert(p1.groups[1].indices.size() == 1 && p1.groups[1].indices[0] == 2);

    // THM006 witness 2: skewed 2-arena cache exceeds 85% via 2-arena fallback
    std::vector<qwen4_reclaim::candidate> ys = {{
        {{0, 900, 900, 1, false}},
        {{1, 100, 100, 2, false}},
    }};
    auto p2 = qwen4_reclaim::build_plan(ys, 6);
    assert(p2.eligible_bytes == 1000);
    assert(p2.offered_bytes == 900);
    assert(p2.offered_bytes * 20 > p2.eligible_bytes * 17);
    assert(p2.groups.size() <= 6);

    // THM005 witness: 12 arenas packed into <= 6 geometric buckets, conservation holds
    std::vector<qwen4_reclaim::candidate> zs;
    for (size_t i = 0; i < 12; ++i) {{
        zs.push_back({{i, (uint64_t)(512ULL << 20), (uint64_t)(512ULL << 20), i + 1, i == 0}});
    }}
    auto p3 = qwen4_reclaim::build_plan(zs, 8);
    assert(p3.groups.size() <= 6);
    uint64_t sum_bytes = 0;
    for (const auto &g : p3.groups) {{
        sum_bytes += g.device_bytes;
        for (size_t idx : g.indices) assert(idx != 0);
    }}
    assert(sum_bytes == p3.offered_bytes);
    assert(p3.offered_bytes <= (p3.eligible_bytes * 17ULL) / 20ULL);
    std::cout << "OK" << std::endl;
    return 0;
}}
""",
        encoding="utf-8",
    )
    subprocess.run([gxx, "-std=c++17", "-O2", str(cpp_src), "-o", str(cpp_bin)], check=True)
    proc = subprocess.run([str(cpp_bin)], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"
