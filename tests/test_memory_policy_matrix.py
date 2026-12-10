"""Cross-model, cross-backend adaptive memory & orchestration contract tests.

Verifies static configuration consistency, launcher environments, and
architectural invariants across all model families and backends in the
repository — including models and backends not physically present on the
local test machine (Metal, ROCm, Flash Next, GLM-5.3, DeepSeek V4/V4.1).
"""

import re
import shlex
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import qwen_flash_launcher  # noqa: E402


def _parse_env_file(path: Path) -> dict[str, str]:
    out = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        out[key.strip()] = val.strip()
    return out


def _clean_env(**overrides: str) -> dict[str, str]:
    import os

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("DS4_", "CUDA_ARCH"))
    }
    env.update(overrides)
    return env


def _launcher_env_for_profile(profile: str) -> dict[str, str]:
    result = subprocess.run(
        ["bash", str(ROOT / "start-ds4-server.sh"), "--manual", "--print-command"],
        cwd=ROOT,
        env=_clean_env(DS4_BACKEND="cuda", DS4_MODEL_PROFILE=profile),
        text=True,
        capture_output=True,
        check=True,
    )
    args = shlex.split(result.stdout)
    env = {}
    for arg in args[1:]:
        if "=" not in arg:
            break
        k, v = arg.split("=", 1)
        env[k] = v
    return env


def _function_body(source: str, signature_regex: str) -> str:
    match = re.search(signature_regex, source)
    if not match:
        raise AssertionError(f"Could not find function matching {signature_regex!r}")
    brace = source.index("{", match.end() - 1)
    depth = 0
    for idx in range(brace, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[brace : idx + 1]
    raise AssertionError(f"Unclosed brace for {signature_regex!r}")


class MemoryPolicyMatrixTests(unittest.TestCase):
    """Contract tests preventing cross-model and cross-backend misalignments."""

    def test_all_tiered_cuda_profiles_enable_suite_expert_reclaim(self):
        """Every tiered CUDA profile (config/*.env, Python launcher, shell launcher)
        must enable suite expert reclaim so image/embedding/vision share VRAM cleanly."""
        tiered_envs = {
            "config/qwen4-35b-cuda-standard.env": _parse_env_file(
                ROOT / "config/qwen4-35b-cuda-standard.env"
            ),
            "config/flash-cuda-standard.env": _parse_env_file(
                ROOT / "config/flash-cuda-standard.env"
            ),
            "tools.tiered_cuda_environment(qwen4-35b)": qwen_flash_launcher.tiered_cuda_environment(
                "qwen4-35b"
            ),
            "tools.tiered_cuda_environment(flash)": qwen_flash_launcher.tiered_cuda_environment(
                "flash"
            ),
            "start-ds4-server.sh(qwen4-35b)": _launcher_env_for_profile("qwen4-35b"),
            "start-ds4-server.sh(flash)": _launcher_env_for_profile("flash"),
        }
        for name, env in tiered_envs.items():
            with self.subTest(profile=name):
                self.assertEqual(
                    env.get("DS4_CUDA_QWEN4_TIERED_CACHE"),
                    "1",
                    f"{name} must enable tiered cache",
                )
                self.assertEqual(
                    env.get("DS4_CUDA_QWEN4_SUITE_EXPERT_RECLAIM"),
                    "1",
                    f"{name} must enable DS4_CUDA_QWEN4_SUITE_EXPERT_RECLAIM=1 "
                    "so tiered experts yield VRAM to suite/vision workloads",
                )

    def test_reclaim_compatible_with_stable_policy_and_hardware_adaptive(self):
        """ds4_qwen4_reclaim.cuh must not disable reclaim under EXPERT_POLICY=stable,
        must not hardcode a 50% cap or static 7.5 GiB target list, and must demote
        evicted VRAM experts to RAM when RAM capacity allows."""
        src = (ROOT / "ds4_qwen4_reclaim.cuh").read_text(encoding="utf-8")
        build_body = _function_body(
            src, r"ds4_status\s+build\s*\([^)]*\)\s*\{"
        )
        self.assertNotIn(
            "stable_requested()",
            build_body,
            "EXPERT_POLICY=stable must NOT short-circuit expert reclaim planning",
        )
        self.assertNotIn(
            "eligible_bytes / 2",
            src,
            "Reclaim must not hardcode a 50% eligible_bytes ceiling",
        )
        self.assertNotIn(
            "{512ull << 20, 1ull << 30, 2ull << 30, 4ull << 30}",
            src,
            "Reclaim must use hardware-adaptive geometric buckets rather than a fixed 7.5 GiB cap",
        )
        release_body = _function_body(
            src, r"ds4_status\s+release\s*\(uint64_t\s*\*freed_bytes_out\)\s*\{"
        )
        self.assertTrue(
            "demote_reclaimed_arenas" in release_body or "expert_demote" in release_body,
            "Reclaiming VRAM expert arenas must demote non-RAM-resident hot slots to RAM before cudaFree",
        )
        self.assertIn(
            "expert_demote_if_valuable",
            src,
            "ds4_qwen4_reclaim.cuh must delegate VRAM -> RAM admission to the RAM cache owner",
        )
        self.assertNotIn(
            "ram_slab_capacity",
            src,
            "ds4_qwen4_reclaim.cuh must not peek into RAM cache slab internals directly",
        )

    def test_qwen_image_pipeline_uses_adaptive_tiled_vae_decode(self):
        """Qwen-Image pipeline must plan adaptive tiled VAE decode tiers instead of
        pinning every automatic request to untiled UINT64_MAX decode."""
        src = (ROOT / "ds4_qwen_image_pipeline.c").read_text(encoding="utf-8")
        self.assertNotIn(
            "ds4_qwen_image_vae_plan_decode(vae, height / 16, width / 16,\n"
            "                                             UINT64_MAX",
            src,
            "Pipeline must not hardcode untiled UINT64_MAX VAE decode planning",
        )
        self.assertIn(
            "qi_vae_decode_tiers",
            src,
            "Pipeline must delegate adaptive tiled VAE decode tier construction to the VAE owner",
        )
        self.assertNotIn(
            "top > 14",
            src,
            "Pipeline must not hardcode VAE internal halo constants",
        )
        vae_src = (ROOT / "ds4_qwen_image_vae.c").read_text(encoding="utf-8")
        self.assertIn(
            "ds4_qwen_image_vae_plan_tiled",
            vae_src,
            "VAE must construct tiled VAE decode candidate plans",
        )
        # Ensure admission_hint also considers adaptive tiled decode rather than core=0 only.
        hint_body = _function_body(
            src,
            r"ds4_qwen_image_admission\s+ds4_qwen_image_job_admission_hint\s*\([^)]*\)\s*\{",
        )
        self.assertNotIn(
            "j->decode.core",
            hint_body,
            "admission_hint must not skip or pin to a single j->decode.core field",
        )

    def test_qwen_image_vae_supports_tiled_encode(self):
        """VAE encode must support bounded tiled encoding for large reference images
        so 2K image edits fit alongside resident LLMs."""
        vae_src = (ROOT / "ds4_qwen_image_vae.c").read_text(encoding="utf-8")
        self.assertIn(
            "ds4_qwen_image_vae_plan_encode",
            vae_src,
            "VAE must expose/implement tiled encode planning",
        )

    def test_vision_is_lazy_on_demand_across_all_models_and_backends(self):
        """No model family may eagerly map its vision projector at startup, and
        all GPU backends (CUDA, Metal, ROCm) must implement projector release."""
        ds4_src = (ROOT / "ds4.c").read_text(encoding="utf-8")
        open_body = _function_body(
            ds4_src,
            r"static\s+int\s+ds4_engine_open_internal\s*\([^)]*\)\s*\{",
        )
        self.assertFalse(
            "engine_vision_map_projector" in open_body,
            "Vision projector must NEVER be eagerly mapped during ds4_engine_open_internal",
        )
        encode_body = _function_body(
            ds4_src,
            r"static\s+int\s+ds4_engine_vision_encode_image\s*\([^)]*\)\s*\{",
        )
        self.assertFalse(
            "!defined(__APPLE__) && !defined(DS4_ROCM_BUILD)" in encode_body,
            "Vision weight release must not be disabled on Metal or ROCm",
        )
        # Verify Metal and ROCm backends both implement ds4_gpu_release_aux_model_map.
        metal_src = (ROOT / "ds4_metal.m").read_text(encoding="utf-8")
        self.assertIn(
            "ds4_gpu_release_aux_model_map",
            metal_src,
            "Metal backend must implement ds4_gpu_release_aux_model_map",
        )
        rocm_files = list((ROOT / "rocm").glob("*.cuh")) + [
            ROOT / "ds4_rocm.cu",
            ROOT / "ds4_rocm_compat.cu",
        ]
        rocm_combined = "\n".join(
            p.read_text(encoding="utf-8") for p in rocm_files if p.exists()
        )
        self.assertIn(
            "ds4_gpu_release_aux_model_map",
            rocm_combined,
            "ROCm backend must implement ds4_gpu_release_aux_model_map",
        )

    def test_suite_prepare_chat_is_symmetric_across_all_suite_models(self):
        """suite_prepare_chat_locked must iterate symmetrically over all SUITE_MODELS,
        query elastic-cache capability rather than model names, refresh the catalog
        when releasing weights, and run before multimodal vision encoding."""
        src = (ROOT / "ds4_server_suite.inc").read_text(encoding="utf-8")
        body = _function_body(
            src, r"static\s+ds4_status\s+suite_prepare_chat_locked\s*\([^)]*\)\s*\{"
        )
        self.assertIn(
            "SUITE_MODELS",
            body,
            "suite_prepare_chat_locked must handle all SUITE_MODELS symmetrically",
        )
        self.assertNotIn(
            "models[SUITE_MODEL_EMBEDDING]",
            body,
            "suite_prepare_chat_locked must not hardcode only SUITE_MODEL_EMBEDDING",
        )
        self.assertIn(
            "ds4_engine_uses_elastic_cache",
            body,
            "suite_prepare_chat_locked must query engine elastic-cache capability instead of model names",
        )
        self.assertNotIn(
            "ds4_engine_is_qwen4",
            body,
            "suite_prepare_chat_locked must not whitelist a single LLM family",
        )
        self.assertIn(
            "suite_catalog_refresh",
            body,
            "suite_prepare_chat_locked must refresh the catalog snapshot after releasing adapter weights",
        )
        server_src = (ROOT / "ds4_server.c").read_text(encoding="utf-8")
        mm_body = _function_body(
            server_src,
            r"static\s+bool\s+request_tokenize_multimodal_prompt\s*\([^)]*\)\s*\{",
        )
        self.assertIn(
            "suite_prepare_chat_locked",
            mm_body,
            "Multimodal prompt encoding must prepare chat (release idle suite adapters / verify recovery) before vision",
        )
        self.assertLess(
            mm_body.index("suite_prepare_chat_locked"),
            mm_body.index("ds4_engine_vision_batch_begin"),
            "suite_prepare_chat_locked must execute before mapping the vision projector",
        )

    def test_lifecycle_uses_unified_capability_descriptor(self):
        """ds4_lifecycle.inc + ds4_lifecycle_caps.h must derive capabilities from
        a unified descriptor covering every ds4_model_family."""
        inc_src = (ROOT / "ds4_lifecycle.inc").read_text(encoding="utf-8")
        caps_path = ROOT / "ds4_lifecycle_caps.h"
        self.assertTrue(caps_path.exists(), "ds4_lifecycle_caps.h must exist")
        caps_src = caps_path.read_text(encoding="utf-8")
        combined = inc_src + "\n" + caps_src
        self.assertIn(
            "ds4_lifecycle_caps",
            inc_src,
            "ds4_lifecycle.inc must use ds4_lifecycle_caps",
        )
        ds4_h = (ROOT / "ds4.h").read_text(encoding="utf-8")
        enum_match = re.search(
            r"typedef\s+enum\s*\{([^}]+)\}\s*ds4_model_family\s*;", ds4_h
        )
        self.assertIsNotNone(enum_match, "Could not locate ds4_model_family enum in ds4.h")
        families = re.findall(r"DS4_MODEL_FAMILY_[A-Z0-9_]+", enum_match.group(1))
        self.assertGreaterEqual(len(families), 5)
        for family in families:
            with self.subTest(family=family):
                self.assertIn(
                    family,
                    combined,
                    f"lifecycle capability switch must explicitly cover {family}",
                )


if __name__ == "__main__":
    unittest.main()
