# Qwen3.8-27B Live Inference Audit Fixes (2026-12-03)

## Context

The mandatory server diagnostics audit (`GET /v1/diagnostics`, `--diagnostics-jsonl`, `tools/server_audit.py`, integrated in commit `9816c44`) was run across the live suites (`tests/test_agentic_api.py` and `agent/tests/` with `--run-live`) against `ds4-server` on RTX 3090 (`sm_86`) with `gguf/Qwen3.8-27B-UD-Q4_K_S.gguf`, `gguf/mmproj-Qwen3.8-27B-F16.gguf`, `--ctx 22593`, and `--mtp` (`gguf/mtp-Qwen3.8-27B-Q4_0.gguf`).

The audit surfaced five concrete server/inference defects:

1. **Bug #1 — KV cache duplication on interactive pause/resume (`TOKEN_CONSERVATION_MISMATCH` + mid-generation `response_frontier`)**:
   - Observed in `agent/tests/test_live_e2e.py::test_live_e2e_file_edit_and_delete` (`[]` and `[ORIGINAL]`).
   - On pause (`interactive_suspend` in `ds4_interactive_runtime.h:494`), the pre-thinking `j->response_frontier` (captured at prompt length `7604`) is dropped when the paused job unwinds.
   - On resume (`ds4_server.c:21352`), `needs_post_response_frontier` captures a new `j->response_frontier` at the mid-generation paused frontier (`7710`, already containing `<think>...</think>` and the partial `<tool_call>`).
   - When the resumed turn completes, `canonicalize_tool_checkpoint` (`ds4_server.c:22924`) restores `7710` and appends the full 94-token visible assistant suffix on top of `7710` (`target=7804`), duplicating the thinking block and partial tool call inside the live KV cache for all subsequent turns.
   - Additionally, `ds4_server.c:20712` copies `saved->frontier` (`7710`) into `j->req.prompt`, while `interactive_prompt_tokens` (`ds4_server.c:21072`) returns billing `prompt_tokens = 7604`, producing `cached=7710 > prompt=7604` in logs/diagnostics, and `interactive_pause` returns early at `ds4_server.c:22279` without calling `server_diag_record_finish(diag, "interactive_pause", ...)`.

2. **Bug #2 — Double 2.4 GB SSD checkpoint write + redundant 450 ms SSD restore on interactive pause/resume**:
   - Observed on every `edit_file` pause/resume: `AGENT_CONTEXT_CHECKPOINT` writes `1.23 GB` (`973.5 ms`) for the paused frontier (`7710`), then `interactive_stage_rollback` (`ds4_interactive_checkpoint.h:85-124`) restores `rollback->resident` (`7398`) into `slot->session`, writes a second `1.19 GB` (`934.5 ms`) rollback checkpoint to SSD, and restores `paused` (`7710`) back from SSD (`~450 ms`); on the immediate resume (`ds4_server.c:20721`), `agent_context_checkpoint_restore` reads `paused` (`7710`) from SSD **again** (`449.3 ms`) even though `slot->session` already holds the untouched live frontier.

3. **Bug #3 — 10×–17× CUDA small/medium-prefill throughput cliff (`25–89 t/s` vs `530–675 t/s`)**:
   - Observed across live turns (`span=90` -> `3347 ms / 27 t/s`, `span=216` -> `5004 ms / 43 t/s`, `span=292` -> `5674 ms / 51 t/s` vs `span=618` -> `1205 ms / 513 t/s`, `span=1478` -> `2480 ms / 596 t/s`) and post-response canonicalizations (`94–120` tokens taking `3.5–4.8 s`).

4. **Bug #4 — `WASTED_POST_RESPONSE_REBUILD` before `SKILL_RETURN`**:
   - Observed in `tests/test_agentic_api.py` and every skill-returning `agent/tests/test_live_e2e.py` test: `canonicalize_tool_checkpoint` runs eagerly after `response.completed` (e.g., after `exit_agent`), and the immediately following `operation=return` request executes `skill_frame_restore` and discards the rebuilt KV state completely.

5. **Bug #5 — Redundant `AGENT_CONTEXT_RESTORE` before `SKILL_RETURN`**:
   - Observed in `tests/test_agentic_api.py::test_skill_return_survives_unrelated_structured_title_request`: when an unrelated request (e.g., title generation) evicts an agent context to SSD and the next request is `operation=return`, `ds4_server.c:20721` unconditionally reads the saved agent-context checkpoint from SSD (`104–450 ms`) only for `ds4_server.c:20816` (`skill_frame_restore`) to overwrite `slot->session` milliseconds later.

---

## Upstream & Local Research Audit for Bug #3 (CUDA Small/Medium Prefill)

### Exact Source Revisions and Paths Consulted

| Source | Revision / Pin | Paths | Transferable Findings & Incompatible Assumptions |
| --- | --- | --- | --- |
| **Transformers** | `d4fcbccd0966ace9505b9cbd3041d28ad822d8a7` (pinned in `docs/performance/managed-qwen27-prefill-20261112.md`) | `src/transformers/models/qwen3_5/modeling_qwen3_5.py` (`Qwen3_5GatedDeltaNet.forward`, `Qwen3_5Attention`) | Gated DeltaNet updates recurrent state in causal order with FP32 gates; full attention applies causal mask + RoPE + sigmoid output gate. Semantics are independent of batch/chunk size; changing batch dispatch must preserve causal order and FP32 GDN state updates. Does not imply bit-exact identity between quantized matvec and cuBLAS GEMM. |
| **llama.cpp / ggml** | `5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a` (vendored in `cuda/mmq/VENDOR.md`) and `1a064ab0921238c1daa397d6f4a900ef33884de2` (cited in `docs/performance/managed-qwen27-prefill-20261112.md`) | `cuda/mmq/{VENDOR.md,mmq.cuh,mmvq.cu,ds4_mmq.cu}`, upstream `src/models/qwen35.cpp`, `ggml/src/ggml-cuda/{ggml-cuda.cu,mmq.cu}` | Upstream switches from vector kernels (`MMVQ`) to matrix kernels (`MMQ` / cuBLAS GEMM) at small batch sizes (typically `n_tok >= 8`), and uses batched attention without a serial `6..511` gap or a `prompt_len < 512` token-by-token wall. ggml defaults and MMQ packing are not drop-in replacements for DS4's calibrated Qwen27 kernels. |
| **Strata** | `6674a0065fb96bacde33e3eb10f91a1df86f95f2` (cited in `docs/performance/managed-qwen27-prefill-20261112.md`) | `src/prefill/{prefill.cpp,gemm.cu,moe_mmq.cu}` | Confirms weight preparation / dequantization amortizes across multiple rows once `n_tok` exceeds small batch crossover. MoE/HIP/streaming assumptions are incompatible with resident dense Qwen27 CUDA. |
| **ExMekh / ds4** | `0fb8886` (`HEAD`) | `ds4.c:80949` (`ds4_session_sync_internal`), `ds4.c:64559` (`qwen_graph_mtp_catchup_rows`), `ds4_cuda.cu:34270` (`qwen38_ud_matmul`), `ds4_cuda.cu:37112` (`qwen35_quant_k_matmul`), `ds4_cuda.cu:37781-37975` (`qwen35_attention_gemm_rows_launch`, `ds4_gpu_qwen35_full_attention_rows_tensor_impl`), `ds4_cuda.cu:38131` (`qwen35_gdn_rows_kernel`), `docs/performance/managed-qwen27-prefill-20261112.md`, `docs/performance/qwen38-qualification-2026-09-17.md`, `docs/performance/qwen36-performance-ledger.md` | Directly reveals three misaligned dispatch thresholds that create the cliff on CUDA resident Qwen27. Notably, commit `3d814f0d` already enabled `n_tok >= 5` dequant+cuBLAS GEMM in `qwen35_quant_k_matmul` for `DS4_QWEN_STAGE_DRAFT_VERIFY`, and `qwen38_ud_matmul` already uses `n_tok >= 8` dequant+cuBLAS GEMM. Metal/SSD streaming paths (`metal_streamed_rows`) must remain untouched. |

### Observed Baseline Measurements (RTX 3090 `sm_86`, Qwen3.8-27B-UD-Q4_K_S + MTP)

Measured on isolated identical token sequences using a dedicated probe (`qwen_small_prefill_probe`, prefix `6144` tokens synced at `675.1 t/s`, compact device-frontier reset between spans):

| `base_pos` | `span` | `tok_mode` ms (t/s) | `row_mode` ms (t/s) | `mtp_catchup_rows` ms | Prod `ds4_session_sync` ms (t/s) | Active Bottleneck |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 6144 | 16 | 549.1 (29.1) | 950.8 (16.8) | 3.6 | 607.0 (26.4) | `ds4.c` forces token-mode (`span < 128`); `row_mode` uses F32 matvec + serial attn |
| 6144 | 32 | 1196.0 (26.8) | 1766.3 (18.1) | 5.6 | 1201.4 (26.6) | idem |
| 6144 | 48 | 1779.6 (27.0) | 2411.3 (19.9) | 7.6 | 1813.5 (26.5) | idem |
| 6144 | 64 | 2409.2 (26.6) | 3214.7 (19.9) | 10.0 | 2615.1 (24.5) | idem |
| 6144 | 96 | 3707.1 (25.9) | 4897.3 (19.6) | 16.7 | 3515.7 (27.3) | idem |
| 6144 | 128 | 4626.2 (27.7) | 1644.7 (77.8) | 22.1 | 1675.7 (76.4) | `quant_k` switches to GEMM (`>=128`), but `full_attention` stays serial (`<512`) |
| 6144 | 192 | 7108.8 (27.0) | 2351.8 (81.6) | 30.2 | 2286.0 (84.0) | `full_attention` serial O(ctx) kernel (`qwen35_attention_rows_kernel`) |
| 6144 | 256 | 9507.4 (26.9) | 3097.2 (82.7) | 40.2 | 2916.5 (87.8) | idem |
| 6144 | 384 | — | 4304.8 (89.2) | 64.5 | 4518.3 (85.0) | idem (**4.52 s for 384 tokens**) |
| 6144 | 512 | — | 870.1 (588.5) | 75.3 | 961.5 (532.5) | `full_attention` switches to `qwen35_attention_gemm_rows_launch` (**5.2× faster**) |
| 6144 | 640 | — | 1146.0 (558.5) | 99.9 | 1312.2 (487.7) | GEMM + GEMM attention |
| 0 | 32 | 1325.0 (24.2) | 1441.6 (22.2) | 5.8 | 1029.0 (31.1) | `ds4.c` forces token-mode (`prompt->len < 512`) |
| 0 | 64 | 2106.5 (30.4) | 2730.6 (23.4) | 11.5 | 2161.8 (29.6) | idem |
| 0 | 128 | 4264.6 (30.0) | 397.4 (322.1) | 22.4 | 4484.7 (28.5) | `prompt->len < 512` blocks 11× faster `row_mode` |
| 0 | 256 | 8643.3 (29.6) | 548.6 (466.7) | 40.0 | 8674.2 (29.5) | `prompt->len < 512` blocks 15.8× faster `row_mode` |
| 0 | 384 | — | 750.5 (511.7) | 57.0 | 13146.6 (29.2) | `prompt->len < 512` blocks **17.5× faster** `row_mode` |
| 0 | 512 | — | 857.0 (597.4) | 86.3 | 899.3 (569.3) | `row_mode` enabled |

Key observations:
- `qwen_graph_mtp_catchup_rows` is NOT the bottleneck (`3.6–99.9 ms` across `16..640` tokens, ~6400 t/s).
- `qwen35_gdn_rows_kernel` runs the exact same FP32 causal recurrence for both `n_tokens == 1` and `n_tokens > 1`, keeping the `128×128` recurrent state in registers across rows.
- The 10×–17× cliff comes solely from three misaligned CUDA dispatch gates:
  1. `ds4_cuda.cu:37937`: `qwen35_attention_gemm_rows_launch` (pure FP32 `cublasSgemm`) gated at `n_tokens >= 512u`, leaving `6 <= n_tokens < 512` on the serial O(ctx) `qwen35_attention_rows_kernel`.
  2. `ds4_cuda.cu:37112`: `qwen35_quant_k_matmul` dequant+cuBLAS GEMM gated at `n_tok >= 128u` (for non-draft stages), whereas `qwen38_ud_matmul` already uses `n_tok >= 8u` and `external_drafts` already uses `n_tok >= 5u`.
  3. `ds4.c:80949`: `ds4_session_sync_internal` gated on `prompt->len < 512 || span < 128` even on CUDA.

---

## Chosen Approach

1. **Bug #3 (CUDA Qwen27 small/medium prefill dispatch)**:
   - In `ds4_cuda.cu:37937` (`ds4_gpu_qwen35_full_attention_rows_tensor_impl`): lower the pure-FP32 `qwen35_attention_gemm_rows_launch` threshold from `n_tokens >= 512u` to `n_tokens >= 8u && (position_start + n_tokens >= 64u || n_tokens >= 64u)` (closing the entire `8..511` serial attention gap without adding cuBLAS launch overhead on tiny cold batches).
   - In `ds4_cuda.cu:37112` (`qwen35_quant_k_matmul`): align non-draft GEMM crossover with `qwen38_ud_matmul` (`n_tok >= 8u`, keeping F16 gate/up enabled when `n_tok >= 128u` — matching `qwen38_ud_matmul`'s F32/TF32-below-128 policy — or verifying F16 vs F32 timing and accuracy on isolated inputs before finalizing).
   - In `ds4.c:80949` (`ds4_session_sync_internal`): on CUDA (`e->backend == DS4_BACKEND_CUDA`), dispatch `qwen_graph_forward_rows` for `span >= 8` (or calibrated crossover `span >= 16` from post-change sweep) regardless of `prompt->len < 512`, while preserving `DS4_QWEN_TRACE_DIR` token-exact tracing and keeping Metal/ROCm dispatch unchanged.
   - Verify on isolated inputs: compare logits against token-mode F32 reference, verify `tests/qwen_mtp_catchup_probe`, `tests/test_server_resident_frontier`, and re-sweep `span = 8..640` at `base_pos = 0` and `6144`.

2. **Bug #1 (Interactive pause/resume KV duplication & diagnostics)**:
   - Store the original pre-thinking `resident_kv_frontier response_frontier` on `interactive_entry` (freed in `interactive_release_payload` / `interactive_entry_free`).
   - Move `j->response_frontier` into `e->response_frontier` on `interactive_suspend` and restore it back into `j->response_frontier` on resume (`ds4_server.c:21352`) instead of recapturing a corrupted mid-generation frontier at `7710`. If the slot was evicted while paused (invalidating the device frontier), leave `j->response_frontier.valid = false` so canonicalization falls back safely without duplicating tokens.
   - Record clean `finish_reason = "interactive_pause"` and decode/publish timestamps in `ds4_server.c:22268`, add `interactive_resumed` + `sync_prompt_tokens` awareness in `ds4_server_diagnostics.h` and `tools/server_audit.py`.

3. **Bug #2 (Double SSD checkpoint write + redundant SSD restore on interactive pause/resume)**:
   - Keep the paused frontier live on the slot (`e->live_on_slot = true`, with `e->paused_frontier` tokens recorded) without writing `paused` or `rollback` to SSD at pause time (`0 ms` SSD I/O on the common pause->resume path!).
   - On immediate resume (`same_context` + live session matches `e->paused_frontier`), resume directly from the live GPU session (`0 ms` SSD read).
   - Lazily spill both `paused` and `rollback->checkpoint` to SSD ONLY if another job actually evicts the slot (`!same_context` in `generate_job_inner`), preserving all eviction/budget invariants.
   - If cancelled/expired while still live on the slot (never spilled), hand off `rollback->resident` + `rollback->binding` to `slot->pending_rollback` under `tool_mu` so the slot worker restores the compact VRAM frontier (`~5 ms`) on the next job without ever mutating `slot->session` from a control thread.
   - Also in `ds4_server.c:20716`, when a disk `agent_context_checkpoint` exists on the slot and `same_context && !saved->restore_pending` with matching live tokens, skip the redundant SSD read.

4. **Bug #5 (Redundant `AGENT_CONTEXT_RESTORE` before `SKILL_RETURN`)**:
   - Before calling `agent_context_checkpoint_restore` in `generate_job_inner`, check if `j->req.agentic_return` resolves a matching `return_frame` (`skill_frame_matches_request`). If so, skip the SSD read of `saved`, still copy `slot->active_system_prefix`, and unlink/remove the stale `saved` checkpoint after `skill_frame_restore` + sync succeed.

5. **Bug #4 (Wasted post-response rebuild before `SKILL_RETURN`)**:
   - Defer `API_RESPONSES` post-response canonicalization on `server_slot` (`slot->deferred_canon`, owning the moved pre-thinking `resident_kv_frontier` + `visible_suffix` + `expected_live_tokens`) whenever `j->response_frontier.valid` is available.
   - On the next request for the slot:
     - If `SKILL_RETURN` (`will_restore_skill`) or unrelated non-saving context switch -> drop `slot->deferred_canon` at `0 ms` cost (zero wasted rebuild!).
     - If `REUSE_RESPONSES_VISIBLE` or `REUSE_RESPONSES_TOOL_OUTPUT` -> restore `deferred_canon.frontier` once (`~5–10 ms`) and fuse `visible_suffix + next_request_suffix` into **one** single batched prefill!
     - If `agent_context_checkpoint_save` (eviction with pending tool calls) or `interactive_capture_rollback` needs the canonical live state -> materialize `slot->deferred_canon` immediately on demand.

---

## Verification Results

### 1. Isolated CUDA Micro-Verification (Bug #3, RTX 3090 `sm_86`, Qwen3.8-27B-UD-Q4_K_S + MTP)

Same identical token sequence, compact device-frontier reset between spans, `ds4_cuda.cu` GEMM attention (`n_tokens >= 8 && (position_start + n_tokens >= 64 || n_tokens >= 64)`) + Q4/Q5/Q6_K cuBLAS GEMM (`n_tok >= 8`, F16 gate/up from `128`) + `ds4.c` CUDA row dispatch (`span >= 12`, calibrated from the measured crossover: at `span=8`, `tok_mode` is `277.2 ms` vs `row_mode` `392.3 ms`; at `span=12`, `row_mode` wins at `363.5 ms` vs `tok_mode` `456.4 ms`):

| `base_pos` | `span` | Baseline `sync_ms` (t/s) | Post-fix `sync_ms` (t/s) | Speedup | `argmax_match` | Cosine vs `tok_mode` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6144 | 12 | ~456.4 (26.3) | 363.5 (33.0) | **1.26×** | 1 | 0.9999952 |
| 6144 | 16 | 607.0 (26.4) | 371.5 (43.1) | **1.63×** | 1 | 0.9999869 |
| 6144 | 32 | 1201.4 (26.6) | 355.3 (90.1) | **3.38×** | 1 | 0.9999992 |
| 6144 | 48 | 1813.5 (26.5) | 380.3 (126.2) | **4.77×** | 1 | 0.9993808 |
| 6144 | 64 | 2615.1 (24.5) | 412.3 (155.2) | **6.34×** | 1 | 0.9999995 |
| 6144 | 96 | 3515.7 (27.3) | 479.7 (200.1) | **7.33×** | 1 | 0.9999784 |
| 6144 | 128 | 1675.7 (76.4) | 425.2 (301.1) | **3.94×** | 1 | 0.9999704 |
| 6144 | 192 | 2286.0 (84.0) | 577.1 (332.7) | **3.96×** | 1 | 0.9999891 |
| 6144 | 256 | 2916.5 (87.8) | 595.1 (430.2) | **4.90×** | 1 | 0.9794714 |
| 6144 | 384 | 4518.3 (85.0) | 769.4 (499.1) | **5.87×** | — | — |
| 6144 | 512 | 961.5 (532.5) | 1024.6 (499.7) | ~1.00× | — | — |
| 0 | 32 | 1029.0 (31.1) | 346.0 (92.5) | **2.97×** | 1 | 0.9999999 |
| 0 | 64 | 2161.8 (29.6) | 376.9 (169.8) | **5.74×** | 1 | 0.9999999 |
| 0 | 128 | 4484.7 (28.5) | 426.2 (300.4) | **10.52×** | 1 | 0.9999980 |
| 0 | 256 | 8674.2 (29.5) | 550.2 (465.3) | **15.77×** | 1 | 0.9998084 |
| 0 | 384 | 13146.6 (29.2) | 713.0 (538.6) | **18.44×** | — | — |
| 0 | 512 | 899.3 (569.3) | 926.7 (552.5) | ~0.97× | — | — |

- `tests/qwen_mtp_catchup_probe` (`Qwen3.8-27B-UD-Q4_K_S.gguf` + `mtp-Qwen3.8-27B-Q4_0.gguf`): all 6 checks `bit_exact: true` (`pos=0, 1, 512, 513`, output consumers, execution context).
- `tests/test_server_resident_frontier` (with `DS4_TEST_MTP=gguf/mtp-Qwen3.8-27B-Q4_0.gguf`): `PASS cold prefill: evaluated=180 prompt=180, no replay, logits bit-exact` and `PASS: system/skill restore, corruption rejection, and compact rollback are bit-exact`.

### 2. Unit & Build Verification

- `ds4-server`, `ds4-server-suite`, `ds4_server_test`, `tests/test_server_interactive`, `tests/test_server_resident_frontier` built cleanly with zero new warnings.
- `ds4_server_test`: PASS (including `test_slot_deferred_canon_and_interactive_diag`).
- `tests/test_server_interactive`: PASS (including `test_live_pause_rollback_handoff_and_frontier_preservation`).
- Python `ruff check`, `agent/tests/test_server_audit.py`, `tests/test_managed_core.py`: PASS.

### 3. Full-Model Live Audit Gate

Executed against rebuilt `./ds4-server --cuda -m gguf/Qwen3.8-27B-UD-Q4_K_S.gguf --vision gguf/mmproj-Qwen3.8-27B-F16.gguf --ctx 22593 --host 127.0.0.1 --mtp --port 18080`:

- **`tests/test_agentic_api.py`** (16/16 live tests PASS, 1 skipped `DS4_AGENTIC_MODEL_REPORT`, 33 inference requests):
  - **`violations=0`, `anomalies=0`** (previously reported `WASTED_POST_RESPONSE_REBUILD` and redundant `AGENT_CONTEXT_RESTORE` before `SKILL_RETURN`).
  - `test_skill_return_survives_unrelated_structured_title_request` (`seq=28`): `states=[cache:agentic-return -> prefill -> skill_return -> frontier:vram -> decode -> response_published]` — redundant SSD `AGENT_CONTEXT_RESTORE` completely eliminated (`0 ms`), cold 107-token title prompt ran in `544 ms` (`197 t/s`).
- **`agent/tests/` live suite (`--run-live`)** (13 selected live tests covering `test_live_e2e_file_edit_and_delete[]`, `test_live_e2e_file_edit_and_delete[ORIGINAL]`, `test_live_e2e_interactive_file_creation`, `test_live_e2e_single_skill_file_creation`, `test_live_e2e_multi_turn_execution_history_preserves_prior_tools`, `test_live_e2e_deep_agent_tool_execution`, `test_images_live.py`, `test_title_generation.py`, `test_turn_cancellation.py`; 70 inference requests):
  - **`violations=0`, `anomalies=0` across all 13/13 audit reports and all 70 requests**.
  - Both `test_live_e2e_file_edit_and_delete[]` and `test_live_e2e_file_edit_and_delete[ORIGINAL]` PASSED cleanly (previously ERROR in teardown with `TOKEN_CONSERVATION_MISMATCH` + 12 anomalies):
    - `interactive_pause` (`seq=4`): `finish=interactive_pause`, `0 ms` SSD checkpoint write (previously `1.91 s` / `2.42 GB` written + `450 ms` readback).
    - `interactive=resume` (`seq=5`): `ctx=7693..7693(+0)`, `prefill=0ms`, `0 ms` SSD restore (previously `449 ms` / `1.23 GB` read + `TOKEN_CONSERVATION_MISMATCH`).
    - Next turn (`seq=6`): `ctx=7719..7912(+193)` (`7625` pre-thinking frontier + `94` visible suffix = `7719`, confirming zero KV duplication).
  - Small/medium live prefills improved by 4.7×–16× (`+54t`: `429 ms / 126 t/s`; `+206t`: `534 ms / 385 t/s`; `+295t`: `809 ms / 365 t/s`; `+354t`: `734 ms / 482 t/s`; cold multimodal `353t`: `728 ms / 485 t/s`).
  - Zero `WASTED_POST_RESPONSE_REBUILD` events across all `SKILL_RETURN` transitions.
