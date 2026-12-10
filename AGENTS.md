# Numerical and performance investigation

When a numerical mismatch or a performance regression is found, investigate
the corresponding upstream implementations and previous repository research
before changing the kernel or its dispatch. This is a standing user instruction.

- Consult the relevant Transformers implementation for model semantics,
  dtypes, masks, operation order and rounding boundaries. Include Diffusers
  for the Qwen Image pipeline, DiT and VAE.
- Inspect the corresponding Strata and llama.cpp/ggml kernels, wrappers,
  capability checks and tests. Check actual model and operation coverage.
- Search this repository's architecture notes, performance reports,
  diagnostics, CUDA/Metal implementations and similar investigated cases.
  Reuse established findings where their assumptions match the current case.
- Record the exact source revisions and paths, the observed difference,
  transferable findings, incompatible assumptions and the chosen approach
  in the task's diagnostic or performance report before implementation.
- Verify the change on identical isolated inputs, then repeat the independent
  full-model gate. Preserve frozen numerical criteria and distinguish static
  comparisons from measured performance results.

Apply this investigation again when a subsequent difference is found; an
earlier source audit does not explain a new discrepancy automatically.

# Periodic upstream research

- Review Strata, antirez/ds4, llama.cpp/ggml and Transformers weekly for
  changes that can improve the Qwen4-35B Q8_0 CUDA path. Check merged changes,
  release notes and open experiments for model, quantization and hardware
  coverage. Record relevant revisions, paths and local verification criteria
  in the Qwen4 roadmap or its performance report.
- Check MTP first at every review. Track Qwen's official drafter revisions,
  sidecar loading, verifier correctness, accepted-token throughput, sampling,
  rollback and checkpoint/resume. Compare the updated drafter with target-only
  and the embedded draft on the local Q8_0 baseline using the performance
  harness and frozen numerical gates.

# Metal inference optimization

Follow `docs/roadmaps/metal-inference-performance-20261102.md` and update its
progress ledger after each experiment. Work on one model at a time, starting
with Flash Next Q2 streamed, then Qwen3.8-27B streamed.

- Profile before choosing an optimization and profile again after improvements.
- For every kernel, dispatch, scheduling or inference-workflow optimization,
  revisit the relevant upstream code and local research before implementation;
  record exact revisions, paths, applicability and alternatives in its report.
  An earlier audit is not a substitute for this per-intervention comparison.
- Measure prefill, decode and request latency separately. Allow phase/shape/
  capability-specific dispatch when it preserves the model's semantics.
- Track small gains and evaluate coherent bundles against a frozen baseline.
  Do not reject a component solely because it gains less than 1–2%; distinguish
  measured gains from noise and validate bundle correctness and total speedup.

# Adaptive memory orchestration and demand-driven residency

Follow `docs/architecture/adaptive-memory-orchestration.md` for all current and
future LLMs, vision encoders, native suite adapters (image, embedding, audio,
video) and accelerator backends.

- **Hardware-adaptive sizing**: derive budgets, tiling tiers, cache expansion
  and reclaim buckets from actual runtime free/total memory (`VRAM/Unified →
  RAM → SSD`), never from fixed GPU-specific constants or single-model
  whitelists.
- **Demand-driven weight loading**: never eagerly map optional/auxiliary
  weights (vision projectors, image/embedding/media adapters) at startup. Load
  weights only when a request needs them, keep them resident across a logical
  batch (e.g. `ds4_engine_vision_batch_begin`/`end`), and release them once the
  operation finishes whenever headroom is needed by experts, KV cache, or other
  models.
- **Hierarchy-preserving reclaim**: tiered MoE expert caches must remain
  reclaimable under `EXPERT_POLICY=stable` (using `ds4_qwen4_reclaim_plan.h`),
  demote hot evicted slots `VRAM → RAM` asynchronously before freeing device
  memory when host RAM allows, and prefer untiled/resident fast paths whenever
  headroom suffices before scaling progressively to tiled/streamed execution
  and only lastly session parking.
- **Exhaustive contracts**: register every `ds4_model_family` in
  `ds4_lifecycle_caps.h` (exhaustive `switch` with `-Werror=switch`), keep
  `suite_prepare_chat` and `suite_collect_victims` symmetric across all
  `SUITE_MODELS`, and run `make test-memory-policy-contracts
  test-memory-policy-matrix test-qwen4-reclaim-plan
  test-qwen-image-cache-budget` after any lifecycle, planner, vision, config,
  or suite memory change. Keep CPU-only contract tests and hardware-verified
  gates explicitly separated (`NOT_VERIFIED_ON_HARDWARE` for untested backends
  or models).

# Temporary artifacts and closeout

- Use a dedicated scratch directory for each experiment. Reuse one verified
  input when possible and remove per-run caches as soon as the evidence needed
  for comparison has been collected. On WSL, check free space on the Windows
  volume that holds the virtual disk as well as inside Linux before large
  writes or downloads.
- At the end of the work, record revisions, commands, hashes, raw metrics and
  the decision in the task report. Then remove the run's disposable checkpoint
  copies, failed downloads, intermediate builds and duplicate tensor dumps from
  `.test-tmp` and `performance-results`. Keep fixtures, frozen baselines and
  evidence referenced by tests or reports, including artifacts needed to
  reproduce a discrepancy. Verify the cleanup and report any large artifact
  kept for a pending experiment.
