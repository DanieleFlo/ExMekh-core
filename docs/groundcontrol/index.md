# DS4 / ExMekh Core — LLM Wiki Index

> Content-oriented knowledge catalog compiled from GroundControl IR | Snapshot: `da97fe58cd07`
> Start here when querying repository knowledge; raw immutable sources live in `raw/`, chronological history in [log.md](log.md).

## Overviews (7)

- [DS4 / ExMekh Core — Agent Suggestions Report](wiki/overviews/agent-suggestions.md) — Firsthand AI-agent friction notes and improvement proposals.
- [DS4 / ExMekh Core — Architecture Report](wiki/overviews/architecture.md) — Domains, modules, components, and architectural decisions.
- [DS4 / ExMekh Core — Governance Report](wiki/overviews/governance.md) — Protected specifications, inherited policies, and HITL approval history.
- [DS4 / ExMekh Core — Overview Report](wiki/overviews/project-overview.md) — High-level project summary, metrics, and architecture diagram.
- [DS4 / ExMekh Core — Traceability Report](wiki/overviews/traceability.md) — End-to-end links from specifications to code bindings and formal artifacts.
- [DS4 / ExMekh Core — Verification Report](wiki/overviews/verification.md) — Latest verification run checks, diagnostics, and test results.
- [DS4 / ExMekh Core — Workflows Report](wiki/overviews/workflows.md) — Configurable agent workflows, state transitions, and approval gates.

## Entities (Domains, Specs, Contracts, Models) (8)

- [D001 — DS4 Adaptive Memory & Multimodal Budget Architecture](wiki/entities/d001-ds4-adaptive-memory-multimodal-budget-architecture.md) — Coordinate hardware-adaptive memory sizing, replacement worker accounting, MoE expert reclaim planning, and vision token budgeting across…
- [FM001 — DS4 Managed Memory & Context Admission Model](wiki/entities/fm001-ds4-managed-memory-context-admission-model.md) — DS4 Managed Memory & Context Admission Model
- [FM002 — DS4 Qwen-VL Vision Grid Token Budget Model](wiki/entities/fm002-ds4-qwen-vl-vision-grid-token-budget-model.md) — DS4 Qwen-VL Vision Grid Token Budget Model
- [FM003 — DS4 Qwen4 MoE Expert Reclaim Plan Model](wiki/entities/fm003-ds4-qwen4-moe-expert-reclaim-plan-model.md) — DS4 Qwen4 MoE Expert Reclaim Plan Model
- [S001 — Model Graph Geometry & Monotonic Prefill Sizing](wiki/entities/s001-model-graph-geometry-monotonic-prefill-sizing.md) — Compute native context graph memory footprints and a monotonic upper-bound envelope across tiered prefill chunk thresholds.
- [S002 — Maximum Context Admission Binary Search](wiki/entities/s002-maximum-context-admission-binary-search.md) — Find the exact greatest fitting context length up to max_tokens via upper-mid binary search over a monotonic memory envelope.
- [S004 — Qwen-VL Vision Grid Token Budget Planner](wiki/entities/s004-qwen-vl-vision-grid-token-budget-planner.md) — Estimate merged 32x32 visual patch token counts mirroring ds4_image_qwen3vl_plan and embed prompt placeholders.
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](wiki/entities/t001-lean-4-python-c-differential-conformance-suite.md) — Lean 4 <-> Python/C++ Differential Conformance Suite

## Concepts (Invariants, Constraints, Theorems) (9)

- [C001 — Hardware-Adaptive Sizing and Hierarchy-Preserving Reclaim](wiki/concepts/c001-hardware-adaptive-sizing-and-hierarchy-preserving-reclaim.md) — Guarantee every memory budget, context limit, and reclaim decision respects physical device bounds without single-GPU hardcoding.
- [S003 — Replacement Worker Memory Accounting & Credit Conservation](wiki/concepts/s003-replacement-worker-memory-accounting-credit-conservation.md) — Bound memory credited back to a host snapshot when replacing an outgoing managed worker without exceeding physical totals or dropping…
- [S005 — Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h)](wiki/concepts/s005-cooperative-qwen4-moe-expert-reclaim-plan-ds4-qwen4-reclaim-plan.md) — Partition coldest non-permanent MoE expert arenas into bounded geometric buckets without reclaiming permanent arenas or exceeding the…
- [THM001 — Monotonicity and Upper Bound of worst_case_graph_bytes](wiki/concepts/thm001-monotonicity-and-upper-bound-of-worst-case-graph-bytes.md) — Monotonicity and Upper Bound of worst_case_graph_bytes
- [THM002 — Exact Optimality and Termination of max_context Binary Search](wiki/concepts/thm002-exact-optimality-and-termination-of-max-context-binary-search.md) — Exact Optimality and Termination of max_context Binary Search
- [THM003 — Defect Proof: ReplacementMemory.credit Drops Reclaimed RAM at Zero Free Bytes](wiki/concepts/thm003-defect-proof-replacementmemory-credit-drops-reclaimed-ram-at-zer.md) — Defect Proof: ReplacementMemory.credit Drops Reclaimed RAM at Zero Free Bytes
- [THM004 — Defect Proof: Elongated Aspect Ratio Overshoots Vision max_tokens & Verified Post-Clamp Fix](wiki/concepts/thm004-defect-proof-elongated-aspect-ratio-overshoots-vision-max-tokens.md) — Defect Proof: Elongated Aspect Ratio Overshoots Vision max_tokens & Verified Post-Clamp Fix
- [THM005 — Universal Conservation, Safety, and Bucket Bound of Qwen4 Reclaim Plan](wiki/concepts/thm005-universal-conservation-safety-and-bucket-bound-of-qwen4-reclaim-.md) — Universal Conservation, Safety, and Bucket Bound of Qwen4 Reclaim Plan
- [THM006 — Counterexamples: Reclaim Plan Coldest-First Skip & 2-Arena 85% Override](wiki/concepts/thm006-counterexamples-reclaim-plan-coldest-first-skip-2-arena-85-overr.md) — Counterexamples: Reclaim Plan Coldest-First Skip & 2-Arena 85% Override

## Comparisons & Decisions (0)

_No pages in this category yet._

## Raw Source Summaries (1)

- [Summary — DS4 Adaptive Memory Orchestration Architecture](wiki/summaries/2026-12-15-ds4-adaptive-memory-orchestration-architecture.md) — Canonical DS4 architecture specification for hardware-adaptive memory hierarchy (VRAM/Unified -> RAM -> SSD), demand-driven vision/adapter…

## Raw Sources — Immutable (1)

- [2026-12-15-ds4-adaptive-memory-orchestration-architecture.md](raw/2026-12-15-ds4-adaptive-memory-orchestration-architecture.md) _(immutable raw source)_
