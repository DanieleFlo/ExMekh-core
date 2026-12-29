---
id: T001
kind: test
category: entities
scope: ds4.conformance
revision: 1
status: active
effective_policy: mutable
policy_source: project.default
snapshot: da97fe58cd07
---

# T001 — Lean 4 <-> Python/C++ Differential Conformance Suite

Lean 4 <-> Python/C++ Differential Conformance Suite

- **Kind:** `test` | **Status:** `active` | **Revision:** `1`
- **Scope:** `ds4.conformance` | **Effective Policy:** `mutable` (from `project.default`)

## Details

- **Description:** Exercises live tools/managed_memory.py, vision_budget.py, and compiled ds4_qwen4_reclaim_plan.h against Lean 4 THM001..THM006 properties and counterexamples.
- **Method:** differential
- **Path:** tests/test_groundcontrol_conformance.py

## Outgoing Relations

- `verifies` → [S001 — Model Graph Geometry & Monotonic Prefill Sizing](../entities/s001-model-graph-geometry-monotonic-prefill-sizing.md)
- `verifies` → [S002 — Maximum Context Admission Binary Search](../entities/s002-maximum-context-admission-binary-search.md)
- `verifies` → [S003 — Replacement Worker Memory Accounting & Credit Conservation](../concepts/s003-replacement-worker-memory-accounting-credit-conservation.md)
- `verifies` → [S004 — Qwen-VL Vision Grid Token Budget Planner](../entities/s004-qwen-vl-vision-grid-token-budget-planner.md)
- `verifies` → [S005 — Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h)](../concepts/s005-cooperative-qwen4-moe-expert-reclaim-plan-ds4-qwen4-reclaim-plan.md)
- `verifies` → [THM001 — Monotonicity and Upper Bound of worst_case_graph_bytes](../concepts/thm001-monotonicity-and-upper-bound-of-worst-case-graph-bytes.md)
- `verifies` → [THM002 — Exact Optimality and Termination of max_context Binary Search](../concepts/thm002-exact-optimality-and-termination-of-max-context-binary-search.md)
- `verifies` → [THM003 — Defect Proof: ReplacementMemory.credit Drops Reclaimed RAM at Zero Free Bytes](../concepts/thm003-defect-proof-replacementmemory-credit-drops-reclaimed-ram-at-zer.md)
- `verifies` → [THM004 — Defect Proof: Elongated Aspect Ratio Overshoots Vision max_tokens & Verified Post-Clamp Fix](../concepts/thm004-defect-proof-elongated-aspect-ratio-overshoots-vision-max-tokens.md)
- `verifies` → [THM005 — Universal Conservation, Safety, and Bucket Bound of Qwen4 Reclaim Plan](../concepts/thm005-universal-conservation-safety-and-bucket-bound-of-qwen4-reclaim-.md)
- `verifies` → [THM006 — Counterexamples: Reclaim Plan Coldest-First Skip & 2-Arena 85% Override](../concepts/thm006-counterexamples-reclaim-plan-coldest-first-skip-2-arena-85-overr.md)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
