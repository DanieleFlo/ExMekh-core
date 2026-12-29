---
id: overview:traceability
category: overviews
snapshot: da97fe58cd07
summary: End-to-end links from specifications to code bindings and formal artifacts.
---

[Back to Wiki Index](../../index.md)

# DS4 / ExMekh Core — Traceability Report

> Generated deterministically from GroundControl IR | Snapshot: `da97fe58cd07`


| Spec | Kind | Policy | Code Bindings | Formal Refs |
|---|---|---|---|---|
| `C001` Hardware-Adaptive Sizing and Hierarchy-Preserving Reclaim | `constraint` | `approval_required` | - | - |
| `D001` DS4 Adaptive Memory & Multimodal Budget Architecture | `domain` | `approval_required` | - | - |
| `FM001` DS4 Managed Memory & Context Admission Model | `formal_model` | `mutable` | - | - |
| `FM002` DS4 Qwen-VL Vision Grid Token Budget Model | `formal_model` | `mutable` | - | - |
| `FM003` DS4 Qwen4 MoE Expert Reclaim Plan Model | `formal_model` | `mutable` | - | - |
| `S001` Model Graph Geometry & Monotonic Prefill Sizing | `contract` | `approval_required` | `tools.managed_memory.qwen27_graph_bytes` (resolved), `tools.managed_memory.flash_graph_bytes` (resolved), `tools.managed_memory.qwen4_35b_graph_bytes` (resolved), `tools.managed_memory.ModelMemory` (resolved), `tools.managed_memory.prefill_rows` (resolved), `tools.managed_memory.context_bytes` (resolved) | FM001, THM001, T001 |
| `S002` Maximum Context Admission Binary Search | `contract` | `approval_required` | `tools.managed_memory.metal_reserve` (resolved), `tools.managed_memory.max_context` (resolved) | FM001, THM002, T001 |
| `S003` Replacement Worker Memory Accounting & Credit Conservation | `invariant` | `approval_required` | `tools.managed_memory.ReplacementMemory` (resolved) | FM001, THM003, T001 |
| `S004` Qwen-VL Vision Grid Token Budget Planner | `contract` | `approval_required` | `agent.src.exmekh_agent.exmekh_bridge.providers.vision_budget.qwen_image_tokens` (resolved), `agent.src.exmekh_agent.exmekh_bridge.providers.vision_budget.estimated_user_content` (resolved), `ds4_image_qwen3vl_plan` (resolved) | FM002, THM004, T001 |
| `S005` Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h) | `invariant` | `approval_required` | `qwen4_reclaim::build_plan` (resolved) | FM003, THM005, THM006, T001 |
| `T001` Lean 4 <-> Python/C++ Differential Conformance Suite | `test` | `mutable` | - | - |
| `THM001` Monotonicity and Upper Bound of worst_case_graph_bytes | `theorem` | `mutable` | - | T001 |
| `THM002` Exact Optimality and Termination of max_context Binary Search | `theorem` | `mutable` | - | T001 |
| `THM003` Defect Proof: ReplacementMemory.credit Drops Reclaimed RAM at Zero Free Bytes | `theorem` | `mutable` | - | T001 |
| `THM004` Defect Proof: Elongated Aspect Ratio Overshoots Vision max_tokens & Verified Post-Clamp Fix | `theorem` | `mutable` | - | T001 |
| `THM005` Universal Conservation, Safety, and Bucket Bound of Qwen4 Reclaim Plan | `theorem` | `mutable` | - | T001 |
| `THM006` Counterexamples: Reclaim Plan Coldest-First Skip & 2-Arena 85% Override | `theorem` | `mutable` | - | T001 |
