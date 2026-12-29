---
id: overview:project-overview
category: overviews
snapshot: da97fe58cd07
summary: High-level project summary, metrics, and architecture diagram.
---

[Back to Wiki Index](../../index.md)

# DS4 / ExMekh Core — Overview Report

> Generated deterministically from GroundControl IR | Snapshot: `da97fe58cd07`


DS4 / ExMekh Core pilot: adaptive memory orchestration, Qwen4 MoE reclaim planning, and Qwen-VL vision token budgeting.

## Summary Metrics

| Dimension | Value |
|---|---|
| Specifications / Nodes | 17 |
| Code Bindings | 13 |
| Instructions | 3 |
| Pending Approvals | 0 |
| Last Run | R003 (PASSED) |
| Last Verified Run | R003 |

## Architecture Diagram

```mermaid
flowchart TD
    C001["C001: Hardware-Adaptive Sizing and Hierarchy-Preserving Reclaim"]
    D001["D001: DS4 Adaptive Memory & Multimodal Budget Architecture"]
    FM001["FM001: DS4 Managed Memory & Context Admission Model"]
    FM002["FM002: DS4 Qwen-VL Vision Grid Token Budget Model"]
    FM003["FM003: DS4 Qwen4 MoE Expert Reclaim Plan Model"]
    S001["S001: Model Graph Geometry & Monotonic Prefill Sizing"]
    S002["S002: Maximum Context Admission Binary Search"]
    S003["S003: Replacement Worker Memory Accounting & Credit Conservation"]
    S004["S004: Qwen-VL Vision Grid Token Budget Planner"]
    S005["S005: Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h)"]
    T001["T001: Lean 4 <-> Python/C++ Differential Conformance Suite"]
    THM001["THM001: Monotonicity and Upper Bound of worst_case_graph_bytes"]
    THM002["THM002: Exact Optimality and Termination of max_context Binary Search"]
    THM003["THM003: Defect Proof: ReplacementMemory.credit Drops Reclaimed RAM at Zero Free Bytes"]
    THM004["THM004: Defect Proof: Elongated Aspect Ratio Overshoots Vision max_tokens & Verified Post-Clamp Fix"]
    THM005["THM005: Universal Conservation, Safety, and Bucket Bound of Qwen4 Reclaim Plan"]
    THM006["THM006: Counterexamples: Reclaim Plan Coldest-First Skip & 2-Arena 85% Override"]
    D001 -->|"parent_of"| C001
    D001 -->|"parent_of"| S001
    D001 -->|"parent_of"| S002
    S002 -->|"depends_on"| S001
    D001 -->|"parent_of"| S003
    S003 -->|"depends_on"| S001
    D001 -->|"parent_of"| S004
    D001 -->|"parent_of"| S005
    S005 -->|"depends_on"| S001
    S005 -->|"depends_on"| S002
    C001 -->|"constrains"| S001
    C001 -->|"constrains"| S002
    C001 -->|"constrains"| S003
    C001 -->|"constrains"| S004
    C001 -->|"constrains"| S005
    FM001 -->|"formalizes"| S001
    FM001 -->|"formalizes"| S002
    FM001 -->|"formalizes"| S003
    FM002 -->|"formalizes"| S004
    FM003 -->|"formalizes"| S005
    FM001 -->|"parent_of"| THM001
    THM001 -->|"formalizes"| S001
    THM001 -->|"depends_on"| FM001
    FM001 -->|"parent_of"| THM002
    THM002 -->|"formalizes"| S002
    THM002 -->|"depends_on"| FM001
    FM001 -->|"parent_of"| THM003
    THM003 -->|"formalizes"| S003
    THM003 -->|"depends_on"| FM001
    FM002 -->|"parent_of"| THM004
    THM004 -->|"formalizes"| S004
    THM004 -->|"depends_on"| FM002
    FM003 -->|"parent_of"| THM005
    THM005 -->|"formalizes"| S005
    THM005 -->|"depends_on"| FM003
    FM003 -->|"parent_of"| THM006
    THM006 -->|"formalizes"| S005
    THM006 -->|"depends_on"| FM003
    T001 -->|"verifies"| S001
    T001 -->|"verifies"| S002
    T001 -->|"verifies"| S003
    T001 -->|"verifies"| S004
    T001 -->|"verifies"| S005
    T001 -->|"verifies"| THM001
    T001 -->|"verifies"| THM002
    T001 -->|"verifies"| THM003
    T001 -->|"verifies"| THM004
    T001 -->|"verifies"| THM005
    T001 -->|"verifies"| THM006
```
