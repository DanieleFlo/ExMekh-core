---
id: S001
kind: contract
category: entities
scope: ds4.memory.graph
revision: 1
status: active
effective_policy: approval_required
policy_source: D001
snapshot: da97fe58cd07
---

# S001 — Model Graph Geometry & Monotonic Prefill Sizing

Compute native context graph memory footprints and a monotonic upper-bound envelope across tiered prefill chunk thresholds.

- **Kind:** `contract` | **Status:** `active` | **Revision:** `1`
- **Scope:** `ds4.memory.graph` | **Effective Policy:** `approval_required` (from `D001`)

## Purpose

Compute native context graph memory footprints and a monotonic upper-bound envelope across tiered prefill chunk thresholds.


## Inputs

- model: str, mode: str, tokens: int >= 0, mtp: bool

## Outputs

- bytes: int >= 0 (graph memory footprint or worst-case envelope)

## Preconditions

- tokens >= 0 and tiered_prefill_thresholds is strictly descending in min_tokens with non-increasing caps

## Postconditions

- worst_case_graph_bytes(mode, t1) <= worst_case_graph_bytes(mode, t2) for all t1 <= t2 and worst_case_graph_bytes(mode, t) >= graph_bytes(s, prefill_rows(mode, s)) for all 1 <= s <= t

## Requirements

### Requirement: REQ-01 (`ubiquitous`)

ModelMemory.prefill_rows SHALL return min(tokens, effective_chunk_cap) after applying tiered_prefill_thresholds in tiered mode.

### Requirement: REQ-02 (`state_driven`)

WHILE tiered_prefill_thresholds is strictly descending in min_tokens with non-increasing caps, ModelMemory.worst_case_graph_bytes SHALL return a monotonically non-decreasing upper bound over all step sizes 1..tokens.

### Requirement: REQ-03 (`ubiquitous`)

Graph byte estimators (qwen27_graph_bytes, flash_graph_bytes, qwen4_35b_graph_bytes) SHALL be non-negative and monotonically non-decreasing in tokens and rows.

## Scenarios

#### Scenario: Qwen4-35B tiered threshold transition
- **GIVEN** a qwen4-35b descriptor with thresholds ((131072, 512), (65536, 1024))
- **WHEN** worst_case_graph_bytes is evaluated at 65536 and 65537 tokens
- **THEN** the value at 65537 is at least the value at 65536 so slider validation never hides an OOM step

## Code Bindings

- `B001` → `tools.managed_memory.qwen27_graph_bytes` in `tools/managed_memory.py` (`resolved`)
- `B002` → `tools.managed_memory.flash_graph_bytes` in `tools/managed_memory.py` (`resolved`)
- `B003` → `tools.managed_memory.qwen4_35b_graph_bytes` in `tools/managed_memory.py` (`resolved`)
- `B004` → `tools.managed_memory.ModelMemory` in `tools/managed_memory.py` (`resolved`)
- `B005` → `tools.managed_memory.prefill_rows` in `tools/managed_memory.py` (`resolved`)
- `B006` → `tools.managed_memory.context_bytes` in `tools/managed_memory.py` (`resolved`)

## Backlinks (Referenced By)

- [D001 — DS4 Adaptive Memory & Multimodal Budget Architecture](../entities/d001-ds4-adaptive-memory-multimodal-budget-architecture.md) (`parent_of`)
- [S002 — Maximum Context Admission Binary Search](../entities/s002-maximum-context-admission-binary-search.md) (`depends_on`)
- [S003 — Replacement Worker Memory Accounting & Credit Conservation](../concepts/s003-replacement-worker-memory-accounting-credit-conservation.md) (`depends_on`)
- [S005 — Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h)](../concepts/s005-cooperative-qwen4-moe-expert-reclaim-plan-ds4-qwen4-reclaim-plan.md) (`depends_on`)
- [C001 — Hardware-Adaptive Sizing and Hierarchy-Preserving Reclaim](../concepts/c001-hardware-adaptive-sizing-and-hierarchy-preserving-reclaim.md) (`constrains`)
- [FM001 — DS4 Managed Memory & Context Admission Model](../entities/fm001-ds4-managed-memory-context-admission-model.md) (`formalizes`)
- [THM001 — Monotonicity and Upper Bound of worst_case_graph_bytes](../concepts/thm001-monotonicity-and-upper-bound-of-worst-case-graph-bytes.md) (`formalizes`)
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](../entities/t001-lean-4-python-c-differential-conformance-suite.md) (`verifies`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
