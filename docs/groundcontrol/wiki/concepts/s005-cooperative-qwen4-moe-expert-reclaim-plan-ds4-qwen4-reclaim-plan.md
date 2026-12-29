---
id: S005
kind: invariant
category: concepts
scope: ds4.memory.reclaim
revision: 1
status: active
effective_policy: approval_required
policy_source: D001
snapshot: da97fe58cd07
---

# S005 — Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h)

Partition coldest non-permanent MoE expert arenas into bounded geometric buckets without reclaiming permanent arenas or exceeding the reclaim budget.

- **Kind:** `invariant` | **Status:** `active` | **Revision:** `1`
- **Scope:** `ds4.memory.reclaim` | **Effective Policy:** `approval_required` (from `D001`)

## Purpose

Partition coldest non-permanent MoE expert arenas into bounded geometric buckets without reclaiming permanent arenas or exceeding the reclaim budget.

- **Property:** no permanent arena selected AND offered_bytes <= max_reclaim AND (max_groups <= 16 -> groups.length <= min(max_groups, 6))
- **Domain:** ds4_qwen4_reclaim_plan.h::qwen4_reclaim::build_plan across all non-negative arena lists

## Requirements

### Requirement: REQ-01 (`ubiquitous`)

build_plan SHALL exclude all permanent arenas and zero-byte arenas from every emitted reclaim group.

### Requirement: REQ-02 (`ubiquitous`)

build_plan SHALL guarantee offered_bytes == sum(group.device_bytes) <= max_reclaim and groups.size() <= min(max_groups, 6) when 1 <= max_groups <= 16.

### Requirement: REQ-03 (`state_driven`)

WHILE build_plan skips oversized arenas via continue, the planner MAY reclaim a smaller hotter arena behind a skipped larger colder arena rather than preserving a strict coldest-first prefix.

## Scenarios

#### Scenario: Budget conservation and bucket bound
- **GIVEN** a set of mixed permanent and eligible MoE arenas with max_groups=6
- **WHEN** build_plan executes
- **THEN** no permanent arena is selected, total offered_bytes <= max_reclaim, and at most 6 groups are returned

## Code Bindings

- `B012` → `qwen4_reclaim::build_plan` in `ds4_qwen4_reclaim_plan.h` (`resolved`)

## Outgoing Relations

- `depends_on` → [S001 — Model Graph Geometry & Monotonic Prefill Sizing](../entities/s001-model-graph-geometry-monotonic-prefill-sizing.md)
- `depends_on` → [S002 — Maximum Context Admission Binary Search](../entities/s002-maximum-context-admission-binary-search.md)

## Backlinks (Referenced By)

- [D001 — DS4 Adaptive Memory & Multimodal Budget Architecture](../entities/d001-ds4-adaptive-memory-multimodal-budget-architecture.md) (`parent_of`)
- [C001 — Hardware-Adaptive Sizing and Hierarchy-Preserving Reclaim](../concepts/c001-hardware-adaptive-sizing-and-hierarchy-preserving-reclaim.md) (`constrains`)
- [FM003 — DS4 Qwen4 MoE Expert Reclaim Plan Model](../entities/fm003-ds4-qwen4-moe-expert-reclaim-plan-model.md) (`formalizes`)
- [THM005 — Universal Conservation, Safety, and Bucket Bound of Qwen4 Reclaim Plan](../concepts/thm005-universal-conservation-safety-and-bucket-bound-of-qwen4-reclaim-.md) (`formalizes`)
- [THM006 — Counterexamples: Reclaim Plan Coldest-First Skip & 2-Arena 85% Override](../concepts/thm006-counterexamples-reclaim-plan-coldest-first-skip-2-arena-85-overr.md) (`formalizes`)
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](../entities/t001-lean-4-python-c-differential-conformance-suite.md) (`verifies`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
