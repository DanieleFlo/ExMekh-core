---
id: THM005
kind: theorem
category: concepts
scope: global
revision: 1
status: active
effective_policy: mutable
policy_source: project.default
snapshot: da97fe58cd07
---

# THM005 — Universal Conservation, Safety, and Bucket Bound of Qwen4 Reclaim Plan

Universal Conservation, Safety, and Bucket Bound of Qwen4 Reclaim Plan

- **Kind:** `theorem` | **Status:** `active` | **Revision:** `1`
- **Scope:** `-` | **Effective Policy:** `mutable` (from `project.default`)

## Details

- **Lean Theorem:** DS4.ReclaimPlan.reclaim_plan_conservation_and_safety
- **Module:** DS4.ReclaimPlan
- **Path:** formal/DS4/ReclaimPlan.lean
- **Statement:** Proves for all arena lists and maxGroups that build_plan never reclaims permanent or zero-byte arenas, satisfies offeredBytes == sum(group.deviceBytes) <= maxReclaim, and emits <= min(maxGroups, 6) groups when maxGroups <= 16.

## Outgoing Relations

- `formalizes` → [S005 — Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h)](../concepts/s005-cooperative-qwen4-moe-expert-reclaim-plan-ds4-qwen4-reclaim-plan.md)
- `depends_on` → [FM003 — DS4 Qwen4 MoE Expert Reclaim Plan Model](../entities/fm003-ds4-qwen4-moe-expert-reclaim-plan-model.md)

## Backlinks (Referenced By)

- [FM003 — DS4 Qwen4 MoE Expert Reclaim Plan Model](../entities/fm003-ds4-qwen4-moe-expert-reclaim-plan-model.md) (`parent_of`)
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](../entities/t001-lean-4-python-c-differential-conformance-suite.md) (`verifies`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
