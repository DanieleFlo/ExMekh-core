---
id: FM003
kind: formal_model
category: entities
scope: global
revision: 2
status: active
effective_policy: mutable
policy_source: project.default
snapshot: da97fe58cd07
---

# FM003 — DS4 Qwen4 MoE Expert Reclaim Plan Model

DS4 Qwen4 MoE Expert Reclaim Plan Model

- **Kind:** `formal_model` | **Status:** `active` | **Revision:** `2`
- **Scope:** `-` | **Effective Policy:** `mutable` (from `project.default`)

## Details

- **Module:** DS4.ReclaimPlan
- **Path:** formal/DS4/ReclaimPlan.lean
- **Statement:** Formalizes qwen4_reclaim::build_plan in ds4_qwen4_reclaim_plan.h including filtering, 85% + 2-arena fallback budget, direct packing, and bounded geometric bucketing.

## Outgoing Relations

- `formalizes` → [S005 — Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h)](../concepts/s005-cooperative-qwen4-moe-expert-reclaim-plan-ds4-qwen4-reclaim-plan.md)
- `parent_of` → [THM005 — Universal Conservation, Safety, and Bucket Bound of Qwen4 Reclaim Plan](../concepts/thm005-universal-conservation-safety-and-bucket-bound-of-qwen4-reclaim-.md)
- `parent_of` → [THM006 — Counterexamples: Reclaim Plan Coldest-First Skip & 2-Arena 85% Override](../concepts/thm006-counterexamples-reclaim-plan-coldest-first-skip-2-arena-85-overr.md)

## Backlinks (Referenced By)

- [THM005 — Universal Conservation, Safety, and Bucket Bound of Qwen4 Reclaim Plan](../concepts/thm005-universal-conservation-safety-and-bucket-bound-of-qwen4-reclaim-.md) (`depends_on`)
- [THM006 — Counterexamples: Reclaim Plan Coldest-First Skip & 2-Arena 85% Override](../concepts/thm006-counterexamples-reclaim-plan-coldest-first-skip-2-arena-85-overr.md) (`depends_on`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
