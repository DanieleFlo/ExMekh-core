---
id: C001
kind: constraint
category: concepts
scope: ds4.memory
revision: 1
status: active
effective_policy: approval_required
policy_source: C001
snapshot: da97fe58cd07
---

# C001 — Hardware-Adaptive Sizing and Hierarchy-Preserving Reclaim

Guarantee every memory budget, context limit, and reclaim decision respects physical device bounds without single-GPU hardcoding.

- **Kind:** `constraint` | **Status:** `active` | **Revision:** `1`
- **Scope:** `ds4.memory` | **Effective Policy:** `approval_required` (from `C001`)

## Purpose

Guarantee every memory budget, context limit, and reclaim decision respects physical device bounds without single-GPU hardcoding.

- **Rule:** All memory planners and credit routines must preserve upper capacity bounds and non-negative reclaim progress across VRAM/Unified -> RAM -> SSD.
- **Rationale:** Prevents false 503 insufficient_resources rejections and OOM crashes across 12 GiB to 80+ GiB GPUs and Apple Silicon unified memory hosts.

## Requirements

### Requirement: REQ-01 (`ubiquitous`)

The system SHALL derive context admission, replacement credits, and reclaim budgets from runtime free and total memory capacities.

### Requirement: REQ-02 (`unwanted`)

IF available device memory reaches zero or tight pressure, the system SHALL NOT silently drop reclaim credits or exceed physical capacity caps.

## Scenarios

#### Scenario: Zero-headroom reclaim credit
- **GIVEN** a unified-memory host with 0 free bytes and a retiring worker holding 8 GiB
- **WHEN** credit() is invoked
- **THEN** available RAM increases up to min(ram_bytes, 8 GiB)

## Outgoing Relations

- `constrains` → [S001 — Model Graph Geometry & Monotonic Prefill Sizing](../entities/s001-model-graph-geometry-monotonic-prefill-sizing.md)
- `constrains` → [S002 — Maximum Context Admission Binary Search](../entities/s002-maximum-context-admission-binary-search.md)
- `constrains` → [S003 — Replacement Worker Memory Accounting & Credit Conservation](../concepts/s003-replacement-worker-memory-accounting-credit-conservation.md)
- `constrains` → [S004 — Qwen-VL Vision Grid Token Budget Planner](../entities/s004-qwen-vl-vision-grid-token-budget-planner.md)
- `constrains` → [S005 — Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h)](../concepts/s005-cooperative-qwen4-moe-expert-reclaim-plan-ds4-qwen4-reclaim-plan.md)

## Backlinks (Referenced By)

- [D001 — DS4 Adaptive Memory & Multimodal Budget Architecture](../entities/d001-ds4-adaptive-memory-multimodal-budget-architecture.md) (`parent_of`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
