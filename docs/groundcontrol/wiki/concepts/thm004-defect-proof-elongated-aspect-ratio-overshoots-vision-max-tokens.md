---
id: THM004
kind: theorem
category: concepts
scope: global
revision: 1
status: active
effective_policy: mutable
policy_source: project.default
snapshot: da97fe58cd07
---

# THM004 — Defect Proof: Elongated Aspect Ratio Overshoots Vision max_tokens & Verified Post-Clamp Fix

Defect Proof: Elongated Aspect Ratio Overshoots Vision max_tokens & Verified Post-Clamp Fix

- **Kind:** `theorem` | **Status:** `active` | **Revision:** `1`
- **Scope:** `-` | **Effective Policy:** `mutable` (from `project.default`)

## Details

- **Lean Theorem:** DS4.VisionBudget.vision_budget_overshoot_and_safe_fix
- **Module:** DS4.VisionBudget
- **Path:** formal/DS4/VisionBudget.lean
- **Statement:** Proves that independent max(1, floor(...)) clamping yields 141 > 100 tokens for 10000x50 (within 200:1 aspect limit), establishes exact safety conditions, and proves post-clamp min(maxTokens, max(1, axis)) restores <= maxTokens.

## Outgoing Relations

- `formalizes` → [S004 — Qwen-VL Vision Grid Token Budget Planner](../entities/s004-qwen-vl-vision-grid-token-budget-planner.md)
- `depends_on` → [FM002 — DS4 Qwen-VL Vision Grid Token Budget Model](../entities/fm002-ds4-qwen-vl-vision-grid-token-budget-model.md)

## Backlinks (Referenced By)

- [FM002 — DS4 Qwen-VL Vision Grid Token Budget Model](../entities/fm002-ds4-qwen-vl-vision-grid-token-budget-model.md) (`parent_of`)
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](../entities/t001-lean-4-python-c-differential-conformance-suite.md) (`verifies`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
