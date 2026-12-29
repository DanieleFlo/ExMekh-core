---
id: FM002
kind: formal_model
category: entities
scope: global
revision: 2
status: active
effective_policy: mutable
policy_source: project.default
snapshot: da97fe58cd07
---

# FM002 — DS4 Qwen-VL Vision Grid Token Budget Model

DS4 Qwen-VL Vision Grid Token Budget Model

- **Kind:** `formal_model` | **Status:** `active` | **Revision:** `2`
- **Scope:** `-` | **Effective Policy:** `mutable` (from `project.default`)

## Details

- **Module:** DS4.VisionBudget
- **Path:** formal/DS4/VisionBudget.lean
- **Statement:** Formalizes the downscaling clamp step shared by vision_budget.py:qwen_image_tokens and ds4_image.c:ds4_image_qwen3vl_plan.

## Outgoing Relations

- `formalizes` → [S004 — Qwen-VL Vision Grid Token Budget Planner](../entities/s004-qwen-vl-vision-grid-token-budget-planner.md)
- `parent_of` → [THM004 — Defect Proof: Elongated Aspect Ratio Overshoots Vision max_tokens & Verified Post-Clamp Fix](../concepts/thm004-defect-proof-elongated-aspect-ratio-overshoots-vision-max-tokens.md)

## Backlinks (Referenced By)

- [THM004 — Defect Proof: Elongated Aspect Ratio Overshoots Vision max_tokens & Verified Post-Clamp Fix](../concepts/thm004-defect-proof-elongated-aspect-ratio-overshoots-vision-max-tokens.md) (`depends_on`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
