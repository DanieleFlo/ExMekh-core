---
id: S004
kind: contract
category: entities
scope: ds4.vision.budget
revision: 1
status: active
effective_policy: approval_required
policy_source: D001
snapshot: da97fe58cd07
---

# S004 — Qwen-VL Vision Grid Token Budget Planner

Estimate merged 32x32 visual patch token counts mirroring ds4_image_qwen3vl_plan and embed prompt placeholders.

- **Kind:** `contract` | **Status:** `active` | **Revision:** `1`
- **Scope:** `ds4.vision.budget` | **Effective Policy:** `approval_required` (from `D001`)

## Purpose

Estimate merged 32x32 visual patch token counts mirroring ds4_image_qwen3vl_plan and embed prompt placeholders.


## Inputs

- width: int > 0, height: int > 0, max_tokens: int >= QWEN_IMAGE_MIN_TOKENS

## Outputs

- positions: int >= 1 (merged visual token count)

## Preconditions

- width > 0 and height > 0 and max_tokens >= 1

## Postconditions

- positions == grid_width * grid_height >= 1; bounded by max_tokens only when both scaled dimensions floor to >= 1

## Requirements

### Requirement: REQ-01 (`ubiquitous`)

qwen_image_tokens SHALL compute merged 32x32 patch grid dimensions (grid_width * grid_height) mirroring ds4_image_qwen3vl_plan.

### Requirement: REQ-02 (`event_driven`)

WHEN an image grid exceeds max_tokens, the downscaled token count SHOULD remain <= max_tokens (NOTE: Lean 4 formalization proved that clamping max(1, floor(...)) violates this bound on elongated aspect ratios such as 10000x50 with max_tokens=100 -> 141 tokens).

### Requirement: REQ-03 (`ubiquitous`)

estimated_user_content SHALL wrap each Qwen-budgeted image in vision_start/image_pad/vision_end tags and return the exact accumulated image token count.

## Scenarios

#### Scenario: Elongated aspect ratio overshoot
- **GIVEN** a 10000x50 image (200:1 aspect ratio) with max_tokens=100
- **WHEN** qwen_image_tokens(10000, 50, 100) is evaluated
- **THEN** clamping grid_height to 1 yields 141 tokens, exceeding max_tokens=100

## Code Bindings

- `B010` → `agent.src.exmekh_agent.exmekh_bridge.providers.vision_budget.qwen_image_tokens` in `agent/src/exmekh_agent/exmekh_bridge/providers/vision_budget.py` (`resolved`)
- `B011` → `agent.src.exmekh_agent.exmekh_bridge.providers.vision_budget.estimated_user_content` in `agent/src/exmekh_agent/exmekh_bridge/providers/vision_budget.py` (`resolved`)
- `B013` → `ds4_image_qwen3vl_plan` in `ds4_image.c` (`resolved`)

## Backlinks (Referenced By)

- [D001 — DS4 Adaptive Memory & Multimodal Budget Architecture](../entities/d001-ds4-adaptive-memory-multimodal-budget-architecture.md) (`parent_of`)
- [C001 — Hardware-Adaptive Sizing and Hierarchy-Preserving Reclaim](../concepts/c001-hardware-adaptive-sizing-and-hierarchy-preserving-reclaim.md) (`constrains`)
- [FM002 — DS4 Qwen-VL Vision Grid Token Budget Model](../entities/fm002-ds4-qwen-vl-vision-grid-token-budget-model.md) (`formalizes`)
- [THM004 — Defect Proof: Elongated Aspect Ratio Overshoots Vision max_tokens & Verified Post-Clamp Fix](../concepts/thm004-defect-proof-elongated-aspect-ratio-overshoots-vision-max-tokens.md) (`formalizes`)
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](../entities/t001-lean-4-python-c-differential-conformance-suite.md) (`verifies`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
