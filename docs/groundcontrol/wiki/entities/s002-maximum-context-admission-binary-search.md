---
id: S002
kind: contract
category: entities
scope: ds4.memory.admission
revision: 1
status: active
effective_policy: approval_required
policy_source: D001
snapshot: da97fe58cd07
---

# S002 — Maximum Context Admission Binary Search

Find the exact greatest fitting context length up to max_tokens via upper-mid binary search over a monotonic memory envelope.

- **Kind:** `contract` | **Status:** `active` | **Revision:** `1`
- **Scope:** `ds4.memory.admission` | **Effective Policy:** `approval_required` (from `D001`)

## Purpose

Find the exact greatest fitting context length up to max_tokens via upper-mid binary search over a monotonic memory envelope.


## Inputs

- model: str, mode: str, host: dict, weight_bytes: int, vision_bytes: int, mtp: bool, mtp_bytes: int

## Outputs

- max_fitting_tokens: int in [0, descriptor.max_tokens]

## Preconditions

- fits(t) is antimonotone (t1 <= t2 and fits(t2) implies fits(t1))

## Postconditions

- (result == 0 and not fits(1)) or (fits(result) and (result == max_tokens or not fits(result + 1)))

## Requirements

### Requirement: REQ-01 (`event_driven`)

WHEN mode is unsupported or hardware descriptors are missing, max_context SHALL return 0.

### Requirement: REQ-02 (`state_driven`)

WHILE fits(t) is antimonotone over 1..max_tokens, max_context SHALL terminate and return the greatest integer k in [0, max_tokens] such that k = 0 or fits(k) holds and no j > k fits.

### Requirement: REQ-03 (`ubiquitous`)

metal_reserve SHALL parse valid 64-bit decimal DS4_METAL_HOST_RESERVE_BYTES values and fall back to 2 GiB on missing or invalid input.

## Scenarios

#### Scenario: Exact boundary admission
- **GIVEN** a host with sufficient budget for 65536 tokens but not 65537
- **WHEN** max_context runs binary search
- **THEN** it returns exactly 65536

## Code Bindings

- `B007` → `tools.managed_memory.metal_reserve` in `tools/managed_memory.py` (`resolved`)
- `B008` → `tools.managed_memory.max_context` in `tools/managed_memory.py` (`resolved`)

## Outgoing Relations

- `depends_on` → [S001 — Model Graph Geometry & Monotonic Prefill Sizing](../entities/s001-model-graph-geometry-monotonic-prefill-sizing.md)

## Backlinks (Referenced By)

- [D001 — DS4 Adaptive Memory & Multimodal Budget Architecture](../entities/d001-ds4-adaptive-memory-multimodal-budget-architecture.md) (`parent_of`)
- [S005 — Cooperative Qwen4 MoE Expert Reclaim Plan (ds4_qwen4_reclaim_plan.h)](../concepts/s005-cooperative-qwen4-moe-expert-reclaim-plan-ds4-qwen4-reclaim-plan.md) (`depends_on`)
- [C001 — Hardware-Adaptive Sizing and Hierarchy-Preserving Reclaim](../concepts/c001-hardware-adaptive-sizing-and-hierarchy-preserving-reclaim.md) (`constrains`)
- [FM001 — DS4 Managed Memory & Context Admission Model](../entities/fm001-ds4-managed-memory-context-admission-model.md) (`formalizes`)
- [THM002 — Exact Optimality and Termination of max_context Binary Search](../concepts/thm002-exact-optimality-and-termination-of-max-context-binary-search.md) (`formalizes`)
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](../entities/t001-lean-4-python-c-differential-conformance-suite.md) (`verifies`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
