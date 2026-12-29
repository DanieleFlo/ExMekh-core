---
id: S003
kind: invariant
category: concepts
scope: ds4.memory.replacement
revision: 1
status: active
effective_policy: approval_required
policy_source: D001
snapshot: da97fe58cd07
---

# S003 — Replacement Worker Memory Accounting & Credit Conservation

Bound memory credited back to a host snapshot when replacing an outgoing managed worker without exceeding physical totals or dropping zero-headroom credits.

- **Kind:** `invariant` | **Status:** `active` | **Revision:** `1`
- **Scope:** `ds4.memory.replacement` | **Effective Policy:** `approval_required` (from `D001`)

## Purpose

Bound memory credited back to a host snapshot when replacing an outgoing managed worker without exceeding physical totals or dropping zero-headroom credits.

- **Property:** 0 <= credited <= capacity AND (key present in host and reclaim + delta > 0 and free < capacity -> credited > free)
- **Domain:** ReplacementMemory observed/credit transitions across CUDA and Apple Silicon unified-memory hosts

## Requirements

### Requirement: REQ-01 (`ubiquitous`)

ReplacementMemory.observed SHALL clamp credited memory to [0, resident] for both CUDA VRAM and unified-memory RAM.

### Requirement: REQ-02 (`ubiquitous`)

ReplacementMemory.credit SHALL preserve capacity bounds so credited VRAM never exceeds total_bytes and credited RAM never exceeds ram_bytes.

### Requirement: REQ-03 (`event_driven`)

WHEN a unified-memory host reports ram_available_bytes or ram_stream_available_bytes as 0 (present, not None) and reclaim + delta > 0, ReplacementMemory.credit MUST credit min(ram_bytes, reclaim + delta) rather than skipping due to falsy zero.

## Scenarios

#### Scenario: Zero-free-RAM unified host credit
- **GIVEN** a unified-memory host with ram_bytes=32 GiB and ram_available_bytes=0
- **WHEN** ReplacementMemory(ram_bytes=8 GiB).credit(host) runs
- **THEN** ram_available_bytes becomes 8 GiB (currently FAILS in tools/managed_memory.py:287 due to truthy check)

## Code Bindings

- `B009` → `tools.managed_memory.ReplacementMemory` in `tools/managed_memory.py` (`resolved`)

## Outgoing Relations

- `depends_on` → [S001 — Model Graph Geometry & Monotonic Prefill Sizing](../entities/s001-model-graph-geometry-monotonic-prefill-sizing.md)

## Backlinks (Referenced By)

- [D001 — DS4 Adaptive Memory & Multimodal Budget Architecture](../entities/d001-ds4-adaptive-memory-multimodal-budget-architecture.md) (`parent_of`)
- [C001 — Hardware-Adaptive Sizing and Hierarchy-Preserving Reclaim](../concepts/c001-hardware-adaptive-sizing-and-hierarchy-preserving-reclaim.md) (`constrains`)
- [FM001 — DS4 Managed Memory & Context Admission Model](../entities/fm001-ds4-managed-memory-context-admission-model.md) (`formalizes`)
- [THM003 — Defect Proof: ReplacementMemory.credit Drops Reclaimed RAM at Zero Free Bytes](../concepts/thm003-defect-proof-replacementmemory-credit-drops-reclaimed-ram-at-zer.md) (`formalizes`)
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](../entities/t001-lean-4-python-c-differential-conformance-suite.md) (`verifies`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
