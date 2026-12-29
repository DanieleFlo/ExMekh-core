---
id: THM001
kind: theorem
category: concepts
scope: global
revision: 1
status: active
effective_policy: mutable
policy_source: project.default
snapshot: da97fe58cd07
---

# THM001 — Monotonicity and Upper Bound of worst_case_graph_bytes

Monotonicity and Upper Bound of worst_case_graph_bytes

- **Kind:** `theorem` | **Status:** `active` | **Revision:** `1`
- **Scope:** `-` | **Effective Policy:** `mutable` (from `project.default`)

## Details

- **Lean Theorem:** DS4.ManagedMemory.worst_case_graph_bytes_monotone
- **Module:** DS4.ManagedMemory
- **Path:** formal/DS4/ManagedMemory.lean
- **Statement:** Under strictly descending thresholds with non-increasing caps, worstCaseGraphBytes is monotonically non-decreasing and upper-bounds graphBytes(s, prefillRows(s)) for all s <= t; unsorted thresholds leave higher caps unreachable.

## Outgoing Relations

- `formalizes` → [S001 — Model Graph Geometry & Monotonic Prefill Sizing](../entities/s001-model-graph-geometry-monotonic-prefill-sizing.md)
- `depends_on` → [FM001 — DS4 Managed Memory & Context Admission Model](../entities/fm001-ds4-managed-memory-context-admission-model.md)

## Backlinks (Referenced By)

- [FM001 — DS4 Managed Memory & Context Admission Model](../entities/fm001-ds4-managed-memory-context-admission-model.md) (`parent_of`)
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](../entities/t001-lean-4-python-c-differential-conformance-suite.md) (`verifies`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
