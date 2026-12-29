---
id: THM002
kind: theorem
category: concepts
scope: global
revision: 1
status: active
effective_policy: mutable
policy_source: project.default
snapshot: da97fe58cd07
---

# THM002 — Exact Optimality and Termination of max_context Binary Search

Exact Optimality and Termination of max_context Binary Search

- **Kind:** `theorem` | **Status:** `active` | **Revision:** `1`
- **Scope:** `-` | **Effective Policy:** `mutable` (from `project.default`)

## Details

- **Lean Theorem:** DS4.ManagedMemory.max_context_binary_search_exact
- **Module:** DS4.ManagedMemory
- **Path:** formal/DS4/ManagedMemory.lean
- **Statement:** For any antimonotone admission predicate fits, upper-mid binary search terminates and returns the exact greatest fitting k in [0, maxTokens] (or 0 if none fits).

## Outgoing Relations

- `formalizes` → [S002 — Maximum Context Admission Binary Search](../entities/s002-maximum-context-admission-binary-search.md)
- `depends_on` → [FM001 — DS4 Managed Memory & Context Admission Model](../entities/fm001-ds4-managed-memory-context-admission-model.md)

## Backlinks (Referenced By)

- [FM001 — DS4 Managed Memory & Context Admission Model](../entities/fm001-ds4-managed-memory-context-admission-model.md) (`parent_of`)
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](../entities/t001-lean-4-python-c-differential-conformance-suite.md) (`verifies`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
