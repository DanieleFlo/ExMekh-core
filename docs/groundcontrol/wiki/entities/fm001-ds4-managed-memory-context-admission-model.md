---
id: FM001
kind: formal_model
category: entities
scope: global
revision: 2
status: active
effective_policy: mutable
policy_source: project.default
snapshot: da97fe58cd07
---

# FM001 — DS4 Managed Memory & Context Admission Model

DS4 Managed Memory & Context Admission Model

- **Kind:** `formal_model` | **Status:** `active` | **Revision:** `2`
- **Scope:** `-` | **Effective Policy:** `mutable` (from `project.default`)

## Details

- **Module:** DS4.ManagedMemory
- **Path:** formal/DS4/ManagedMemory.lean
- **Statement:** Formalizes prefill_rows, worst_case_graph_bytes, max_context upper-mid binary search, and ReplacementMemory.credit (actual vs fixed) from tools/managed_memory.py.

## Outgoing Relations

- `formalizes` → [S001 — Model Graph Geometry & Monotonic Prefill Sizing](../entities/s001-model-graph-geometry-monotonic-prefill-sizing.md)
- `formalizes` → [S002 — Maximum Context Admission Binary Search](../entities/s002-maximum-context-admission-binary-search.md)
- `formalizes` → [S003 — Replacement Worker Memory Accounting & Credit Conservation](../concepts/s003-replacement-worker-memory-accounting-credit-conservation.md)
- `parent_of` → [THM001 — Monotonicity and Upper Bound of worst_case_graph_bytes](../concepts/thm001-monotonicity-and-upper-bound-of-worst-case-graph-bytes.md)
- `parent_of` → [THM002 — Exact Optimality and Termination of max_context Binary Search](../concepts/thm002-exact-optimality-and-termination-of-max-context-binary-search.md)
- `parent_of` → [THM003 — Defect Proof: ReplacementMemory.credit Drops Reclaimed RAM at Zero Free Bytes](../concepts/thm003-defect-proof-replacementmemory-credit-drops-reclaimed-ram-at-zer.md)

## Backlinks (Referenced By)

- [THM001 — Monotonicity and Upper Bound of worst_case_graph_bytes](../concepts/thm001-monotonicity-and-upper-bound-of-worst-case-graph-bytes.md) (`depends_on`)
- [THM002 — Exact Optimality and Termination of max_context Binary Search](../concepts/thm002-exact-optimality-and-termination-of-max-context-binary-search.md) (`depends_on`)
- [THM003 — Defect Proof: ReplacementMemory.credit Drops Reclaimed RAM at Zero Free Bytes](../concepts/thm003-defect-proof-replacementmemory-credit-drops-reclaimed-ram-at-zer.md) (`depends_on`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
