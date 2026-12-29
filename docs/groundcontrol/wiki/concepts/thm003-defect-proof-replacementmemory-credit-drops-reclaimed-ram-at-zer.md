---
id: THM003
kind: theorem
category: concepts
scope: global
revision: 1
status: active
effective_policy: mutable
policy_source: project.default
snapshot: da97fe58cd07
---

# THM003 — Defect Proof: ReplacementMemory.credit Drops Reclaimed RAM at Zero Free Bytes

Defect Proof: ReplacementMemory.credit Drops Reclaimed RAM at Zero Free Bytes

- **Kind:** `theorem` | **Status:** `active` | **Revision:** `1`
- **Scope:** `-` | **Effective Policy:** `mutable` (from `project.default`)

## Details

- **Lean Theorem:** DS4.ManagedMemory.credit_unified_actual_bug_and_fixed_sound
- **Module:** DS4.ManagedMemory
- **Path:** formal/DS4/ManagedMemory.lean
- **Statement:** Proves that truthy `if host.get(key):` on tools/managed_memory.py:287 returns 0 whenever free==0 and reclaim>0, whereas explicit Option/is-not-None check preserves both <= ramBytes and strict reclaim progress.

## Outgoing Relations

- `formalizes` → [S003 — Replacement Worker Memory Accounting & Credit Conservation](../concepts/s003-replacement-worker-memory-accounting-credit-conservation.md)
- `depends_on` → [FM001 — DS4 Managed Memory & Context Admission Model](../entities/fm001-ds4-managed-memory-context-admission-model.md)

## Backlinks (Referenced By)

- [FM001 — DS4 Managed Memory & Context Admission Model](../entities/fm001-ds4-managed-memory-context-admission-model.md) (`parent_of`)
- [T001 — Lean 4 <-> Python/C++ Differential Conformance Suite](../entities/t001-lean-4-python-c-differential-conformance-suite.md) (`verifies`)

---
Navigation: [Wiki Index](../../index.md) | [Project Overview](../overviews/project-overview.md)
