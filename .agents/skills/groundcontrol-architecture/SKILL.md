---
name: groundcontrol-architecture
description: Global mental model of GroundControl repositories — `.spec/` IR, project configuration, 3-dimension coverage, Lean 4 dual tree, LLM Wiki, and startup protocol. Activate at session start or whenever orienting in a GroundControl-managed repository.
managed-by: groundcontrol
---

# GroundControl Architecture & Session Orientation

Use this skill to orient yourself quickly and avoid architectural boundary violations in any GroundControl-managed repository.

## Core Mental Model

GroundControl is a **machine-first, specification-driven engineering infrastructure** that keeps four artifacts synchronized:

1. **Canonical IR (`.spec/`):** Source of truth for specifications, contracts, invariants, constraints, decisions, edges, code bindings, Lean 4 formal nodes, workflows, persistent instructions, approvals, runs, and `spec.lock`.
2. **Application Code (`src/`):** Bound statically via Python AST symbols (`spec bind`) and verified by application tests.
3. **Lean 4 Dual Tree (`formal/`):** Formal models (`FM*`) and sorry-free theorems (`THM*`) modeling high-level invariants and linked to specs via `formalizes` edges.
4. **Karpathy 3-Layer LLM Wiki (`docs/`):** Human- and agent-readable projection (`docs/raw/` immutable, `docs/wiki/` compiled, `docs/index.md` hub, `docs/log.md` audit trail) plus deterministic root `AGENTS.md`.

## Mandatory Session Startup Sequence

Always begin with a single bootstrap call before editing files:

```bash
spec bootstrap
```

This returns active rules, current snapshot hash, pending human approvals, active workflow tasks, 3-dimension coverage (`code_pct`, `spec_grounding_pct`, `formal_coverage_pct`), wiki staleness, installed skills, and `next_actions`.

Follow up as needed with:
- `spec coverage --suggest` — Inspect uncovered symbols and exact suggested `spec bind` commands.
- `spec tree --kind spec` / `spec tree --kind formal` — Inspect the Trunk-Branch-Leaf hierarchy.
- `spec audit` — Detect broken edges, ungrounded specs (`E502`), ungrounded Lean nodes (`E503`), or stale approvals.

## Project boundaries

- Read the target project's configuration and instructions. Use the project's own source roots, test commands, architecture and release process.
- Manage specifications, bindings and approvals through the CLI or dashboard.
- **Machine-First CLI Envelope:** Both `spec` and `groundcontrol` invoke the same Typer app and return deterministic JSON envelopes (`schema_version: 1`, `ok`, `data`) with semantic exit codes:
  - `0` success, `1` internal error, `2` validation/schema error, `3` pending HITL approval, `4` verification failure.

## Specialized Skills to Load Next

- Starting/advancing tasks or hitting HITL gates -> `groundcontrol-workflow-hitl`
- Authoring/updating SDD v1 specifications -> `groundcontrol-sdd-specs`
- Writing Lean 4 models, theorems, or conformance tests -> `groundcontrol-lean4-formal`
- Fixing coverage gaps or adding exclusions (`spec ignore`) -> `groundcontrol-coverage-exclusions`
- Querying or compiling the LLM Wiki -> `groundcontrol-llm-wiki`
- Performing final code review, verification, or commits -> `groundcontrol-review-release`
