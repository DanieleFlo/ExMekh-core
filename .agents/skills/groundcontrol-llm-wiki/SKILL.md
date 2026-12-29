---
name: groundcontrol-llm-wiki
description: Working with GroundControl's Karpathy 3-Layer LLM Wiki (`docs/raw/`, `docs/wiki/`, `docs/index.md`, `docs/log.md`), token-efficient progressive retrieval (`spec wiki query`, `spec wiki read`), deterministic compilation (`spec wiki compile`), and health linting (`spec wiki lint`). Activate before reading large docs or after modifying specs/code.
managed-by: groundcontrol
---

# Karpathy 3-Layer LLM Wiki & Progressive Retrieval

GroundControl organizes repository knowledge into Karpathy's three-layer LLM Wiki architecture to minimize token burn and prevent documentation drift.

## 1. Three-Layer Rules

1. **`docs/raw/` (Immutable Source Layer):** Primary design notes, external references, and requirements. **NEVER edit or delete files in `docs/raw/`.**
2. **`docs/wiki/` (Compiled Synthesis Layer):** Deterministically compiled Markdown pages (`overviews/`, `entities/`, `concepts/`, `comparisons/`) generated from `.spec/` IR. Never hand-edit compiled pages—update the IR instead and recompile.
3. **`docs/index.md` & `docs/log.md` (Navigation & Audit Layer):**
   - `docs/index.md` is the master table of contents and routing hub.
   - `docs/log.md` is an append-only chronological log of wiki operations (`compile`, `ingest`, `lint`).

## 2. Token-Efficient Progressive Retrieval

Prefer progressive disclosure over reading raw files blindly:

```bash
# Step 1: Ranked hybrid search + 1-hop graph expansion (BM25 + RRF + wiki links)
spec wiki query "how does HITL approval freshness work?" --hops 1

# Step 2: Progressive read — start small, expand only what you need
spec wiki read S001 --level summary
spec wiki read S001 --level outline
spec wiki read S001 --level full
```

Use `--level summary` first to confirm relevance, then `--level outline` for headings/requirements, and `--level full` only for the exact pages you will modify.

## 3. Compiling, Regenerating `AGENTS.md`, and Linting

Whenever you add or modify specs, bindings, workflows, Lean 4 theorems, instructions, or agent skills:

```bash
spec wiki compile
spec wiki lint
```

- `spec wiki compile` regenerates all compiled wiki pages, updates `docs/index.md`, appends to `docs/log.md`, AND deterministically regenerates root `AGENTS.md` (including the live `## Agent Skills` discovery table).
- `spec wiki lint` checks for broken links, orphan pages, stale snapshots, and missing index entries (`issues_count` MUST be `0`).
- To check or sync workspace skills separately, use `spec skills list` and `spec skills sync`.
