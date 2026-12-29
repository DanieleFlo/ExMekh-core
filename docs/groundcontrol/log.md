# GroundControl Wiki Log

> Append-only chronological audit trail (`## [YYYY-MM-DD] action | Title`).

## [2026-12-15] ingest | DS4 Adaptive Memory Orchestration Architecture
- Raw source: raw/2026-12-15-ds4-adaptive-memory-orchestration-architecture.md
- Summary page: wiki/summaries/2026-12-15-ds4-adaptive-memory-orchestration-architecture.md
- Linked specs: D001, C001, S001, S002, S003, S005

## [2026-12-15] compile | Compiled LLM Wiki for snapshot b304d3b17221
- Overviews: 7, Entities: 8, Concepts: 9, Comparisons: 0
- Summaries preserved: 1, Pruned stale pages: 0

## [2026-12-15] lint | Wiki lint PASSED
- Pages checked: 25, Broken links: 0, Stale: 0, Unindexed: 0, Orphans (advisory): 0, Contradictions: 0

## [2026-12-15] suggest | [testing] Detect pytest basename in testing.command when appending --junitxml
- Problem: In compiler.py:_run_application_tests, checking `'pytest' in cmd` fails when testing.command specifies a full path like `.venv/bin/pytest`, silently omitting --junitxml and triggering E402 CONFORMANCE_MISSING.
- Proposal: Match Path(cmd[0]).name in ('pytest', 'pytest.exe') or ('-m', 'pytest') in addition to exact `'pytest' in cmd`.
- Delivery: pending_approval (APR-001)

## [2026-12-15] suggest | [dx] Add --docs-dir to spec init and support non-Python (C/C++/CUDA) symbol bindings
- Problem: Hybrid C/C++/Python repositories like DS4 already have docs/INDEX.md and core C/C++ headers (e.g. ds4_qwen4_reclaim_plan.h) that cannot be AST-bound directly via Python bindings.
- Proposal: Expose `--docs-dir` on `spec init` to avoid colliding with existing docs/INDEX.md, and allow optional C/C++/CUDA symbol bindings or regex/ctags-backed anchors for non-Python leaves.
- Delivery: pending_approval (APR-002)

## [2026-12-15] compile | Compiled LLM Wiki for snapshot a826423053b0
- Overviews: 7, Entities: 8, Concepts: 9, Comparisons: 0
- Summaries preserved: 1, Pruned stale pages: 0

## [2026-12-15] lint | Wiki lint PASSED
- Pages checked: 25, Broken links: 0, Stale: 0, Unindexed: 0, Orphans (advisory): 0, Contradictions: 0

## [2026-12-15] compile | Compiled LLM Wiki for snapshot da97fe58cd07
- Overviews: 7, Entities: 8, Concepts: 9, Comparisons: 0
- Summaries preserved: 1, Pruned stale pages: 0

## [2026-12-15] lint | Wiki lint PASSED
- Pages checked: 25, Broken links: 0, Stale: 0, Unindexed: 0, Orphans (advisory): 0, Contradictions: 0
