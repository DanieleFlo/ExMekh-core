---
id: overview:agent-suggestions
category: overviews
snapshot: da97fe58cd07
summary: Firsthand AI-agent friction notes and improvement proposals.
---

[Back to Wiki Index](../../index.md)

# DS4 / ExMekh Core — Agent Suggestions Report

> Generated deterministically from GroundControl IR | Snapshot: `da97fe58cd07`


Firsthand AI-agent DX friction notes and improvement proposals compiled from `.spec/`.

## Actionable Proposals in `/approvals` (2)

### APR-002 — [Suggestion/dx] Add --docs-dir to spec init and support non-Python (C/C++/CUDA) symbol bindings (`rejected`)

- **Observed Friction:** Hybrid C/C++/Python repositories like DS4 already have docs/INDEX.md and core C/C++ headers (e.g. ds4_qwen4_reclaim_plan.h) that cannot be AST-bound directly via Python bindings.
- **Proposal:** Expose `--docs-dir` on `spec init` to avoid colliding with existing docs/INDEX.md, and allow optional C/C++/CUDA symbol bindings or regex/ctags-backed anchors for non-Python leaves.
- **Resolution:** `rejected` (-) — Rejected by user.

### APR-001 — [Suggestion/testing] Detect pytest basename in testing.command when appending --junitxml (`rejected`)

- **Observed Friction:** In compiler.py:_run_application_tests, checking `'pytest' in cmd` fails when testing.command specifies a full path like `.venv/bin/pytest`, silently omitting --junitxml and triggering E402 CONFORMANCE_MISSING.
- **Proposal:** Match Path(cmd[0]).name in ('pytest', 'pytest.exe') or ('-m', 'pytest') in addition to exact `'pytest' in cmd`.
- **Resolution:** `rejected` (-) — Rejected by user.
