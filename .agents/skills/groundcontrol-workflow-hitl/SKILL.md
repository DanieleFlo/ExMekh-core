---
name: groundcontrol-workflow-hitl
description: Mandatory task-first workflow execution (`spec workflow start|current|next|tasks`), stage gates, HITL approval handling (exit code 3), and reporting agent DX friction via `spec suggest`. Activate before any non-trivial change or when encountering protected specs.
managed-by: groundcontrol
---

# Task-First Workflows, HITL Approvals & Agent Suggestions

Never make untracked ad-hoc edits in a GroundControl repository. Every non-trivial change runs through a tracked workflow task so progress is visible in `/workflows` and every quality gate is exercised.

## 1. Choose & Start a Workflow Task

Built-in workflows: `feature`, `bugfix`, `refactor`, `hotfix`, `release`, `security_audit`, `commit_and_push`.

```bash
spec workflow start feature --task "Short imperative goal"
spec workflow current --task TSK-001
spec workflow tasks --state active
```

Advance stage-by-stage as you complete each gate:

```bash
spec workflow next --task TSK-001 --to specification
```

### Standard `feature` Stage Order

`guidance` -> `specification` -> `formalization` -> `spec_compile_red` -> `test_authoring` -> `test_run_red` -> `implementation` -> `verification` -> `code_review` -> `completed`

- Always confirm `spec inspect` fails at `spec_compile_red` before writing implementation code.
- Always confirm new tests fail at `test_run_red` before implementing production logic.
- Always run a full review before marking a task completed.

## 2. Human-in-the-Loop (HITL) Approval Gates

Specifications and configuration rules may carry `approval_required` or `immutable` effective policies (inherited conservatively down the hierarchy).

- **Never bypass approval gates.** Do not manually edit `.spec/nodes/*.json` or `.spec/approvals/*.json`.
- Submit proposals through the CLI (`spec node update ... --rationale "..."` or `spec ignore add ...`).
- When a command returns **exit code `3` (`approval_pending`)**, stop modifying that protected entity, inform the user of the approval ID (e.g. `APR-015`), and direct them to review and approve/reject it in `/approvals` (`spec dashboard`).
- If multiple protected nodes need coordinated updates, submit a clean atomic batch or clearly documented proposals with full rationale and diff preview (`--dry-run` first when unsure).

## 3. Reporting Friction via `spec suggest`

Whenever you encounter CLI ergonomics issues, missing flags, confusing error messages, workflow bottlenecks, or dashboard UX gaps, immediately log an actionable suggestion:

```bash
spec suggest \
  --title "Short actionable title" \
  --problem "Exact friction encountered while executing a task" \
  --proposal "Concrete improvement proposal" \
  --request-approval
```

Suggestions appear in `/approvals` so the maintainer can prioritize and approve them.
