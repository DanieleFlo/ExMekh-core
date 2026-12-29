---
id: overview:workflows
category: overviews
snapshot: da97fe58cd07
summary: Configurable agent workflows, state transitions, and approval gates.
---

[Back to Wiki Index](../../index.md)

# DS4 / ExMekh Core — Workflows Report

> Generated deterministically from GroundControl IR | Snapshot: `da97fe58cd07`


## Workflow: Bugfix (`bugfix`, rev 1)

Reproduce defect, add regression test, fix code, and verify.

```mermaid
flowchart TD
    cancelled["Cancelled"]
    completed["Completed"]
    guidance["Reproduce & Locate"]
    implementation["Fix & Regression Test"]
    verification["Verification"]
    guidance -->|"agent_reported_done"| implementation
    implementation -->|"agent_reported_done"| verification
    verification -->|"current_run_passed [verified]"| completed
    verification -->|"check_failed"| implementation
```

## Workflow: Commit & Push (Full Pre-Push Verification Gate) (`commit_and_push`, rev 1)

Best-practice Git commit and push workflow: secret/diff preflight, mandatory full test/coverage/lint/spec verification gate, atomic Conventional Commit, and human-gated remote push.

```mermaid
flowchart TD
    cancelled["Cancelled"]
    completed["Completed"]
    full_verification["Run All Tests, Coverage, Lint & Spec Checks"]
    preflight["Preflight Hygiene & Secret Scan"]
    push["Push to Remote & Verify Tracking"]
    push_approval["Pre-Push Remote Gate"]
    stage_and_commit["Atomic Stage & Conventional Commit"]
    full_verification -->|"current_run_passed [verified]"| stage_and_commit
    full_verification -->|"check_failed"| preflight
    preflight -->|"preflight_clean"| full_verification
    push -->|"agent_reported_done"| completed
    push_approval -->|"push_approved [human approval]"| push
    push_approval -->|"local_commit_only"| completed
    stage_and_commit -->|"commit_created"| push_approval
```

## Workflow: Feature Development (Spec -> Lean -> Red Compile -> TDD -> Code -> Verify -> Clean Code Review) (`feature`, rev 2)

Disciplined spec-first, Lean-first, red/green TDD feature workflow ending with a repository-wide Clean Code and encapsulation review.

```mermaid
flowchart TD
    cancelled["Cancelled"]
    completed["Completed"]
    formalization["Insert Lean 4 Formalization"]
    guidance["Guidance & Scope"]
    implementation["Write Production Code"]
    review["Clean Code & Architectural Review"]
    spec_compile_red["Compile Specifications (Red Phase — Expected Failure)"]
    specification["Insert New Specifications"]
    test_authoring["Write Tests (Red TDD Authoring)"]
    test_run_red["Run Tests (Red Phase — Expected Failure)"]
    verification["Run Tests & Specification Verification (Green Phase)"]
    formalization -->|"agent_reported_done"| spec_compile_red
    guidance -->|"agent_reported_done"| specification
    implementation -->|"agent_reported_done"| verification
    review -->|"current_run_passed [verified]"| completed
    review -->|"refactoring_required"| implementation
    spec_compile_red -->|"expected_red_failure_observed"| test_authoring
    spec_compile_red -->|"spec_or_lean_invalid"| specification
    specification -->|"agent_reported_done"| formalization
    specification -->|"design_approved [human approval]"| formalization
    test_authoring -->|"agent_reported_done"| test_run_red
    test_run_red -->|"expected_test_failure_observed"| implementation
    test_run_red -->|"tests_did_not_fail_as_expected"| test_authoring
    verification -->|"current_run_passed [verified]"| review
    verification -->|"check_failed"| implementation
```

## Workflow: Urgent Production Hotfix (`hotfix`, rev 1)

Fast, minimal-blast-radius incident fix with mandatory failing regression test, full verification gate, and human release sign-off.

```mermaid
flowchart TD
    cancelled["Cancelled"]
    completed["Completed"]
    patch["Apply Minimal Targeted Fix"]
    regression_test["Write Failing Regression Test"]
    release_approval["Human Hotfix Sign-Off"]
    triage["Triage & Blast-Radius Impact"]
    verification["Full Verification Gate"]
    patch -->|"agent_reported_done"| verification
    regression_test -->|"reproduction_confirmed"| patch
    release_approval -->|"hotfix_approved [human approval]"| completed
    release_approval -->|"changes_requested"| patch
    triage -->|"root_cause_identified"| regression_test
    verification -->|"current_run_passed [verified]"| release_approval
    verification -->|"check_failed"| patch
```

## Workflow: Safe Behavior-Preserving Refactoring (`refactor`, rev 1)

Baseline-verified refactoring workflow: lock in green baseline, add characterization tests, refactor incrementally for Clean Code/SRP/Law of Demeter, verify, and review.

```mermaid
flowchart TD
    baseline_green["Verify Green Baseline Before Editing"]
    cancelled["Cancelled"]
    characterization_tests["Add Characterization & Boundary Tests"]
    completed["Completed"]
    guidance["Identify Smells & Impact Analysis"]
    refactoring["Apply Incremental Refactoring"]
    review["Clean Code & Encapsulation Review"]
    verification["Full Regression & Spec Verification"]
    baseline_green -->|"current_run_passed [verified]"| characterization_tests
    characterization_tests -->|"agent_reported_done"| refactoring
    guidance -->|"agent_reported_done"| baseline_green
    refactoring -->|"agent_reported_done"| verification
    review -->|"current_run_passed [verified]"| completed
    review -->|"refactoring_required"| refactoring
    verification -->|"current_run_passed [verified]"| review
    verification -->|"check_failed"| refactoring
```

## Workflow: Versioned Release & Tagging (`release`, rev 1)

Semantic Versioning release pipeline: version bump, wiki/changelog sync, locked full verification gate, human release approval, and annotated Git tag.

```mermaid
flowchart TD
    cancelled["Cancelled"]
    completed["Completed"]
    full_verification["Release Candidate Full Verification"]
    prepare["Version Bump & Release Notes"]
    release_gate["Human Release Approval"]
    tag_and_publish["Annotated Git Tag & Build Verification"]
    full_verification -->|"current_run_passed [verified]"| release_gate
    full_verification -->|"check_failed"| prepare
    prepare -->|"agent_reported_done"| full_verification
    release_gate -->|"release_approved [human approval]"| tag_and_publish
    release_gate -->|"changes_requested"| prepare
    tag_and_publish -->|"agent_reported_done"| completed
```

## Workflow: Security, Accessibility & Dependency Audit (`security_audit`, rev 1)

Periodic hardening workflow checking OWASP/XSS/path-traversal defenses, read-only boundaries, EU EN 301 549 / WCAG 2.1 AA contrast, and dependency hygiene.

```mermaid
flowchart TD
    cancelled["Cancelled"]
    completed["Completed"]
    remediation["Remediate Findings & Add Security Tests"]
    scope_and_scan["Threat Surface & Compliance Scan"]
    verification["Full Verification & Compliance Gate"]
    remediation -->|"agent_reported_done"| verification
    scope_and_scan -->|"findings_identified"| remediation
    scope_and_scan -->|"no_findings"| verification
    verification -->|"current_run_passed [verified]"| completed
    verification -->|"check_failed"| remediation
```
