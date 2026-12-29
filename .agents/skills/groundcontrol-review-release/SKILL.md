---
name: groundcontrol-review-release
description: Verify a project with GroundControl before closing tasks, committing or publishing.
managed-by: groundcontrol
---

# Review and publication

Read the active task, applicable project instructions and repository contribution guide.
Review changed code, tests, bindings and documentation against the affected specifications.
Use the project's configured test, coverage, lint and build commands.
Check formal proofs and implementation conformance separately when applicable.

~~~bash
spec coverage
spec audit
spec wiki compile
spec wiki lint
spec run
~~~

Resolve failures and verify the current snapshot again after changes.
For Git publication, use the commit_and_push workflow. Inspect the staged diff for secrets,
local configuration and generated artifacts. Confirm the destination, obtain human approval
through the workflow gate and verify remote references after pushing.
