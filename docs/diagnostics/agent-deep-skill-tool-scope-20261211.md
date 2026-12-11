# DeepSkill tool scope in «Correzione del codice»

On 11 December 2026, the chat in the Agent project `prova` entered
`deep-thinking` while preparing edits to three local files. The saved turn
contains 34 `inspect-file` results, three `read-file` results and three
`read_tool_output` results inside the skill. The same file and query pair was
inspected 13 times. Twenty-nine inspection results carried a `<thinking>`
annotation. The model repeatedly planned an edit in its reasoning, while the
stored tool calls show zero `edit-file` and zero `exit_agent` before cancellation.

DS4 checkout `bcc89ea60f706f808069655d545bce045753374d` used a wheel built on
ExMekh Lib `36f462d4b954e3f376549a50f8f5c80f150e74f0` with the Agent overlay,
readable-text fix and tool examples. The inspected SDK source checkout was at
`e909615258e9cb4d19b179070660a91e0023f40d` with local changes. The incident wheel
SHA-256 was `7f4323cd44f4586fb5a719e82cec551438eded7f187d6f79e7d8d4031133fff1`.

`core/agents/node/agentic_scope.py` calculates allowed capabilities at every
request and validates emitted calls against that same scope. The bundled
`capabilities/hds/main.md` routes writes through `file-processing`. The
`deep-thinking` definition inherits `inspect-file` and `read-file` and has
`exit_agent` available through the runtime. `edit-file` is callable inside the
sibling skill `file-processing`. The next request receives the tool result and,
under `deep-thinking`, an available excerpt or summary of provider reasoning
in its tool header. Assistant history alone omits that annotation by design.

Keep the research scope and the edit tool's visible-evidence preconditions.
Route planned edits to `file-processing` from the root. When a research scope
is already active, direct the model to return the findings and next action
before it tries to write. An inspection in the research scope does not grant
edit access after its evidence leaves active context.

A streamed Qwen4-35B test of the first prompt revision verified that the
model saw the scope and returned from `deep-thinking`. The caller then gave
a final response without opening `file-processing`. The temporary file still
contained `enabled = False`. The run took 204.985 seconds and made six model
requests. Skill completion needs to be explicit about its scope and about any
user-requested action still pending in the caller.

## Changes and verification

`config/runtime.py` explains how the model reads the active scope, looks up
outputs, distinguishes execution status from the tool's application result,
and resumes pending work after a skill return. `CapabilityPromptContext`
renders `<active-scope>` using the direct tools and skills from the runtime's
capability context. The root system message and skill entry results carry
that block. The root HDS routes pending workspace edits to `file-processing`.

`test_research_hands_off_edit_to_file_processing` compares the lists seen in
the prompt with the `agentic` request allowlists, checks that the next request
receives the inspection result with `<thinking>`, and exercises the caller
return and interactive `edit-file` snapshot exchange on a temporary file.

- The targeted SDK suites for node, Deep Thinking and prompt configuration
  reported 124 passes. The wider vendored SDK node run reported the same 32
  failures as its unmodified overlay baseline, with one additional passing
  regression test. The source checkout reported 371 passes and one skip.
- The Agent's offline suite reported 1,620 passes in 232.25 seconds, including
  its browser tests.
- The installed Agent wheel passed the runner, tool contract and event tests
  with 73 passes. The final wheel SHA-256 is
  `f4dadbf5bfd0caf8a58f7da2eabbd977179277bb0fcf227b4ca9f3bd7c71d43f`.

~~~sh
uv build "$sdk" --force-pep517 --wheel --build-constraint "$constraint" --out-dir "$wheel_dir"
cd agent
uv sync --frozen --offline --reinstall-package exmekh-lib
uv run --frozen --offline --no-sync pytest -q -n 8 --no-cov -m 'not live' -p no:cacheprovider
~~~

## Live workflow

The live checks used the local `qwen4-35b-a3b` on streaming `/v1/responses`,
with medium reasoning and an isolated `settings.py` containing
`enabled = False\n`. The user prompt asked to verify that value in
`deep-thinking`, change it to `True` with the file editing tool, and confirm.
The final prompt sent the inspection result with `<thinking>` in request 3.
The model used `exit_agent` in request 5 and opened `file-processing` in
request 6, after returning to `/`. It issued `edit-file` in request 10. The
fixture then contained `enabled = True\n` with SHA-256
`dbf80d95b8fbd011eb0c7427571d6928d1365bd203d45958906a116ae6e58639`.
The 11-request test limit stopped that run on a post-edit verification, so
the final answer required a separate run with a higher limit.

With an 18-request limit, the same prompt completed in 15 requests and 239.753
seconds. The model inspected and read the file, returned from `deep-thinking`,
briefly reopened and exited that skill without further inspection, then entered
`file-processing`. It called `edit-file`, inspected and reread the edited file,
closed the skill, and confirmed the verified value in Italian. The client
independently checked the fixture bytes against the SHA-256 above. The
requests carrying a prior `<thinking>` header were 6, 7 and 8. Provider wall
seconds by request were `8.673, 31.620, 17.132, 13.266, 13.465, 8.572, 30.434,
6.494, 29.172, 13.227, 12.749, 17.291, 12.681, 12.850, 11.598`. These timings
describe a workflow check on the running model.

After recording the results, the dedicated `.test-tmp` directory was removed.
It held 248,864,520 bytes of disposable builds, tests and model fixtures.
