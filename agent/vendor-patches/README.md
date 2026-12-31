# ExMekh Lib patches in the bundled wheel

## 2026-12-31 · Build from ExMekh-Lib

The current wheel is built directly from ExMekh-Lib
`724adbe066714b67b7c6e3efc1067cc0fb38e32d`. The source includes the
conversation search hook, compaction, image handling, tool output rendering
and usage accounting. The SDK also validates restored skills before updating
the live conversation. The patches below document older releases and should
not be applied on top of this checkout.

With the separate repository at `exmekh_lib/`, run these commands from the
DS4 root. Use uv 0.12.3 on Linux for a byte-for-byte comparison.

```sh
git -C exmekh_lib rev-parse HEAD
(cd exmekh_lib && uv build --offline)
cmp exmekh_lib/dist/exmekh_lib-0.1.0-py3-none-any.whl agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl
sha256sum agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl
```

The SHA-256 recorded in `agent/uv.lock` is
`284ff53842d2bc899a6b2ee2fc0c737e0e080ff797c4db0dacb78e9aa29b8971`.
For future releases, update the SDK sources, rebuild, replace the bundled
wheel and refresh its lock entry. Reinstall the local package if reusing the
same version and test the frontend against the installed build.

## Historical build from 2026-12-30 · Conversation recall and tool-aware compaction

[The conversation patch](exmekh-lib-conversation.patch) adds a per-node search
callback to `get_execution_history`, keeps the latest parallel tool batch at
the soft threshold when an earlier batch is eligible, and makes the compaction
prompt lead with the current objective, evidence and next step. The frontend
owns archive selection, search scope and the soft reserve.

Rebuild from the repository root with Python 3.11 or later and Git. The
[rebuild script](rebuild_conversation.py) reads the bundled wheel from DS4
`79e5a917b845593434d3cc2efd1e85d4e4763f4d` to retain local changes absent
from the standalone SDK at `82566d1cc8ed0191326576e43ce043b02a93379f`.
It applies the source patch in a temporary directory and rebuilds and checks
all 304 payload entries against the wheel's RECORD.

```sh
python3 agent/vendor-patches/rebuild_conversation.py /tmp/exmekh-rebuilt.whl
git show 0ec49dd3:agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl | cmp /tmp/exmekh-rebuilt.whl -
```

The historical wheel SHA-256 was
`00b1524ddaac3b701c500948a0e52cd4336caa1deaf4e02d7417550b6f9b247b`.
The corresponding lock entry is available at DS4 commit `0ec49dd3`.

## 2026-12-30 · Search backends

The [web backend patch](exmekh-lib-web-backends.patch) removes Bing from
the default text search list. DDGS 9.16.0 treats an unrecognized backend as
an automatic search, duplicating requests to other engines. The regression
test checks the configured list against the installed text engine registry.
The `search_failed` hint also tells the model to report a failed single attempt
and to avoid inventing links or generating an image to stand in for results.

The patch is the [SDK fix merged into main](https://github.com/DanieleFlo/ExMekh-lib/commit/82566d1cc8ed0191326576e43ce043b02a93379f)
relative to SDK revision `7c780c30ef3e53b07322c7fc15ca6e0239da0af5`.
The bundled wheel at DS4 revision `1c7ad9a5437ce05654fd9669af2bb971af669c9f`
already includes [other Agent changes](../../docs/diagnostics/clean-code-review-20261219.md).
To preserve those changes, the update replaces only `exmekh_lib/config/web.py`,
`exmekh_lib/config/tool_errors.py` and their checksums and lengths in `RECORD`,
keeping the original ZIP entry metadata.
All 304 recorded hashes and sizes were verified. The wheel SHA-256 changed from
`767eabe2d708be1901e85149f76b33288bb42eb75d88ac6b69eb2db46e5e4953` to
`923929ab3c626b84f659184ab4635bedac2fe9d5a089a0471d4309f6fa3ff4df`.

## Earlier builds

The December 11 wheel was built from ExMekh Lib revision
`36f462d4b954e3f376549a50f8f5c80f150e74f0` plus
[`exmekh-lib-agent-overlay-36f462d.patch`](exmekh-lib-agent-overlay-36f462d.patch),
[`exmekh-lib-readable-text.patch`](exmekh-lib-readable-text.patch),
[`exmekh-lib-tool-examples.patch`](exmekh-lib-tool-examples.patch),
[`exmekh-lib-active-scope-guidance.patch`](exmekh-lib-active-scope-guidance.patch),
[`exmekh-lib-tool-scope-fallback.patch`](exmekh-lib-tool-scope-fallback.patch), and
[`exmekh-lib-skill-opening-example.patch`](exmekh-lib-skill-opening-example.patch).
The SDK revision provides deep-skill restoration. The overlay records the
Agent's replay, compaction, tool-result and usage behavior. The wheel contains
353 entries under `exmekh_lib/`.

The wheel SHA-256 recorded in `agent/uv.lock` at that time was
`1a661107e462fb3d0d019bfc83e9791b6a4e6be34fc68ad95fd5050570529da5`.
From the repository root, prepare a clean `exmekh_lib/` checkout at the pinned
revision, apply the patches, and build with the pinned backend.

~~~sh
git -C exmekh_lib apply \
  "$PWD/agent/vendor-patches/exmekh-lib-agent-overlay-36f462d.patch" \
  "$PWD/agent/vendor-patches/exmekh-lib-readable-text.patch" \
  "$PWD/agent/vendor-patches/exmekh-lib-tool-examples.patch" \
  "$PWD/agent/vendor-patches/exmekh-lib-active-scope-guidance.patch" \
  "$PWD/agent/vendor-patches/exmekh-lib-tool-scope-fallback.patch" \
  "$PWD/agent/vendor-patches/exmekh-lib-skill-opening-example.patch"
sed -i 's/\r$//' exmekh_lib/src/exmekh_lib/capabilities/deep-skill/file-processing.md
sed -i 's/\r\?$/\r/' \
  exmekh_lib/src/exmekh_lib/capabilities/deep-skill/deep-thinking.md \
  exmekh_lib/src/exmekh_lib/capabilities/hds/main.md
uv build exmekh_lib --force-pep517 --wheel \
  --build-constraint <(printf '%s\n' 'uv-build==0.11.33')
~~~

The scope fallback patch adds the configurable `search_tool_name` runtime
tool. It returns paths and navigation steps in the standard XML result format.
It shares path filtering with `search_tool_outputs`.

The scope guidance patch advertises the callable tools and skills at root and on
skill entry. The prompt shows that opening a skill means calling a tool with
the exact skill name. It describes lookup by skill path or output ID and the meaning
of result headers. Deep Thinking hands workspace edits back to its caller.
See the [incident report](../../docs/diagnostics/agent-deep-skill-tool-scope-20261211.md).

The recorded `edit-file` calls supplied closing tags in the replacement string.
The model-facing description now specifies the two self-closing markers and the
end of the literal replacement. Generic examples show replacing and removing a
line. The SDK tests verify one or two examples for each of the 23 native calls,
including skill entry and exit, across the root and skill prompts. They also
apply both edit examples to temporary files. The offline source suite passed all
3,792 tests with `python -m pytest -q -n 4 --dist=loadgroup -m 'not live' -p no:cacheprovider`.
The installed wheel passed all 16 example and interactive-edit tests, and the
Agent passed its 14 tool-contract and configuration tests.

The reading fix uses decoded text to produce bounded ranges and preserves parser
diagnostics for malformed Python, JSON, YAML and XML. A file report owns the
verification of its delivered evidence. Metadata-only inspections return the
diagnostic and file metadata without granting read access. Regression tests
cover explicit inspection, automatic recovery and metadata-only validation.

The source change is ExMekh Lib commit
`e909615258e9cb4d19b179070660a91e0023f40d`. In a clean source snapshot with
this patch, `python -m pytest -q -n 4 --dist=loadgroup -m 'not live' -p no:cacheprovider`
passed all 3,788 offline tests. All 553 file-inspection tests also passed when
importing the installed wheel. Two SDK capability-catalog tests expect the
upstream tool inventory and fail with the Agent overlay in both wheels.

The frontend default-configuration test now clears supported environment
overrides inside the test. The first offline suite run reached 100% branch
coverage and passed 1,619 tests. The only failure was the assertion for the
default reasoning effort when the local environment supplied `high`.
The full rerun with the installed wheel passed all 1,620 offline tests and
reported 100% branch coverage with
`uv run --frozen --offline --no-sync pytest -q -n 8 -m 'not live' -p no:cacheprovider`.

Compared with the previous locally built Python fix
(`e873c68186cda0e0c36f85a98a3f5ab2f92246709de97cb36ee42a3cdda610db`),
the readable-text wheel changed `file_inspection/service.py`, `file_inspection/evidence.py`,
`file_inspection/runtime.py` and the wheel's `RECORD`.

## Earlier wheels

The previous wheel was built from ExMekh Lib revision
`a7c17a2cb82db10f74db9912f542f6cade0d25ff` plus
[`exmekh-lib-agent-overlay-a7c17a2.patch`](exmekh-lib-agent-overlay-a7c17a2.patch),
[`exmekh-lib-immediate-output-args.patch`](exmekh-lib-immediate-output-args.patch),
[`exmekh-lib-exit-json.patch`](exmekh-lib-exit-json.patch),
[`exmekh-lib-skill-scope-guidance.patch`](exmekh-lib-skill-scope-guidance.patch)
and [`exmekh-lib-token-usage.patch`](exmekh-lib-token-usage.patch).
The overlay preserves the agent's typed compaction decisions, compaction audit
details, persistent originals, and native image references. The SDK revision
includes tool-output archives, skill previews, and HDS file-tool inheritance.
New immediate tool replies omit the duplicate XML `<args>` block.
Explicit `read_tool_output` replies include the original arguments for active
and saved executions.
Exit validation accepts nested JSON in the handoff text.
The shared system prompt teaches native skill entry and one-level returns
with examples.
The OpenAI adapters retain optional cache-read, image and system prompt counts from prompt usage.

The wheel SHA-256 recorded in `agent/uv.lock` is
`d13280b200648fdbb7291a7b6ac65a55537186fc4ce04845f8eda15de11b5207`.
Apply the patches in a clean SDK checkout at the pinned revision before running
`./agent/sync_exmekh_lib.sh`. To reproduce the recorded binary with the same
backend version, run the following from the repository root in Bash.

~~~sh
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-agent-overlay-a7c17a2.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-immediate-output-args.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-exit-json.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-skill-scope-guidance.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-token-usage.patch"
uv build exmekh_lib --force-pep517 --wheel \
  --build-constraint <(printf '%s\n' 'uv-build==0.11.33')
~~~

The earlier wheel was built from ExMekh Lib revision
`55522672272e6296f830acc67355ff34ed764dd9` plus the patches
[`exmekh-lib-history-compaction-audit.patch`](exmekh-lib-history-compaction-audit.patch),
[`exmekh-lib-compaction-decisions.patch`](exmekh-lib-compaction-decisions.patch),
[`exmekh-lib-compaction-inspection.patch`](exmekh-lib-compaction-inspection.patch),
[`exmekh-lib-native-image-references.patch`](exmekh-lib-native-image-references.patch),
[`exmekh-lib-used-tool-previews.patch`](exmekh-lib-used-tool-previews.patch),
[`exmekh-lib-output-archive.patch`](exmekh-lib-output-archive.patch),
and [`exmekh-lib-hds-file-reading.patch`](exmekh-lib-hds-file-reading.patch).
The patches preserve workspace references for images, constrain retention decisions
to five literals, and store summarized text in workspace files.
Image references use snapshots of the original pixels for later reads.
Applied compactions carry each classification batch with its output values
and field descriptions for inspection in the chat timeline.
Image editing prepares local files for the reference dimensions reported by
the image server and uploads converted pixels through the existing media API.
Skill returns include optional `used-tools` previews with the first and last
ten model tokens of each available output body. Structured values use compact
JSON and short bodies appear in full. The original XML result and output ID
remain available through the normal tool-output API.
Output search matches separate keywords across metadata and accessible output text.
The client archives long outputs in the managed workspace directory by chat
lineage and node. Reads after restore publish a fresh file manifest. Older
manifests retain their original paths and report when their files have expired.
The main HDS exposes `inspect-file` and `read-file` directly. Both bundled
skills inherit those two tools through their parent scope.
That wheel's SHA-256 was
`82749fe9226b422084855654f7696f718cbf84ec933b80cdaac26d9cee6f5396`.

From the repository root, use a clean SDK checkout at the pinned revision
under `exmekh_lib/`, apply the patches in order, and run the wheel sync.

~~~sh
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-history-compaction-audit.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-compaction-decisions.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-compaction-inspection.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-native-image-references.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-used-tool-previews.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-output-archive.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-hds-file-reading.patch"
./agent/sync_exmekh_lib.sh
~~~

The earlier file-inspection wheel used SDK revision
`e635fb23e28584ec8039d82c0ee91a0cef9db164` plus
[`exmekh-lib-file-inspection-compaction.patch`](exmekh-lib-file-inspection-compaction.patch).
Its SHA-256 was
`d529e871a1a1d38a75b5644e5257ed6bd0d257284130fddf7dabaa471d6b7950`.

The archived `exmekh-lib-native-image-upload.patch` reproduces the earlier
wheel built from `260bc59397872c391333c3f9fd00a2832ff90b46` plus PNG
conversion. Its SHA256 was
`76396a549db4184c168f093d2cadd6cece497807604f811c1ae3b09a08bcdd95`.

The archived `exmekh-lib-image-progress.patch` describes the earlier wheel
built from SDK revision `ed3a744c9843ce9980f2fdf87db32c73d104cd91`. The
patch includes stream validation, model-independent discovery and the optional
`active_items` field for shared batch progress. It is retained for reproducing
the qualification evidence for that earlier wheel.

Previous wheel baseline:

`exmekh-lib-budget.patch` applies to ExMekh Lib commit
`1a94657fd1127375a221349087ce33cae0c9edcc`. It includes implementation and
regression tests. The bundled `agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl`
was rebuilt with `uv build --wheel` from that revision plus this patch.
The wheel metadata and dependency versions are unchanged; `agent/uv.lock`
records the new wheel SHA256:
`97e0119e2b7767bd4af6ec74d39987c73a00b7fe5671d0406bbae5b4c2b76139`.

The node runtime owns automatic history replacement. Before changing history,
scope anchors or emitting an archive event, it checks the complete candidate
request with the caller's token estimator. A budgeted automatic replacement
must be smaller and fit the prompt limit. Otherwise original messages remain
available, the policy observes the unchanged context, and the existing capacity
guard still stops an oversized request. Explicit manual compaction retains its
existing contract. No frontend access to SDK internals is required.

`FileEditingSettings.from_environment()` supports the explicit temporary
`EXMEKH_INTERACTIVE_TIMEOUT_SECONDS` override. The default remains 300 seconds;
only finite positive values are accepted. The local Metal qualification profile
selects 1200 seconds. Unset the variable to restore the default. Reinstalling
the locked wheel preserves support for this setting.

The patch also removes external DNS from one mocked browser workflow test;
URL validation still runs against a fixed public address.

To rebuild, start from a clean checkout of the pinned SDK revision, apply the
patch with `git apply`, and use the existing `sync-exmekh-lib` command from
`agent/`. That command builds the wheel and refreshes its locked hash before
installing it. Do not replace the patched wheel with an unpatched upstream
build when reproducing these qualification results.

Verification: 1510 SDK owner tests pass from source; 159 compaction/settings
tests pass against the installed wheel. The frontend suite is checked
separately. Reports are under the T06–T07 Metal qualification evidence.
