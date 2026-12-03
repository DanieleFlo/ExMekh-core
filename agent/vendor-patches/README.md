# ExMekh Lib patches in the bundled wheel

The current wheel is built from ExMekh Lib revision
`55522672272e6296f830acc67355ff34ed764dd9` plus the patches
[`exmekh-lib-history-compaction-audit.patch`](exmekh-lib-history-compaction-audit.patch),
[`exmekh-lib-compaction-decisions.patch`](exmekh-lib-compaction-decisions.patch),
[`exmekh-lib-compaction-inspection.patch`](exmekh-lib-compaction-inspection.patch),
and [`exmekh-lib-native-image-references.patch`](exmekh-lib-native-image-references.patch).
The patches preserve workspace references for images, constrain retention decisions
to five literals, and store summarized text in workspace files.
Image references use snapshots of the original pixels for later reads.
Applied compactions carry each classification batch with its output values
and field descriptions for inspection in the chat timeline.
Image editing prepares local files for the reference dimensions reported by
the image server and uploads converted pixels through the existing media API.
The wheel SHA-256 recorded in `agent/uv.lock` is
`9cd99f47e790b10054b9dfebe06561092d7114d51fb9d164c8af5bb5ef1460d5`.

From the repository root, use a clean SDK checkout at the pinned revision
under `exmekh_lib/`, apply the patches in order, and run the wheel sync.

~~~sh
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-history-compaction-audit.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-compaction-decisions.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-compaction-inspection.patch"
git -C exmekh_lib apply "$PWD/agent/vendor-patches/exmekh-lib-native-image-references.patch"
./agent/sync_exmekh_lib.sh
~~~

## Earlier wheels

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
