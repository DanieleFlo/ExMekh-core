# History compaction decisions · 2 December 2026

The frozen baseline is DS4 `955008c0a37614dd1ddf10f1066a579fe771ac9c` with
bundled SDK wheel SHA-256 `f860977b02cff38ee11f445889e78aa67f6a28882b1e0132b9390b29f5984724`.
The ExMekh Lib source base is `55522672272e6296f830acc67355ff34ed764dd9` plus
the baseline vendored patch. The five existing bands were 1–9, 10–49,
50–79, 80–94 and 95–100. The previous renderer documents authoritatively
what each band did in `core/history_compaction/policy.py` and `images.py`.

## Investigation and design before implementation

- The baseline scoring schema uses integers and normalization rewrites some
  choices relative to the other outputs in the same request. The replacement
  uses five Pydantic Literal strings and applies each decision independently.
  Existing size floors still avoid generating a summary for a short source.
- `core/history_compaction/presentation.py` could emit an inline-output or
  assistant summary with no file path for its original. The temporary
  `OutputFileSession` removes its files on close, so its paths cannot back
  a persisted checkpoint. Use immutable, workspace-relative original files
  and keep the original span if its required source cannot be published.
- The previous audit and local reports
  `compaction-catalog-overhead-20261016.json` and
  `adaptive-compaction-budget-20261016.json` preserve the complete request
  check, the existing large-output fallback and the ability to read evidence
  after the SDK produces a projected history.
- DS4 at the baseline uses strict structured response schema rendering in
  `ds4_server.c:parse_responses_text_format` and the existing Qwen prompt.
  Transformers `d4fcbccd0966ace9505b9cbd3041d28ad822d8a7` at
  `src/transformers/models/qwen3_vl/processing_qwen3_vl.py:replace_image_token`
  and llama.cpp `1a064ab0921238c1daa397d6f4a900ef33884de2` at
  `tools/mtmd/clip.cpp` verify image positions are determined by actual
  attachments. Strata `1735d6471df29b42c26170efaac1f1446a58640f` at
  `tools/vision/strata_vision.cpp` consumes those projected chunks.
  These sources do not implement this SDK decision policy. Maintain the
  existing image eligibility and wire payload without changing a kernel,
  dispatcher, model input template or numerical gate.
- [The Complexity Trap](https://arxiv.org/abs/2508.21433) motivates a cheap
  path-only choice and measuring auxiliary work separately from the next
  inference. [Anthropic's engineering article](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)
  motivates just-in-time recovery by stable path and keeping decisions
  and pending work in summaries. [LongMemEval](https://arxiv.org/abs/2410.10813)
  informs cases for exact identifiers, later corrections and missing facts.
  The cases are controlled, realistic fixtures, independent of those corpora.

## Benchmark protocol

Run the same cases with the two SDK wheels, the same native server, model,
reasoning disabled for auxiliary generation, then resume with a fixed
temperature. One warm-up is excluded. Cases have two genuine tool-result
messages and place evidence between routine rows. Reports separate
compaction and resume latency, prefill/decode token counts, and answer
checks. Workspace fixtures are private and generated locally. The benchmark
targets compaction and the immediately resumed request.

The local 955008c SDK at `core/history_compaction/images.py:reopened_image_batch`
already protects a reread image for one inference. The same condition applies
to a summarized source: if the automatic threshold is still exceeded,
summarizing the file read immediately can hide the original again. Reuse
the existing one-inference protection for `original_path` and
`assistant_original_paths`. The Transformers, llama.cpp and Strata
revisions above implement inference-side prompt consumption. They have no
second source of truth for this agent-side file lifecycle.

### Initial live discrepancy

The first candidate run stopped at the Kubernetes readiness fixture. The
server finished an auxiliary summary with `finish=length` at 128 generated
tokens. The baseline stopped none of its 24 fixtures. At DS4 `955008c`,
`ds4_server.c` reports a capped Responses generation as incomplete. SDK
`5552267` at `core/providers/response_openai.py:_ensure_completed` raises
`ProviderResponseIncompleteError` before exposing partial text.
The baseline compactor catches no such specific summary failure. The earlier
catalog report already distinguishes output capped by the diagnostic from
successful generation. No change is appropriate to model sampling, backend
dispatch or usage reporting. Tighten prompts, prefer keeping concise evidence
over spending a generation to repeat it, and keep the affected span intact
when that summary returns incomplete. Repeat the paired and independent tests.

## Short-context diagnostics

The first two cohorts characterized request overhead and the structured schema
at a 4,096-token server context. They are diagnostic only. Both variants used
Qwen3.8-27B-UD-Q4_K_S, its F16 vision projector and the same CUDA build on an
RTX 3090 (driver 617.42). The per-request generation cap was 128 tokens.
There was one excluded warm-up and one measured observation per case and variant.

| Cohort | Correct, baseline → candidate | End-to-end p50 | End-to-end p95 | Auxiliary summaries |
| --- | ---: | ---: | ---: | ---: |
| 24 controlled scenarios | 24/24 → 24/24 | 9.28 s → 5.65 s | 12.93 s → 17.36 s | 14 → 3 |
| 20 excerpts from archived reports | 20/20 → 19/20 | 10.00 s → 5.23 s | 12.80 s → 9.23 s | 19 → 1 |

The short suite resumes directly with the compacted request and checks the
annotated fact. It does not repair missing text with a tool call. In
`budget-review`, the response was `UNKNOWN` when the expected frontend test
count was 1,070. The forced short compactions had sparse context below the
automatic admission threshold. The 24-case aggregate resumed prompt grew
from 17,309 tokens before projection to 18,862 with the candidate. A short
conversation can cost more to represent once recovery metadata is added.

The controlled p95 increase came from three summary calls. Their native prompt
processing took 9.830–11.341 s at approximately 28–30 tokens/s. Decode took
0.897–1.143 s. The server log shows a changed system prefix and two short
prefill portions for each call. At native revision `955008c`, these
observations are on the `agent-system` path that writes a prefix checkpoint.
The SDK does not control CUDA suffix dispatch. The Transformers and llama.cpp
sources above describe prompt semantics and projected input boundaries. They
provide no basis for changing this backend's kernel threshold from these
isolated observations. No kernel, dispatch or KV parameter was changed for
the candidate. Treat the observed tail separately from the median gain and
the large decrease in summary calls.

## Long-context benchmark and model judge

The primary cohort has 20 distinct conversations. Each opens with real
historical report outputs from four checked-in artifacts. The relevant case
is inserted at an early, middle or late position among that background. The
content to compact remains a sequence of actual assistant/tool exchanges,
with the earlier user messages protected by the normal policy.

The cohort uses five redacted saved Agent chats, five excerpted reports
and ten authored scenarios in French, German, Spanish, Portuguese,
Japanese and English. Five cases contain pixels. The one photograph is
a resized image from an actual saved Agent chat. The four graphics use
known visual properties with no answer in their file names. Records
retain only reviewed source excerpts and no private uploaded attachments.
The measured inputs have at least 15,000 estimated request tokens before
compaction. The report retains rendered request fingerprints, selection
usage from DS4 and vision delivery counts.

Both variants use a 24,576-token CUDA context and a 256-token generation
limit, with fresh server KV directories and reversed case order.
The compactor runs once, followed by one resumed inference. The harness
permits one real reread of a tool image when the resumed response explicitly
requests a recorded workspace path. Latency includes that optional step.
It excludes model startup, corpus construction, warm-up and judging.
The measured order and number of repeats can affect cache behavior and
tail estimates. The results characterize this fixed backend and corpus.

The continuation may answer in its own words. Qwen3.6-27B uses llama.cpp build 998 at `1a064ab09` and the Chat
Completions API with thinking disabled. It grades the same baseline and candidate outputs in both positions, with both variants
unnamed. It sees a human-annotated reference fact and a short source
excerpt, including a visual reference for image cases. The grade for
each answer averages the two orders. Correctness, grounding and
instruction adherence each use an ordinal scale from 0 to 2. A separate
fact check recognizes equivalent form for identifiers and some localized
numeric spellings. The model judgment remains primary for paraphrases
and supported uncertainty.

The quality score weights correctness 50%, grounding 25%, instructions
15% and the objective fact check 10%. The composite weights quality 80%,
estimated resumed-context reduction 10% and paired relative speed 10%.
Relative speed is the faster wall time divided by the variant's wall time.
Context reduction is the nonnegative fraction of prompt tokens removed.
The composite is a reporting choice and has no role in runtime compaction.
Raw component grades, token counts, elapsed seconds and both answers are
retained for audit. The method uses reference-guided grading and swapped
positions from [MT-Bench](https://arxiv.org/abs/2306.05685) and structured
criteria as explored in [G-Eval](https://arxiv.org/abs/2303.16634).
The evidence positions follow the experimental motivation of
[Lost in the Middle](https://arxiv.org/abs/2307.03172).

## Long-context results

| Metric | Baseline | Literal decisions |
| --- | ---: | ---: |
| Completed continuations | 17/20 | 20/20 |
| Objective fact checks after locale-aware matching | 80% | 95% |
| Mean blended quality, out of 100 | 81.19 | 95.56 |
| Mean composite, out of 100 | 78.83 | 94.89 |
| End-to-end p50 | 51.57 s | 41.73 s |
| End-to-end p95 | 88.41 s | 58.48 s |
| Compaction p50 | 46.89 s | 35.57 s |
| Resumed prompt tokens p50 across 17 completed pairs | 2133 | 2190 |
| Summary calls, including capped generations | 47 | 14 |

| Request stage | Prefill p50, baseline → candidate | Decode p50, baseline → candidate |
| --- | ---: | ---: |
| Selection | 29.54 s → 28.63 s | 2.21 s → 2.09 s |
| Summary | 2.72 s → 2.34 s | 1.79 s → 1.38 s |
| Resume | 3.74 s → 4.34 s | 0.10 s → 0.11 s |

Estimated histories ranged from 16,605 to 18,051
tokens before compaction. DS4 recorded at least
17,516 selection prompt tokens for the baseline
and 17,384 for the candidate. The original run
stamped tool headers with wall time. The replay restored those timestamps
and matched the original SHA-256 for all 17 completed baseline requests.
Three baseline trials ended before their input fingerprint was recorded.
Their replay uses the same archived source data and approximate header time.

Latency distributions include completed cases for each variant. Within the
17 completed pairs, the candidate was faster in
15 cases, with a median change
of -10.29 s.
The baseline's three incomplete cases reached the 256-token limit in a
summary call. The candidate completed the same cases without relying on
partial responses. The faster median primarily reflects fewer summary
calls. The resumed prompt is slightly longer on the matched pairs.

Both versions delivered pixels for all five visual cases. SDK regressions
cover path replacement for all four lower decisions. The separate live
tests on Qwen3.8 verify that `detailed_summary` opens the image from its
path and `essential_context` sends the pixels directly through both APIs.
The dedicated browser test reopens the original full text through
`inspect-file` then `read-file` after reload under compaction pressure.

In `budget-review`, the archived report's `938` was incorrectly reported
as the relevant value of `1070`. The baseline replied `UNKNOWN`. The judge
gave the candidate 11.25
quality points on that case, compared with
23.75
for the baseline. This is a remaining retrieval error in the measured
workflow. The judge disagreed between the two orders on at least one
dimension for 1 baseline answers and
1 candidate answers. The report retains
both reasons.

## Verification

- 3,740 SDK tests passed with live tests excluded.
- 1,390 Agent tests passed, including Playwright, against the bundled wheel.
- Five independent CUDA checks passed for oversized history and multimodal
  delivery, including both Responses and Chat Completions.
- The package lock, vendored patch applicability and lint and format checks
  passed.

The [machine-readable results](history-compaction-decisions-20261202.json)
include both answers, both orders of the model judge and per-call metrics.
The [benchmark README](../../agent/benchmarks/README.md) gives rerun commands.

## Review follow-up

The benchmark above records the wheel and prompt timings from the measured
comparison. The subsequent review keeps those measurements as historical
evidence and verifies the revised wheel separately.

- When an image is replaced by a reference, the workspace saves its pixels as
  a content-addressed PNG. Editing the original project file afterwards leaves
  the historical reference readable with the original pixels. File-only
  outputs are validated through the normal image reader. If an original
  cannot be published, the affected history span stays intact.
- Wheel sync stages and restores the wheel, project metadata and lockfile
  together when an installation command fails.
- The benchmark runner owns call timing. Reporting and judging validate
  sample identities and fingerprints through the same pairing logic. The
  refactored reporter reproduces the saved long-context report byte for byte
  from its run logs and judgments.
- The server's live replay tests exercise the five current literals, including
  rejection of a decoded value outside the schema and preservation of the
  agent checkpoint during auxiliary classification.

The reviewed build passed 3,741 SDK tests, 1,398 Agent tests, nine live
CUDA tests and the native server suite. The live cache suite passed four
cases and the independent replay matched the prompt token count with and
without the live tool binding. The compatibility and sampling suite ran
25 cases with three skipped.
