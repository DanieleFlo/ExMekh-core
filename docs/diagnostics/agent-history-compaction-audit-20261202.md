# Agent history compaction audit · 2 December 2026

The original report tested `00d527d2a69ce3b084d978e1a576fad4b7862bbb`. All
seven functional cases and the eighth no-op-summary contract reproduced on
`f2578fa8725ebcb193923773907fdcee27fd07ad` with its tracked wheel
(SHA-256 `a8a672a89350081967972a038fe301730283d8d4bdb74fead86ab4b8d55925f2`).
The probe needed only removal of the obsolete mock of `model_context_lengths`.
The SDK installed in the existing virtual environment differed from the
versioned wheel. The independently extracted wheel is the baseline. Its
package source matches ExMekh Lib
`55522672272e6296f830acc67355ff34ed764dd9` byte for byte. The older wheel
documented in the vendoring notes used `e635fb2` plus a file-inspection patch.

| Case | Baseline evidence and implementation boundary |
| --- | --- |
| Scoring blocks inference | A prompt of 8,410 fit the 8,510 limit. Its scoring prompt of 8,735 blocked the next call. Keep the existing scoring request when it fits. Try a reduced auxiliary request for an oversized single entry and allow the original request when only auxiliary compaction exceeds the budget. The node stays responsible for final admission. |
| Vision budget | A 2,048-square image and its hash both counted as 70 in DS4 and the generic counter exhibited the same equality. Use ordered provider content, the DS4 Qwen geometry, and two native wrapper tokens per image. Keep a generic estimate where the endpoint exposes no compatible image budget. |
| Steering image | The in-flight request and visible transcript contained the image. The checkpoint and replay did not. Serialize attachments at the SDK snapshot boundary, shared by final, nested, and compaction histories. |
| Image identity | Identical flattened RGB bytes produced a shared digest for 8×16 and 16×8. Live inference used both shapes. Replay used 16×8 twice. Retain the actual parts in the snapshot and include mode and dimensions in compact image identity. |
| Model switch | A saved 85,020-token observation caused an extra summary/checkpoint after changing model. Restore observations only with matching request origin. Unidentified observations remain displayable. |
| Capacity change | Reducing capacity to 6,800 during the turn allowed a second prompt beyond the 5,950 limit. Resolve capacity at request boundaries and recheck after auxiliary work. |
| Phantom thinking | The rendering with a JSON null string counted 27 tokens and its normalized equivalent counted 23. Use the same parsed calls for detecting and rendering tool context. |
| No beneficial summary | Eight short-reply turns triggered 28 auxiliary summaries with zero replacements. Skip short assistant-only spans when they cannot cover the overhead of a compaction exchange. |

## Source comparison before implementation

- DS4 `f2578fa` at `ds4_image.c:ds4_image_qwen3vl_plan`,
  `ds4.c:qwen4_vision_max_tokens`, `ds4.c:ds4_prompt_append_vision`, and
  `ds4_server.c:chat_history_uses_tool_context` owns the native behavior.
  The Qwen3.8 patch size is 16 with a 2×2 merge. Native resize aligns to 32,
  uses 64 as the minimum budget and defaults to 1,024 as the maximum.
  The server tokenizes text on either side of an opaque image marker, then
  inserts the start token, visual positions, and end token.
- Transformers `d4fcbccd0966ace9505b9cbd3041d28ad822d8a7`,
  `src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py:smart_resize`
  and `src/transformers/models/qwen3_vl/processing_qwen3_vl.py:replace_image_token`
  verify the rounding pattern and merged-grid counting. The Qwen2-VL factor
  and pixel defaults do not apply to the DS4 Qwen3.8 projector.
- llama.cpp `1a064ab0921238c1daa397d6f4a900ef33884de2`,
  `tools/mtmd/clip.cpp` and `tools/mtmd/models/qwen3vl.cpp` implement
  projector-specific geometry and token limits. The Qwen2/2.5/3 VL fallback
  of 8 to 4,096 positions is specific to that implementation.
  Strata `1735d6471df29b42c26170efaac1f1446a58640f`,
  `tools/vision/strata_vision.cpp`, passes the optional limits to llama.cpp
  mtmd and reads the actual chunk token count. It provides no independent
  agent admission implementation.
- Local reports `docs/architecture/qwen27-vision-checkpoint-20261001.md` and
  `docs/architecture/compaction-budget-clean-review-20261016.md` cover native
  vision parity and the requirement that admission see the complete request
  with generation reserve. Current changes concern chat history, accounting,
  and metadata. No tensor, numerical tolerance or kernel dispatch changes are
  needed.
- Compaction planning is owned by ExMekh Lib `5552267` under
  `core/history_compaction` and
  `core/agents/node/node_runtime.py`. The current frontend policy and archive
  live in `agent/src/exmekh_agent/exmekh_bridge`. The previous experiments
  `docs/performance/compaction-catalog-overhead-20261016.json` and
  `docs/performance/adaptive-compaction-budget-20261016.json` motivate
  retaining bounded scoring, recoverable originals and admission checks.
  The model/kernel implementations have no analogue for this SDK policy.

Other costs measured on the baseline: 193 copies of the first tool argument
at 32 turns (18.54 MB JSON); around 16.8 MB for 256 distinct large token-cache
keys; 102,018 bytes read for the external-output scoring case even when the
result was only a reference. These are local mock-provider and filesystem
measurements.

## Verification

- All eight contracts from the supplied audit pass against the rebuilt SDK
  wheel. The 8,735-token scoring draft falls back to a 355-token scoring
  request in the 8,510-token test. Both main inferences complete. A separate
  regression check forces every scorer draft over budget and proves that a
  fitting main request still proceeds with the original history.
- With a live capacity reduction to 6,800, the first 5,777-token request
  proceeds and the fallback scorer stays below the new 5,950-token prompt
  limit. The subsequent oversized main request is rejected before transport.
  A second regression changes capacity during scoring and checks the same
  transport invariant.
- The checkpoint and raw transcript retain steering pixels. Replayed user
  turns preserve the 8×16 and 16×8 image order, including older checkpoints
  when their original user occurrences can be matched unambiguously.
- The existing CPU preprocessing fixture produced 64, 1,024 and 1,024 visual
  tokens for 64, 1,024 and 2,048 pixel squares at the default cap. A comparison
  between the Python estimator and native C planner matched 2,585 valid
  geometry and cap combinations.
- The RTX 3090 run used Qwen3.8-27B-UD-Q4_K_S, its F16 projector, a 4,096-token
  context, and `DS4_QWEN4_IMAGE_MAX_TOKENS=128`. All 10 cases in
  `tests/test_qwen35_vision_api.py` passed. Measured prompt deltas from the live
  server and Agent matched at 66, 123 and 119 tokens for 64×64, 1,024×1,024
  and 1,200×800 images respectively. These deltas include the two wrapper
  tokens. Generic endpoints without native metadata use an approximation.
- The short-answer probe made zero summary requests over eight turns,
  compared with 28 on the pinned baseline. The 256 distinct large prompts
  retained zero token-cache entries, compared with about 16.8 MB of traced
  allocations on the baseline. This verifies auxiliary call counts and
  cache retention. It does not measure a hardware latency improvement.
- Session storage and external output reads still reproduce. At 32 turns,
  the first tool argument appeared 193 times in 17.65 MB of JSON. The
  external-output case read 102,018 bytes before scoring and then retained
  only an output reference.
- The Agent suite passed all 1,384 non-live tests, including browser cases,
  against the final wheel. The SDK suite passed 3,741 tests with 76 live
  tests deselected. The native server test binary and all 31 managed-Core
  tests passed. The final CUDA build and vision gate used the standard
  build flags for `CUDA_ARCH=sm_86`.

## Follow-up on scored image outputs

The follow-up baseline is DS4 `f2578fa8725ebcb193923773907fdcee27fd07ad`
with the audit fixes above and wheel SHA-256
`cefc4d4e2120e95efe8811c77d990431ec0fd6f43225ccc2cefa774c1e12a312`,
built from SDK `55522672272e6296f830acc67355ff34ed764dd9` plus the applied
audit patch. With an 11×17 `read-file` attachment, scores 1 and 94 still
delivered the pixels, and scores 95 and 100 supplied no explicit `image_paths` field.
The old presenter copied every attachment from visible tool messages.
The replacement archive used compact dumps and discarded tool attachment
payloads. Frontend execution restoration also discarded archived attachments
when recreating the tool-output cache.

Source comparison before implementation:

- The SDK's `core/history_compaction/{projection,compactor,presentation,policy}.py`
  protects user and steering inputs and scores completed tool outputs. The
  highest existing text-score band starts at 95. Image retention uses the raw
  score so text-summary quota normalization cannot demote an important image.
  Direct user inputs keep their existing protection.
- `core/models/provider_request.py:_include_tool_attachments` adds companion
  user content after the complete tool batch. Both OpenAI mappers serialize
  its ordered image parts. This existing wire contract is also the right
  attachment path for synthetic exchanges and saved tool-output reads.
- DS4 `f2578fa` at `ds4_server.c:parse_openai_content`,
  `parse_responses_content_array_multimodal` and
  `test_responses_tool_image_output` accepts typed image blocks.
  `ds4.c:ds4_prompt_append_vision` inserts the projected tokens. Transformers
  `d4fcbccd0966ace9505b9cbd3041d28ad822d8a7` at
  `src/transformers/models/qwen3_vl/processing_qwen3_vl.py:replace_image_token`
  confirms that only an image part with a visual grid yields visual positions.
  Paths provide a way to request the image again through a read tool.
- llama.cpp `1a064ab0921238c1daa397d6f4a900ef33884de2`
  (`tools/mtmd/clip.cpp`, `tools/mtmd/models/qwen3vl.cpp`) projects supplied
  media. Strata `1735d6471df29b42c26170efaac1f1446a58640f`
  (`tools/vision/strata_vision.cpp`) reads those image chunks and projected
  token counts. Neither selects Agent history attachments by score. The
  renderer and kernel behavior from the earlier audit remains applicable.
- Local reports `docs/architecture/history-compaction-clean-review-20261016.md`
  and `docs/architecture/compaction-budget-clean-review-20261016.md`
  require recoverable originals and admission on the complete request.
  Known workspace image paths can be reused. Other image attachments require
  a durable, readable PNG snapshot because temporary text manifests expire
  at session close. A failed export leaves the original span in place.
  The original archive also keeps pixels for the UI and explicit
  `read_tool_output` even when the working context contains only the path.


Follow-up verification:

- The original eight audit contracts still pass against the follow-up wheel.
  SDK regression coverage includes raw scores 1, 94, 95 and 100, a text-quota
  cutoff that lowers all reported text scores, file-only generation results,
  durable PNG fallback for in-memory images, and an unavailable path that
  leaves the original span in place. The non-live SDK suite passed 3,749 tests.
- Three Playwright cases exercise actual file tools, persisted history, and
  payload serialization on both Responses and Chat Completions. A directly
  uploaded blue image remains present. At 94 the red tool image is represented
  by its path, then returns after `read-file` or `read_tool_output`. At 95 its
  original pixels are included through the first continuation and after
  reload. The file and cache reread cases run under continued automatic
  compaction pressure and verify that the reopened attachment reaches the
  next inference before it can become a path again.
- The live tests fixed the score at 94 or 95 and let Qwen3.8-27B on the RTX
  3090 perform the actual inference. The model identified both red and blue
  from the tool image for each score on each API. At 94 the test explicitly
  reopened the supplied path first. At 95 the model received the compacted
  companion directly. The independent live oversized-history gate also
  passed on the same server.
- The complete non-live Agent suite passed 1,387 tests against the rebuilt
  wheel. The follow-up also rechecked the two storage costs on that wheel.
  The 32-turn fixture still contained 193 copies of the first tool argument,
  and the external-output fixture still read 102,018 bytes before scoring.

## Responsibility review before integration

- Manual and managed discovery build the same Agent metadata through separate
  calls. A fresh manual response with no capacity can leave an earlier
  capacity attached to the same endpoint/model. Put replacement and validation
  behind the configuration owner and keep capacity, visual limits and the
  model owner consistent for both discovery paths.
- The Agent runner currently hashes the provider identity and reconstructs a
  provider request to validate saved usage. Let the tracker own both details,
  including the profile scope, and give the compaction policy the same source
  of request budgets as the send guard. An existing cached tool-output record
  can contain richer data than the transcript used by history restoration.
- Image compaction currently performs filesystem access while deciding how to
  represent an output. The workspace should own file validation, publication
  and path normalization. The projection should own score decisions and
  serialized image references.
- Outside the Agent, the Gemma oracle removes every module's private
  `_forward_hooks` before its padded pass. PyTorch's local
  `torch/nn/modules/module.py:register_forward_hook` and
  `torch/utils/hooks.py:RemovableHandle.remove` provide public ownership handles.
  Use only the handles registered by the oracle. The frozen Transformers
  revision `914f7f89142e33e77833254d9c9b90c3cef7303b` and the model operations
  remain the same.

The integrated build passed the eight audit contracts, 1,389 Agent tests
including Playwright, 3,749 SDK tests and 31 managed-Core tests. The repository
`make -j4 test CUDA_ARCH=sm_86` target passed, including C server, tool replay,
long-context and tensor equivalence checks. Optional cases used the project's
existing availability gates, including the RDMA test without verbs headers.
The Gemma CPU oracle produced the same 59 files byte for byte for two cases.
A public-hook probe confirmed that the capture removes its own handlers and
keeps an unrelated hook registered after an exception.
The five independent live Qwen3.8-27B vision-compaction and context-budget
checks also passed against the final wheel.
