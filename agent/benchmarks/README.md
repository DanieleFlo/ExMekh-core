# History compaction benchmark

This benchmark runs the SDK compactor against a live DS4 Responses endpoint.
It measures selection, summaries and the inference that resumes the
conversation. Use a dedicated server because the reporting script matches
native timing records to requests in order.

## Corpora

- `history_compaction_cases.json` contains 24 controlled scenarios with exact
  IDs, changed instructions, operational errors, language handling and absent
  information.
- `history_compaction_recorded_cases.json` replays excerpts of 20 actual
  reports checked into DS4. The file names and sections identify their sources.
- `conversations/recorded/` contains five excerpts from distinct saved Agent
  chats covering file edits, web output, software organization, math and image
  generation. The fixture retains selected user messages, assistant replies,
  tool results and one resized generated image. It excludes full chat records,
  private uploaded files, account data, internal reasoning and machine paths.
- `conversations/multilingual/` contains ten authored conversations in
  English, French, German, Spanish, Portuguese and Japanese, including four
  with simple visual evidence. The test image content is independent of its
  file name and the text surrounding it.

For tool images, the harness allows a second inference if the first response
explicitly requests a path that appeared in the compacted output.
It opens that path using the SDK's real `read_file` implementation, then
passes the resulting image attachment and records the recovery separately.
The conversation suite checks the complete answer against a short list of
accepted values. The earlier corpora check for the expected value at word
boundaries. An incomplete provider response is recorded as a failed case.

## Paired run

Create a temporary baseline directory and extract the original SDK wheel there.
With the compiled `ds4-server` and model paths below, start one server for each
variant with a fresh KV directory. Start the second server once the first has
exited. The example uses the conversation suite's 256-token generation cap.
Use 128 for the controlled scenarios and report excerpts.

~~~sh
BASE=$(mktemp -d)
git show 955008c0a37614dd1ddf10f1066a579fe771ac9c:agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl > "$BASE/baseline.whl"
python3 -m zipfile -e "$BASE/baseline.whl" "$BASE/baseline"
python3 -m zipfile -e agent/wheels/exmekh_lib-0.1.0-py3-none-any.whl "$BASE/candidate"

# Set VARIANT to baseline, then candidate for the second run.
DS4_QWEN4_IMAGE_MAX_TOKENS=128 ./ds4-server --cuda \
  -m gguf/Qwen3.8-27B-UD-Q4_K_S.gguf --vision gguf/mmproj-Qwen3.8-27B-F16.gguf \
  --ctx 4096 --tokens 256 --host 127.0.0.1 --port 18482 \
  --kv-disk-dir "$BASE/$VARIANT-kv" > "$BASE/$VARIANT.log" 2>&1
~~~

From the same directory with the Agent dependencies available, use this
command for each running server. Add `--reverse` for the candidate run.
`--repeats` alternates iteration order and uses the same case IDs in both
variants. The first warm-up is excluded.

~~~sh
PYTHONPATH="$BASE/$VARIANT:agent/src" agent/.venv/bin/python \
  agent/benchmarks/history_compaction.py --url http://127.0.0.1:18482/v1 \
  --cases agent/benchmarks/conversations --output "$BASE/$VARIANT.jsonl"

python3 agent/benchmarks/history_compaction_report.py \
  --baseline "$BASE/baseline.jsonl" "$BASE/baseline.log" \
  --candidate "$BASE/candidate.jsonl" "$BASE/candidate.log"
~~~

The report separates native prefill and decode measurements from HTTP wall
time. Image decoding, file recovery and checkpoint overhead contribute to
end-to-end time. Measured results and limits are in
[the performance report](../../docs/performance/history-compaction-decisions-20261202.md).

## Primary long-context run and judgment

Use server flags `--ctx 24576 --tokens 256` for both runs. Replace the
`--cases` argument in the earlier command with these arguments.

~~~sh
--long-manifest agent/benchmarks/history_compaction_long_cases.json \
  --minimum-history-tokens 15000 --capacity 24576
~~~

The manifest freezes 20 cases and separates the actual saved-chat excerpts
from the authored conversations. The harness extends each with measured
historical tool outputs and puts the relevant portion in one of three
positions. The before-token count and input fingerprint allow paired
validation. For every run, check the native logs to confirm the selection
request was also long and that generation completed. Fixtures use a fixed header timestamp by default. Pass `--input-timestamps` with an explicit
case-to-message timestamp mapping when replaying an existing historical run.

After the two CUDA runs, start Qwen3.6-27B in a llama.cpp server on
localhost with thinking disabled and a 4,096-token context. Pass its model
ID as returned by the models endpoint. The judge sees a
short source excerpt, expected facts and two anonymous outputs in both
orders. The report keeps the rubric, objective fact checks, context reduction
and elapsed time as separately inspectable components. See the performance
report for weights and interpretation.

~~~sh
PYTHONPATH="$BASE/candidate:agent/src" agent/.venv/bin/python \
  agent/benchmarks/history_compaction_judge.py --url http://127.0.0.1:18483/v1 \
  --model "$JUDGE_MODEL" --api chat_completions \
  --long-manifest agent/benchmarks/history_compaction_long_cases.json \
  --baseline "$BASE/baseline.jsonl" "$BASE/baseline.log" \
  --candidate "$BASE/candidate.jsonl" "$BASE/candidate.log" \
  --output "$BASE/judgments.jsonl"
~~~

Pass `--judgments "$BASE/judgments.jsonl"` to the reporting command to
combine the blinded grades with the per-case native timings.
