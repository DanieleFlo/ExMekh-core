"""Pair benchmark JSONL results and isolated DS4 server timing logs."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles

PROMPT_DONE = re.compile(r"RESPPROTO prompt done ([\d.]+)s")
DECODE_DONE = re.compile(r"gen=(\d+) RESPPROTO decoding .* ([\d.]+)s")
FINISHED = re.compile(r"gen=(\d+) RESPPROTO finish=(\w+) ([\d.]+)s")


def native_timings(path):
    timings = []
    prefill = None
    decoded = {}
    for line in path.read_text().splitlines():
        if match := PROMPT_DONE.search(line):
            prefill = float(match[1])
            decoded.clear()
        if match := DECODE_DONE.search(line):
            decoded[int(match[1])] = float(match[2])
        if match := FINISHED.search(line):
            assert prefill is not None, line
            timings.append(
                {
                    "native_prefill_seconds": prefill,
                    "native_decode_seconds": decoded.get(
                        int(match[1]), max(0.0, float(match[3]) - prefill)
                    ),
                    "native_finish": match[2],
                }
            )
            prefill = None
    return timings


def read_run(rows_path, log_path):
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    calls = [call for row in rows for call in row["calls"]]
    timings = native_timings(log_path)
    warmup_calls = len(timings) - len(calls)
    if not 1 <= warmup_calls <= 12:
        raise ValueError(
            f"{rows_path}: unmatched warmup and timed calls ({warmup_calls})"
        )
    for call, timing in zip(calls, timings[warmup_calls:], strict=True):
        call.update(timing)
    return rows


def distribution(values):
    if not values:
        return None
    ordered = list(values)
    return {
        "p50": round(median(ordered), 4),
        "p95": round(quantiles(ordered, n=20, method="inclusive")[18], 4)
        if len(ordered) > 1
        else round(ordered[0], 4),
    }


def summarize(rows):
    completed = [row for row in rows if "request_seconds" in row]
    by_stage = defaultdict(list)
    for row in rows:
        for call in row["calls"]:
            by_stage[call["stage"]].append(call)
    return {
        "cases": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "completed": len(completed),
        "end_to_end_seconds": distribution(
            [row["request_seconds"] for row in completed]
        ),
        "compaction_seconds": distribution(
            [row["compaction_seconds"] for row in completed]
        ),
        "context_tokens_before": sum(row["input_tokens_before"] for row in completed),
        "context_tokens_after": sum(row["input_tokens_after"] for row in completed),
        "stages": {
            name: {
                "calls": len(calls),
                "seconds": distribution([call["seconds"] for call in calls]),
                "prefill_tokens": sum(call["prefill_tokens"] or 0 for call in calls),
                "decode_tokens": sum(call["decode_tokens"] or 0 for call in calls),
                **{
                    field: distribution([call[field] for call in calls])
                    for field in ("native_prefill_seconds", "native_decode_seconds")
                },
            }
            for name, calls in sorted(by_stage.items())
        },
    }


def paired_latency(pairs):
    complete = [
        pair
        for pair in pairs
        if all("request_seconds" in pair[side] for side in ("baseline", "candidate"))
    ]
    differences = [
        pair["candidate"]["request_seconds"] - pair["baseline"]["request_seconds"]
        for pair in complete
    ]
    return {
        "completed_pairs": len(complete),
        "candidate_faster": sum(delta < 0 for delta in differences),
        "median_candidate_minus_baseline_seconds": round(median(differences), 4)
        if differences
        else None,
    }


def sample_key(row):
    return row["id"], row.get("sample")


def index_samples(rows, label):
    indexed = {}
    for row in rows:
        key = sample_key(row)
        if key in indexed:
            raise ValueError(f"{label} contains duplicate sample {key!r}")
        indexed[key] = row
    return indexed


def match_samples(baseline, candidate, label):
    if baseline.keys() != candidate.keys():
        missing = sorted(baseline.keys() - candidate.keys(), key=repr)
        extra = sorted(candidate.keys() - baseline.keys(), key=repr)
        raise ValueError(
            f"{label} sample mismatch. Missing {missing!r}, extra {extra!r}"
        )


def pair_runs(baseline, candidate):
    before = index_samples(baseline, "Baseline")
    after = index_samples(candidate, "Candidate")
    match_samples(before, after, "Candidate")
    pairs = []
    for key, original in before.items():
        updated = after[key]
        if (
            "input_fingerprint" in original
            and "input_fingerprint" in updated
            and original["input_fingerprint"] != updated["input_fingerprint"]
        ):
            raise ValueError(f"Different input fingerprints for sample {key!r}")
        pairs.append({"id": key[0], "baseline": original, "candidate": updated})
    return pairs


def attach_judgments(pairs, path):
    judgments = index_samples(
        (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()),
        "Judgments",
    )
    by_key = {sample_key(pair["baseline"]): pair for pair in pairs}
    match_samples(by_key, judgments, "Judgments")
    for key, pair in by_key.items():
        pair["judgment"] = judgments[key]
    return {
        side: {
            **{
                component: round(
                    mean(pair["judgment"][side][component] for pair in pairs), 2
                )
                for component in (
                    "quality",
                    "composite",
                    "objective_fact_check",
                    "context_reduction",
                    "relative_speed",
                )
            },
            "judge_order_disagreements": sum(
                any(
                    grades[0][field] != grades[1][field]
                    for field in ("correctness", "grounding", "instructions")
                )
                for pair in pairs
                if (grades := pair["judgment"][side]["judge"])
            ),
        }
        for side in ("baseline", "candidate")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", nargs=2, type=Path, required=True, metavar=("JSONL", "SERVER_LOG")
    )
    parser.add_argument(
        "--candidate",
        nargs=2,
        type=Path,
        required=True,
        metavar=("JSONL", "SERVER_LOG"),
    )
    parser.add_argument("--judgments", type=Path)
    args = parser.parse_args()
    baseline, candidate = read_run(*args.baseline), read_run(*args.candidate)
    pairs = pair_runs(baseline, candidate)
    result = {
        "baseline": summarize(baseline),
        "candidate": summarize(candidate),
        "paired_latency": paired_latency(pairs),
        "pairs": pairs,
    }
    if args.judgments:
        result["judgments"] = attach_judgments(pairs, args.judgments)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
