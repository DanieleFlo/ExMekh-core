"""Paired cold-session qualification for the standard Qwen4 hybrid CUDA profile."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

from bench_qwen4_mamba_admission import PROMPTS

FRONTIERS = {"code": 53, "ita": 47}
PROFILE = Path("config/qwen4-35b-cuda-standard.env")
REFERENCE = Path("docs/performance/qwen4-35b/mamba-decode-f90b76ae/matrix.csv")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def profile(pack, enabled):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS4_")}
    for line in PROFILE.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            key, value = line.split("=", 1)
            env[key] = value
    env.update(DS4_CUDA_QWEN4_CACHE_STATS="1", DS4_QWEN4_MAMBA_REUSE_STATS="1")
    if enabled:
        env.update(
            DS4_QWEN4_MAMBA_PACK=str(pack),
            DS4_QWEN4_MAMBA_CPU_REUSE="1",
            DS4_QWEN4_MAMBA_DECODE_STRIDE="8",
            DS4_QWEN4_MAMBA_DECODE_BLOCKS="2",
            DS4_QWEN4_MAMBA_PROMOTIONS_PER_WINDOW="1",
            DS4_QWEN4_MAMBA_AHEAD="0",
        )
    return env


def cli_digest(log, frontier):
    # Text can contain a Python docstring. Its third quote followed by a
    # newline is not the closing quote printed by ds4-bench.
    header = f'ds4-bench: gen[ctx={frontier}] decoded text: "'
    _, found, tail = log.partition(header)
    text, end, _ = tail.partition('"\nds4: ')
    if not found or not end:
        raise RuntimeError("Missing complete generated text in ds4-bench log")
    return digest((text + "\n").encode())


def check_run(log, mode, mtp):
    if ("speculative decoding enabled" in log) != bool(mtp):
        raise RuntimeError("Speculative decode activation mismatch")
    predictions = re.findall(
        r"Mamba decode .*predict_ms=([\d.]+).*policy=mamba-cpu .*ready_layer=(\d+)", log
    )
    if bool(predictions) != (mode == "short") or "Mamba prefill start=" in log:
        raise RuntimeError("Worker activation or phase mismatch")
    if mode == "short":
        if "policy=evaluated " not in log or " anticipated=0" not in log:
            raise RuntimeError("Invalid demand policy")
        if not re.search(r"\bfirst_hits=[1-9]", log):
            raise RuntimeError("No useful promotion")
    elif "Mamba decode " in log or "Qwen reuse policy=" in log:
        raise RuntimeError("Forecast active in baseline")
    return predictions


def acceptance(log, mtp):
    result = re.search(r"(\d+) verify cycles, (\d+) drafts accepted", log)
    if bool(result) != bool(mtp):
        raise RuntimeError("Missing or unexpected NextN counters")
    return result.groups() if result else ("", "")


def run(args, case, mtp, rep, mode):
    frontier = str(FRONTIERS[case])
    tag = f"{case}-{mtp}-{rep}-{mode}"
    prompt = args.out / (case + ".txt")
    prompt.write_text(PROMPTS[case])
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        cmd = [
            "./ds4-bench",
            "--cuda",
            "-m",
            str(args.model),
            "--chat-prompt-file",
            str(prompt),
            # Match ds4_cli.c exactly. ds4-bench otherwise adds a trailing period.
            "--system",
            "You are a helpful assistant",
            "--show-output",
            "--ctx-start",
            frontier,
            "--ctx-max",
            frontier,
            "--ctx-alloc",
            "65536",
            "--prefill-chunk",
            "2048",
            "--gen-tokens",
            "96",
            "--csv",
            f"{tmp}/run.csv",
            "--dump-frontier-logits-dir",
            tmp,
        ]
        if mtp:
            cmd.append("--qwen4-35b-mtp-experimental")
        start = time.monotonic()
        proc = subprocess.run(
            cmd,
            env=profile(args.pack, mode == "short"),
            check=False,
            capture_output=True,
            timeout=220,
        )
        elapsed = time.monotonic() - start
        log = proc.stderr.decode(errors="replace")
        (args.out / (tag + ".log")).write_text(log)
        proc.check_returncode()
        with open(f"{tmp}/run.csv") as f:
            (row,) = csv.DictReader(f)
        path = Path(tmp) / f"frontier_{int(frontier):06d}"
        initial = path.with_suffix(".logits.json").read_bytes()
        final = path.with_suffix(".decode.json").read_bytes()
        tokens = json.loads(final)["generated_tokens"]
        if len(tokens) != 96 or int(row["gen_tokens"]) != 96:
            raise RuntimeError(f"{tag}: unexpected length")
        predictions = check_run(log, mode, mtp)
        cycles, accepted = acceptance(log, mtp)

        def counter(key):
            values = re.findall(r"\b" + key + r"=(\d+\.?\d*)", log)
            return values[-1] if values else "0"

        traffic = re.search(r"reuse traffic .*decode=(\d+)/\d+ mtp=(\d+)/\d+", log)
        if not traffic:
            raise RuntimeError(f"{tag}: missing traffic counters")
        times = [float(t) for t, _ in predictions]
        layers = [int(l) for _, l in predictions]
        prefill_s = int(frontier) / float(row["prefill_tps"])
        decode_s = 96 / float(row["gen_tps"])
        return dict(
            case=case,
            mtp=mtp,
            rep=rep,
            policy=mode,
            **row,
            prefill_s=round(prefill_s, 6),
            decode_s=round(decode_s, 6),
            ms_per_token=round(1000 / float(row["gen_tps"]), 4),
            tt_first_step_ms=round(1000 * prefill_s + float(row["gen_first_ms"]), 3),
            inference_s=round(prefill_s + decode_s, 5),
            process_s=round(elapsed, 4),
            forecasts=len(times),
            predict_ms=median(times) if times else "",
            ready_layer=median(layers) if layers else "",
            cpu_pairs=counter("CPU_pairs"),
            cpu_wait_ms=counter("CPU_wait_ms"),
            first_hits=counter("first_hits"),
            promotions=counter("promotions"),
            h2d_bytes=sum(map(int, traffic.groups())),
            prompt_sha=digest(initial),
            decode_sha=digest(final),
            tokens_sha=digest(json.dumps(tokens).encode()),
            cli_sha=cli_digest(log, frontier),
            cycles=cycles,
            accepted=accepted,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    with REFERENCE.open() as f:
        expected = {r["case"]: r["sha256"] for r in csv.DictReader(f)}
    args.out.mkdir(parents=True, exist_ok=False)
    reference = {}
    with (args.out / "runs.csv").open("x") as f:
        writer = None
        for rep in range(args.repeats + 1):
            for case, mtp in [("code", 0), ("ita", 0), ("code", 1), ("ita", 1)]:
                order = ("short", "off") if rep % 2 else ("off", "short")
                for mode in order:
                    row = run(args, case, mtp, rep, mode)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(
                        case,
                        mtp,
                        rep,
                        mode,
                        row["gen_tps"],
                        row["inference_s"],
                        flush=True,
                    )
                    if row["cli_sha"] != expected[case]:
                        raise RuntimeError(
                            f"CLI output mismatch for {case} {mtp} {rep} {mode}"
                        )
                    hashes = tuple(
                        row[k]
                        for k in (
                            "prompt_sha",
                            "decode_sha",
                            "tokens_sha",
                            "cycles",
                            "accepted",
                        )
                    )
                    if reference.setdefault((case, mtp), hashes) != hashes:
                        raise RuntimeError(
                            f"Parity failure for {case} {mtp} {rep} {mode}"
                        )


if __name__ == "__main__":
    main()
