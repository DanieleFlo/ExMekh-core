"""Run from the ds4 root with the chosen CUDA profile already exported."""

import csv
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path

PROMPTS = {
    "code": "Write a Python module implementing an LRU cache with expiry times, a thread-safe variant and at least 5 detailed tests. Return a single python file.",
    "ita": "Spiega in italiano come funziona la memoria virtuale, con un esempio di page fault e una descrizione del ruolo del sistema operativo.",
}


TRAFFIC = [
    "decode_h2d",
    "decode_reload",
    "mtp_h2d",
    "mtp_reload",
    "published",
    "route_mismatches",
]


def traffic(log, policy):
    transfers = re.search(r"reuse traffic .*decode=(\d+)/(\d+) mtp=(\d+)/(\d+)", log)
    published = re.search(r"background promotions=(\d+)", log)
    routes = re.search(r"Mamba routes .*mismatches=(\d+)", log)
    if not transfers or (policy != "off" and (not routes or not published)):
        raise RuntimeError("incomplete cache statistics")
    if routes and int(routes[1]):
        raise RuntimeError("route mismatch")
    return [
        *transfers.groups(),
        published[1] if published else "0",
        routes[1] if routes else "",
    ]


def run(folder, pack, case, mtp, policy, repetition):
    env = dict(
        os.environ,
        DS4_CLI_FORCE_SESSION="1",
        DS4_CUDA_QWEN4_CACHE_STATS="1",
        DS4_QWEN4_MAMBA_REUSE_STATS="1",
        DS4_QWEN4_STAGE_DEDUP="1",
    )
    if policy != "off":
        env.update(
            DS4_QWEN4_MAMBA_CPU_REUSE="1",
            DS4_QWEN4_MAMBA_PACK=str(pack),
            DS4_QWEN4_MAMBA_DECODE_STRIDE="8",
            DS4_QWEN4_MAMBA_PROMOTIONS_PER_WINDOW="4",
            DS4_QWEN4_MAMBA_DIRECT=str(int(policy == "direct")),
        )
    else:
        env.pop("DS4_QWEN4_MAMBA_PACK", None)
    args = [
        "./ds4",
        "--cuda",
        "-m",
        env["DS4_TEST_MODEL"],
        "--ctx",
        "65536",
        "--prefill-chunk",
        "2048",
        "--temp",
        "0",
        "--seed",
        "919279",
        "--nothink",
        "-n",
        "96",
        "-p",
        PROMPTS[case],
        "--qwen4-35b-mtp-experimental" if mtp else "--no-mtp",
    ]
    started = time.monotonic()
    proc = subprocess.run(args, env=env, capture_output=True, check=False, timeout=220)
    elapsed = time.monotonic() - started
    log = proc.stderr.decode(errors="replace")
    (folder / f"{case}-{mtp}-{policy}-{repetition}.log").write_text(log)
    proc.check_returncode()

    def value(key):
        items = re.findall(r"\b" + key + r"=(\d+\.?\d*)", log)
        return items[-1] if items else ""

    if policy != "off" and (
        f"policy={policy} " not in log or int(value("first_hits") or 0) <= 0
    ):
        raise RuntimeError(f"No Mamba promotion evidence for {case} {mtp} {policy}")
    rates = re.search(r"prefill: (.*?) t/s, generation: (.*?) t/s", log)
    accepted = re.search(r"(\d+) verify cycles, (\d+) drafts accepted", log)
    if not rates or (mtp and not accepted):
        raise RuntimeError("incomplete generation statistics")
    return [
        case,
        repetition,
        mtp,
        policy,
        *rates.groups(),
        round(elapsed, 3),
        *(accepted.groups() if accepted else ("", "")),
        *(value(key) for key in FIELDS),
        round(sum(map(float, re.findall(r"predict_ms=([\d.]+)", log))), 3),
        *traffic(log, policy),
        hashlib.sha256(proc.stdout).hexdigest(),
    ]


FIELDS = [
    "evaluated",
    "promotions",
    "filtered",
    "first_hits",
    "cancelled",
    "GPU_hit_pairs",
    "CPU_pairs",
    "PCIe_pairs",
    "CPU_H2D_bytes",
    "CPU_wait_ms",
]


def main():
    if len(sys.argv) != 4 or int(sys.argv[3]) < 1:
        raise SystemExit(
            "usage: bench_qwen4_mamba_admission.py OUTDIR MAMBA_PACK REPEATS"
        )
    folder, pack = map(Path, sys.argv[1:3])
    if not pack.is_file():
        raise FileNotFoundError(pack)
    folder.mkdir(exist_ok=True, parents=True)
    arms = [
        (mtp, policy) for mtp in (0, 1) for policy in ("off", "evaluated", "direct")
    ]
    with (folder / "matrix.csv").open("x") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "rep",
                "mtp",
                "policy",
                "prefill_tps",
                "decode_tps",
                "seconds",
                "cycles",
                "accepted",
                *FIELDS,
                "predict_ms",
                *TRAFFIC,
                "sha256",
            ]
        )
        for case in PROMPTS:
            for rep in range(int(sys.argv[3])):
                for mtp, policy in arms[::-1] if rep % 2 else arms:
                    row = run(folder, pack, case, mtp, policy, rep)
                    writer.writerow(row)
                    output.flush()
                    print(*row[:-1], flush=True)
                    if rep == 0 and not mtp and policy == "off":
                        expected = row[-1]
                    if row[-1] != expected:
                        raise RuntimeError("target mismatch")


if __name__ == "__main__":
    main()
