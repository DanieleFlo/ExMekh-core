"""Reproduce the prefix comparison from the repository root, CUDA profile exported."""

import csv
import hashlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def main():
    directory = Path(sys.argv[1])
    cases = {
        "code": "Write a Python module implementing an LRU cache with expiry times, a thread-safe variant and at least 5 detailed tests. Return a single python file.",
        "han": "请用中文详细解释为什么天空是蓝色的，以及日落时的颜色变化。",
        "sparse": None,
    }
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "prompt.csv").open("x") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "mode",
                "prefill_tps",
                "decode_tps",
                "seconds",
                "cycles",
                "accepted",
                "sha256",
            ]
        )
        for case, prompt in cases.items():
            modes = ["target", "cold", "projected", "adaptive"]
            if case == "han":
                modes[1:] = modes[:0:-1]
            for mode in modes:
                env = dict(
                    os.environ,
                    DS4_CLI_FORCE_SESSION="1",
                    DS4_QWEN4_MTP_PREFILL=str(int(mode in ("projected", "adaptive"))),
                    DS4_QWEN4_MTP_ADAPTIVE_VOCAB=str(int(mode == "adaptive")),
                )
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
                    "96" if prompt else "32",
                    "--no-mtp" if mode == "target" else "--qwen4-35b-mtp-experimental",
                ]
                args += ["-p", prompt] if prompt else ["--prompt-file", sys.argv[2]]
                started = time.monotonic()
                proc = subprocess.run(
                    args, env=env, capture_output=True, check=False, timeout=220
                )
                elapsed = time.monotonic() - started
                log = proc.stderr.decode(errors="replace")
                (directory / f"{case}-{mode}.log").write_text(log)
                proc.check_returncode()
                rates = re.search(r"prefill: (.*?) t/s, generation: (.*?) t/s", log)
                accepted = re.search(r"(\d+) verify cycles, (\d+) drafts accepted", log)
                if not rates or (mode != "target" and not accepted):
                    raise RuntimeError(f"Missing generation stats for {case} {mode}")
                digest = hashlib.sha256(proc.stdout).hexdigest()
                row = [
                    case,
                    mode,
                    *rates.groups(),
                    round(elapsed, 3),
                    *(accepted.groups() if accepted else ("", "")),
                    digest,
                ]
                writer.writerow(row)
                output.flush()
                print(*row, flush=True)
                if mode == "target":
                    expected = digest
                if digest != expected:
                    raise RuntimeError(f"Output mismatch for {case} {mode}")


if __name__ == "__main__":
    main()
