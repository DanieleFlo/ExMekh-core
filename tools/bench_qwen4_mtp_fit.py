#!/usr/bin/env python3
"""Collect Q4FIT1 records with a running Mamba SSD-L GPU worker on Linux."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from bench_qwen4_http import measure_step, stop, wait_ready
from bench_qwen4_mamba_live import run_task, evict_and_measure, server_observations


TRAIN = [
    ("code", "Write a Python module that reconciles quantities from two CSV files. Include argument parsing, integer validation, clear errors and separate functions. Only return code."),
    ("plain", "Scrivi in italiano una nota per il prossimo turno in un magazzino. Descrivi il conteggio, gli scarti e le verifiche di fine turno con esempi concreti."),
    ("code2", "Implement a parsing function in Rust for a list of dates and per-day quantities. Use Result and include a unit test. Output only code."),
    ("plain2", "Prepara una guida in italiano per organizzare un laboratorio di lettura per adulti. Includi esempi di orari e di attivita."),
    ("code3", "Write SQL DDL and a transaction that debits one account and credits another, then report the balances. Include example records."),
    ("plain3", "Explain in simple English the differences between a tram and an electric bus for a city planning committee. Provide concrete examples."),
]
TEST = [
    ("code", "Write a Python function that merges two sorted sequences of dated events without changing their order on ties. Use typing, generators and a few small tests. Return code only."),
    ("plain", "Spiega in italiano a chi organizza una mostra come gestire le prenotazioni di gruppo, gli annullamenti e la lista di attesa. Includi un esempio numerico."),
]


def signature(requests):
    payload = [(r["text"], r["finish_reason"], r["usage"]["completion_tokens"],
                [(c["name"], c["arguments"]) for c in r["tool_calls"]]) for r in requests]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def measure(args, name, profile, requests):
    dest = args.output / name
    dest.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(args.server.resolve()), "-m", str(args.shard[0]), "--cuda", "--ctx", "8192",
               "--prefill-chunk", "256", "--no-mtp" if name == "A" else "--qwen4-35b-mtp-experimental",
               "--host", "127.0.0.1", "--port", str(port)]
    cold = evict_and_measure(args.shard)
    base = f"http://127.0.0.1:{port}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("DS4_")}
    env.update(profile, DS4_LOCK_FILE=str(dest/"lock"))
    start = time.monotonic()
    path = dest / "server.log"
    with path.open("w") as stream:
        server = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            model = wait_ready(server, base, path)
            ready = time.monotonic()-start
            rs = [measure_step(base, model, server.pid, req, ready) for req in requests]
            scenario = "inventory" if args.fit is None else "edit"
            task = run_task(base, model, dest/scenario, 35, server.pid, scenario, 12, 128, 180)
        finally:
            stop(server)
    digest = signature(rs+task["requests"])
    data = dict(cold=cold, command=command, startup=ready, requests=rs, task=task,
                signature=digest, observations=server_observations(path))
    (dest/"record.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    raw = path.read_text(errors="replace")
    if not task["success"]:
        raise RuntimeError(f"Unsuccessful tool task in {name}")
    if name != "A" and ("worker-unavailable" in raw or "policy=mamba-gpu" not in raw):
        raise RuntimeError(f"Missing GPU prediction in {name}")
    if profile.get("DS4_QWEN4_MTP_PREFIX_TRACE") == "1" and not all(
            f"MTP prefix tool={x}" in raw for x in (0, 1)):
        raise RuntimeError(f"Missing adaptive trace in {name}")
    if name == "A" and args.fit is None and "MTP target pos=" not in raw:
        raise RuntimeError("Missing target-only trace")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--shard", required=True, type=Path, action="append",
                        help="All model shards in order. Evicts Linux file pages before each run.")
    parser.add_argument("--env", type=Path, required=True, help="Common DS4_* JSON, no Mamba flags")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=Path, help="Switch from collection to held-out tests")
    parser.add_argument("--reference-fit", type=Path, help="Compare A, a prior profile and the new profile")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--no-prefix-trace", action="store_true",
                        help="Measure the fitted controllers without per-cycle trace output")
    args = parser.parse_args()
    if not args.socket.is_socket() or not args.pack.is_file():
        parser.error("Start the Mamba GPU worker and provide a valid pack")
    env = json.loads(args.env.read_text())
    if not all(k.startswith("DS4_") and isinstance(v, str)
               and ("MAMBA_" not in k or k == "DS4_QWEN4_MAMBA_REUSE_STATS")
               and "MTP_PREFIX" not in k for k, v in env.items()):
        parser.error("Invalid common environment")
    env.update(DS4_QWEN4_TOOL_FRONTIER="1", DS4_QWEN4_STAGE_DEDUP="1",
               DS4_QWEN4_MTP_DEPTH="2", DS4_QWEN4_MTP_DRAFT_ROWS="0")
    train = args.fit is None
    prompts = TRAIN if train else TEST
    requests = [dict(phase=phase, payload=dict(temperature=0, seed=35, max_tokens=80 if train else 96,
                                               messages=[dict(role="user", content=content)]))
                for phase, content in prompts]
    names = ["A", "collect1", "collect2", "collect0"] if train else ["A", "C", "fit", "tail"]
    if train and args.no_prefix_trace:
        parser.error("Training requires per-cycle traces")
    if args.reference_fit:
        if train:
            parser.error("--reference-fit requires --fit")
        names = ["A", "reference", "fit"]
    profiles = {}
    for name in names:
        profile = env.copy()
        if name != "A":
            profile.update(DS4_QWEN4_MAMBA_REUSE="1", DS4_QWEN4_MAMBA_DECODE_STRIDE="8",
                           DS4_QWEN4_MAMBA_PACK=str(args.pack), DS4_QWEN4_MAMBA_GPU_SOCKET=str(args.socket))
        elif train:
            profile.update(DS4_QWEN4_TARGET_TRACE="1")
        if name not in ("A", "C"):
            profile.update(DS4_QWEN4_MTP_DEPTH="0", DS4_QWEN4_MTP_PREFIX="fit" if name == "reference" else name,
                           DS4_QWEN4_MTP_PREFIX_TRACE="0" if args.no_prefix_trace else "1")
            if not train:
                fitted = args.reference_fit if name == "reference" else args.fit
                profile.update(DS4_QWEN4_MTP_FIT_PATH=str(fitted.resolve()))
        profiles[name] = profile
    args.output.mkdir(mode=0o700)
    setup = dict(profiles=profiles, requests=requests, binary=hashlib.sha256(args.server.read_bytes()).hexdigest(),
                 fit=None if train else hashlib.sha256(args.fit.read_bytes()).hexdigest(),
                 reference_fit=(hashlib.sha256(args.reference_fit.read_bytes()).hexdigest()
                                if args.reference_fit else None))
    (args.output/"setup.json").write_text(json.dumps(setup, indent=2))
    reference = None
    for name in reversed(names) if args.reverse else names:
        digest = measure(args, name, profiles[name], requests)
        print(name, digest, flush=True)
        if reference is not None and digest != reference:
            raise RuntimeError(f"Generation mismatch in {name}")
        reference = digest


if __name__ == "__main__":
    main()
