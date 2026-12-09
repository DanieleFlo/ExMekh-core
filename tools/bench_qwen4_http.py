#!/usr/bin/env python3
"""Compare two local Qwen4 servers on alternating cold/warm HTTP runs."""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import median

REQUEST_PHASES = ("cold_process", "warm_weights")


def wait_ready(process, base):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited with status {process.returncode}")
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=1) as response:
                return json.load(response)["data"][0]["id"]
        except OSError:
            time.sleep(0.25)
    raise TimeoutError("Server startup timed out")


def completion(base, model, phase, prompt):
    payload = {
        "model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0, "max_tokens": 64, "seed": 1,
    }
    request = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    usage = None
    timings = None
    finish = None
    first = None
    start = time.monotonic()
    try:
        response = urllib.request.urlopen(request, timeout=300)
    except urllib.error.HTTPError as error:
        with error:
            body = error.read(2048).decode(errors="replace")
        raise RuntimeError(f"{phase}: HTTP {error.code}, {body}") from error
    with response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                continue
            event = json.loads(data)
            if event.get("usage"):
                usage = event["usage"]
            if event.get("timings"):
                timings = event["timings"]
            if event.get("choices"):
                choice = event["choices"][0]
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                if text := choice.get("delta", {}).get("content"):
                    if first is None:
                        first = time.monotonic()
                    chunks.append(text)
    end = time.monotonic()
    if first is None or usage is None or finish is None:
        raise RuntimeError(f"{phase} returned no complete text, token usage, or finish reason")
    generated = usage["completion_tokens"]
    decode_time = end - first
    decode_rate = (generated - 1) / decode_time if generated > 1 and decode_time > 0 else None
    return {
        "phase": phase, "ttft_seconds": first - start, "request_seconds": end - start,
        "tokens_after_first_per_second": decode_rate,
        "usage": usage, "server_timings": timings, "finish_reason": finish,
        "text": "".join(chunks),
    }


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def measure(engine, prompts, output):
    output.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [*engine["command"], "--host", "127.0.0.1", "--port", str(port)]
    base = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        **{key: value.replace("{run_dir}", str(output)) for key, value in engine.get("env", {}).items()},
    }
    telemetry = [
        "nvidia-smi", "--query-gpu=timestamp,temperature.gpu,clocks.sm,memory.used,power.draw,power.limit",
        "--format=csv", "-lms", "250",
    ]
    with (output / "server.log").open("w") as log, (output / "gpu.csv").open("w") as gpu:
        sensor = subprocess.Popen(telemetry, stdout=gpu, stderr=subprocess.STDOUT)
        try:
            started = time.monotonic()
            server = subprocess.Popen(command, env=env, stdout=log, stderr=log)
            try:
                model = wait_ready(server, base)
                startup = time.monotonic() - started
                requests = [completion(base, model, phase, prompt) for phase, prompt in prompts.items()]
            finally:
                stop(server)
        finally:
            stop(sensor)
    return {"command": command, "startup_seconds": startup, "requests": requests}


def summarize(runs):
    medians = {}
    for engine, samples in runs.items():
        if not samples:
            continue
        by_phase = {}
        for phase in REQUEST_PHASES:
            requests = [item for sample in samples for item in sample["requests"] if item["phase"] == phase]
            by_phase[phase] = {}
            for metric in ("ttft_seconds", "tokens_after_first_per_second", "request_seconds"):
                values = [item[metric] for item in requests if item[metric] is not None]
                by_phase[phase][metric] = median(values) if values else None
        medians[engine] = by_phase
    return medians


def workload_signature(request):
    usage = request["usage"]
    details = usage.get("prompt_tokens_details") or {}
    return (usage["prompt_tokens"], usage["completion_tokens"],
            details.get("cached_tokens", 0), request["finish_reason"])


def mismatched_phases(left, right):
    left_requests = {item["phase"]: item for item in left["requests"]}
    right_requests = {item["phase"]: item for item in right["requests"]}
    return [phase for phase in REQUEST_PHASES
            if workload_signature(left_requests[phase]) != workload_signature(right_requests[phase])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engines", type=Path, required=True,
        help="Two engine names mapped to command and optional env ({run_dir} isolates process state)",
    )
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--prompt-chars", type=int, default=6500)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    engines = json.loads(args.engines.read_text(encoding="utf-8"))
    if len(engines) != 2 or args.pairs < 1:
        parser.error("Provide two engines and at least one pair")
    prompt = args.prompt_file.read_text(encoding="utf-8")[:args.prompt_chars]
    instruction = "Continue the passage directly with at least 64 tokens and no commentary.\n\n"
    prompts = {
        "cold_process": "Chapter\n" + instruction + prompt,
        "warm_weights": "Volume\n" + instruction + prompt,
    }
    args.output = args.output.resolve()
    args.output.mkdir()
    runs = {name: [] for name in engines}
    workload_mismatches = []
    for pair in range(args.pairs):
        order = list(engines)
        if pair % 2:
            order.reverse()
        for name in order:
            print(f"Pair {pair + 1}, {name}", flush=True)
            result = measure(engines[name], prompts, args.output / f"{pair + 1:02d}-{name}")
            runs[name].append(result)
            if all(len(samples) == pair + 1 for samples in runs.values()):
                left, right = (samples[-1] for samples in runs.values())
                for phase in mismatched_phases(left, right):
                    workload_mismatches.append({"pair": pair + 1, "phase": phase})
                    print(f"Pair {pair + 1}, {phase}: different workload or finish reason",
                          file=sys.stderr)
            (args.output / "report.json").write_text(json.dumps({
                "runs": runs, "medians": summarize(runs), "workload_mismatches": workload_mismatches,
            }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
