#!/usr/bin/env python3
"""Compare two or three local Qwen4 servers on matched HTTP runs."""

import argparse
import hashlib
import itertools
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from perf_harness import (
    advertised_model_id, percentile, sha256, summary, verify_binary_identity, wait_for_server,
)

REQUEST_PHASES = ("cold_process", "warm_weights")
DEFAULT_REQUEST_TIMEOUT = 300


def wait_ready(process, base, log_path=None):
    return advertised_model_id(wait_for_server(base, process, log_path, timeout=300))


class _CompletionStream:
    def __init__(self, phase, start, *, keep_tool_ids=False):
        self._phase = phase
        self._keep_tool_ids = keep_tool_ids
        self._start = start
        self._chunks = []
        self._content_intervals_ms = []
        self._last_content = None
        self._tool_calls = {}
        self._usage = None
        self._timings = None
        self._finish = None
        self._first_content = None
        self._first_delta = None
        self._first_arguments = None
        self._first_complete_arguments = None

    def read(self, response, observe_line):
        for line in response:
            now = None
            if observe_line is not None and line.strip():
                now = time.monotonic()
                observe_line(line, now)
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            self._read_event(json.loads(data), now)

    def _read_event(self, event, now):
        if error := event.get("error"):
            raise RuntimeError(f"{self._phase}: stream error: {error}")
        if event.get("usage"):
            self._usage = event["usage"]
        if event.get("timings"):
            self._timings = event["timings"]
        if not event.get("choices"):
            return
        choice = event["choices"][0]
        if choice.get("finish_reason"):
            self._finish = choice["finish_reason"]
        delta = choice.get("delta")
        if not delta:
            return
        if now is None:
            now = time.monotonic()
        if self._first_delta is None:
            self._first_delta = now
        if text := delta.get("content"):
            if self._first_content is None:
                self._first_content = now
            if self._last_content is not None:
                self._content_intervals_ms.append((now - self._last_content) * 1000)
            self._last_content = now
            self._chunks.append(text)
        for part in delta.get("tool_calls") or []:
            call = self._tool_calls.setdefault(part["index"], {"name": "", "arguments": ""})
            if self._keep_tool_ids and part.get("id"):
                call["id"] = part["id"]
            function = part.get("function") or {}
            call["name"] += function.get("name") or ""
            if arguments := function.get("arguments"):
                if self._first_arguments is None:
                    self._first_arguments = now
                call["arguments"] += arguments
            if self._first_complete_arguments is None and call["name"] and call["arguments"]:
                try:
                    decoded = json.loads(call["arguments"])
                except json.JSONDecodeError:
                    continue
                if isinstance(decoded, dict):
                    self._first_complete_arguments = now

    def result(self, end):
        visible = [t for t in (self._first_content, self._first_arguments) if t is not None]
        if not visible or self._usage is None or self._finish is None:
            raise RuntimeError(
                f"{self._phase} returned no complete text or tool arguments, token usage, or finish reason"
            )
        first_output = min(visible)
        generated = self._usage["completion_tokens"]
        decode_time = end - first_output
        # A buffered tool delta can contain the entire argument payload.
        # Its arrival does not timestamp the first generated token.
        decode_rate = ((generated - 1) / decode_time
                       if not self._tool_calls and generated > 1 and decode_time > 0 else None)
        return {
            "phase": self._phase, "ttft_seconds": self._since_start(self._first_content),
            "first_arguments_seconds": self._since_start(self._first_arguments),
            "first_complete_arguments_seconds": self._since_start(self._first_complete_arguments),
            "first_output_seconds": first_output - self._start, "request_seconds": end - self._start,
            "first_delta_seconds": self._since_start(self._first_delta),
            "tokens_after_first_per_second": decode_rate,
            "content_intervals_ms": self._content_intervals_ms,
            "usage": self._usage, "server_timings": self._timings, "finish_reason": self._finish,
            "text": "".join(self._chunks),
            "tool_calls": [self._tool_calls[index] for index in sorted(self._tool_calls)],
        }

    def _since_start(self, timestamp):
        return timestamp - self._start if timestamp is not None else None


def completion(base, model, phase, prompt, *, overrides=None, observe_line=None,
               keep_tool_ids=False, timeout=DEFAULT_REQUEST_TIMEOUT):
    payload = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
        "temperature": 0, "max_tokens": 64, "seed": 1,
        **(overrides or {}),
    }
    payload["stream"] = True
    payload["stream_options"] = {**(payload.get("stream_options") or {}), "include_usage": True}
    headers = {"Content-Type": "application/json"}
    if observe_line is not None:
        headers["X-DS4-Stream-Timing"] = "1"
    request = urllib.request.Request(
        base + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers=headers,
    )
    stream = _CompletionStream(phase, start=time.monotonic(), keep_tool_ids=keep_tool_ids)
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        with error:
            body = error.read(2048).decode(errors="replace")
        raise RuntimeError(f"{phase}: HTTP {error.code}, {body}") from error
    with response:
        stream.read(response, observe_line)
    return stream.result(time.monotonic())


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def process_io(pid):
    try:
        lines = Path(f"/proc/{pid}/io").read_text().splitlines()
    except OSError:
        return {}
    counters = dict(line.split(":", 1) for line in lines)
    names = ("rchar", "wchar", "read_bytes", "write_bytes", "cancelled_write_bytes")
    return {name: int(counters[name]) for name in names if name in counters}


def measure(engine, workload, output, *, request_timeout=DEFAULT_REQUEST_TIMEOUT):
    output.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    telemetry = [
        "nvidia-smi", "--query-gpu=timestamp,temperature.gpu,clocks.sm,memory.used,power.draw,power.limit",
        "--format=csv", "-lms", "250",
    ]
    with (
        tempfile.TemporaryDirectory(prefix="kv-", dir=output) as kv_dir,
        (output / "server.log").open("w") as log,
        (output / "gpu.csv").open("w") as gpu,
    ):
        command = [arg.replace("{run_dir}", str(output)).replace("{kv_dir}", kv_dir)
                   for arg in engine["command"]]
        command += ["--host", "127.0.0.1", "--port", str(port)]
        env = {
            **os.environ,
            **{key: value.replace("{run_dir}", str(output)).replace("{kv_dir}", kv_dir)
               for key, value in engine.get("env", {}).items()},
        }
        sensor = subprocess.Popen(telemetry, stdout=gpu, stderr=subprocess.STDOUT)
        try:
            server = None
            requests = []
            try:
                for step in workload:
                    ready_seconds = None
                    if server is None or step.get("restart"):
                        if server is not None:
                            stop(server)
                        started = time.monotonic()
                        server = subprocess.Popen(command, env=env, stdout=log, stderr=log)
                        model = wait_ready(server, base, output / "server.log")
                        ready_seconds = time.monotonic() - started
                    requests.append(measure_step(base, model, server.pid, step, ready_seconds, request_timeout))
            finally:
                if server is not None:
                    stop(server)
        finally:
            stop(sensor)
    return {"command": command, "request_timeout_seconds": request_timeout,
            "startup_seconds": requests[0]["startup_seconds"], "requests": requests}


def measure_step(base, model, pid, step, ready_seconds, request_timeout=DEFAULT_REQUEST_TIMEOUT):
    """Send one replay step and attach process I/O and startup timings."""
    io_before = process_io(pid)
    result = completion(base, model, step["phase"], "", overrides=step["payload"], timeout=request_timeout)
    io_after = process_io(pid)
    cached_tokens = cached_token_count(result)
    if cached_tokens < step.get("min_cached_tokens", 0):
        raise RuntimeError(f"{step['phase']} restored only {cached_tokens} cached tokens")
    result["process_io"] = {name: io_after[name] - value for name, value in io_before.items()
                            if name in io_after}
    result["startup_seconds"] = ready_seconds
    result["startup_plus_ttft_seconds"] = (
        ready_seconds + result["ttft_seconds"]
        if ready_seconds is not None and result["ttft_seconds"] is not None else None
    )
    return result


def summarize(runs):
    statistics = {}
    for engine, samples in runs.items():
        if not samples:
            continue
        by_phase = {}
        for phase in (item["phase"] for item in samples[0]["requests"]):
            requests = [item for sample in samples for item in sample["requests"] if item["phase"] == phase]
            by_phase[phase] = {}
            for metric in ("startup_seconds", "startup_plus_ttft_seconds", "first_delta_seconds", "ttft_seconds",
                           "first_output_seconds", "first_arguments_seconds",
                           "tokens_after_first_per_second", "request_seconds"):
                values = [item[metric] for item in requests if item[metric] is not None]
                by_phase[phase][metric] = summary(values) if values else None
            intervals = [interval for item in requests for interval in item.get("content_intervals_ms", ())]
            by_phase[phase]["content_intervals_ms"] = (
                {**summary(intervals), "p95": percentile(intervals, 0.95)} if intervals else None
            )
        statistics[engine] = by_phase
    return statistics


def cached_token_count(request):
    details = request["usage"].get("prompt_tokens_details") or {}
    return details.get("cached_tokens", 0)


def workload_signature(request, *, compare_cache=True):
    usage = request["usage"]
    return (usage["prompt_tokens"], usage["completion_tokens"],
            cached_token_count(request) if compare_cache else None, request["finish_reason"])


def mismatched_phases(left, right, *, compare_cache=True):
    left_requests = {item["phase"]: item for item in left["requests"]}
    right_requests = {item["phase"]: item for item in right["requests"]}
    return [
        phase for phase in left_requests
        if workload_signature(left_requests[phase], compare_cache=compare_cache) !=
        workload_signature(right_requests[phase], compare_cache=compare_cache)
    ]


def output_mismatched_phases(left, right):
    return [
        left_request["phase"]
        for left_request, right_request in zip(left["requests"], right["requests"])
        if (left_request["text"], left_request["tool_calls"]) !=
        (right_request["text"], right_request["tool_calls"])
    ]


def _valid_replay_step(step):
    return (
        isinstance(step, dict) and isinstance(step.get("phase"), str) and bool(step["phase"])
        and isinstance(step.get("payload"), dict) and bool(step["payload"].get("messages"))
        and isinstance(step.get("restart", False), bool)
        and type(step.get("min_cached_tokens", 0)) is int and step.get("min_cached_tokens", 0) >= 0
    )


def load_replay_workload(path):
    workload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(workload, list) or not workload or not all(map(_valid_replay_step, workload)):
        raise ValueError("The replay must contain named phases with Chat Completions messages")
    if len({step["phase"] for step in workload}) != len(workload):
        raise ValueError("Each replay phase must have a unique name")
    return workload


def prompt_workload(path, prompt_chars):
    prompt = path.read_text(encoding="utf-8")[:prompt_chars]
    instruction = "Continue the passage directly with at least 64 tokens and no commentary.\n\n"
    return [
        {"phase": phase, "payload": {"messages": [
            {"role": "user", "content": heading + "\n" + instruction + prompt},
        ]}} for phase, heading in zip(REQUEST_PHASES, ("Chapter", "Volume"))
    ]


def resolve_engines(engines, *, allowed_counts=(2, 3)):
    """Validate engine definitions and pin each command to a hashed binary."""
    if not isinstance(engines, dict) or len(engines) not in allowed_counts:
        if allowed_counts == (2, 3):
            raise ValueError("Provide two or three engines")
        raise ValueError(f"Provide an engine count from {allowed_counts}")
    executables = {}
    for name, engine in engines.items():
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid engine name {name!r}")
        if not isinstance(engine, dict):
            raise ValueError(f"Expected an engine object for {name}")
        command = engine.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError(f"Expected a command for {name}")
        env = engine.get("env", {})
        if not isinstance(env, dict) or not all(isinstance(value, str) for value in env.values()):
            raise ValueError(f"Expected string environment values for {name}")
        executable = shutil.which(command[0], path=env.get("PATH"))
        if executable is None:
            raise ValueError(f"Cannot find the executable for {name}")
        binary = Path(executable).resolve()
        engine["command"] = [str(binary), *command[1:]]
        executables[name] = (binary, sha256(binary))
    return executables


def write_report(output, runs, workload_mismatches, output_mismatches, allow_cache_differences, workload_json):
    statistics = summarize(runs)
    medians = {
        engine: {phase: {metric: stats["median"] if stats else None for metric, stats in metrics.items()}
                 for phase, metrics in phases.items()}
        for engine, phases in statistics.items()
    }
    draft_report = output / "report.json.tmp"
    draft_report.write_text(json.dumps({
        "runs": runs, "medians": medians, "statistics": statistics,
        "workload_mismatches": workload_mismatches,
        "output_mismatches": output_mismatches,
        "allow_cache_differences": allow_cache_differences,
        "workload_sha256": hashlib.sha256(workload_json.encode()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")
    draft_report.replace(output / "report.json")


def matched_orders(names, count, seed):
    names = tuple(names)
    if len(names) == 2:
        for i in range(count):
            yield names if i % 2 == 0 else names[::-1]
        return
    rng = random.Random(seed)
    block = list(itertools.permutations(names))
    for start in range(0, count, len(block)):
        rng.shuffle(block)
        yield from block[:count - start]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engines", type=Path, required=True,
        help="Two or three engines with command and optional env. {run_dir} keeps logs and {kv_dir} is removed after each arm",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt-file", type=Path)
    inputs.add_argument("--replay-file", type=Path,
                        help="JSON steps with phase, Chat Completions payload, optional restart and min_cached_tokens")
    parser.add_argument("--prompt-chars", type=int, default=6500)
    counts = parser.add_mutually_exclusive_group()
    counts.add_argument("--pairs", type=int, help="Number of two-engine runs (default: 5)")
    counts.add_argument("--triplets", type=int, help="Number of three-engine runs (default: 6)")
    parser.add_argument("--order-seed", type=int, default=35)
    parser.add_argument("--request-timeout-seconds", type=int, default=DEFAULT_REQUEST_TIMEOUT,
                        help="Socket timeout for a request or stream read. Increase for long prefill.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="Fail if paired usage or generated text differs")
    parser.add_argument("--allow-cache-differences", action="store_true",
                        help="Allow paired cached-token counts to differ in cache policy experiments")
    args = parser.parse_args()
    if args.request_timeout_seconds < 1:
        parser.error("Request timeout must be positive")
    engines = json.loads(args.engines.read_text(encoding="utf-8"))
    try:
        workload = (load_replay_workload(args.replay_file) if args.replay_file
                    else prompt_workload(args.prompt_file, args.prompt_chars))
        executables = resolve_engines(engines)
    except ValueError as error:
        parser.error(str(error))
    triplet = len(engines) == 3
    if (triplet and args.pairs is not None) or (not triplet and args.triplets is not None):
        parser.error("Use --pairs with two engines and --triplets with three")
    count = args.triplets if triplet else args.pairs
    if count is None:
        count = 6 if triplet else 5
    if count < 1:
        parser.error("Provide at least one matched run")
    orders = list(matched_orders(engines, count, args.order_seed))
    workload_json = json.dumps(workload, ensure_ascii=False, indent=2) + "\n"
    args.output = args.output.resolve()
    args.output.mkdir()
    (args.output / "workload.json").write_bytes(workload_json.encode())
    (args.output / "orders.json").write_text(json.dumps({"seed": args.order_seed, "orders": orders}) + "\n")
    runs = {name: [] for name in engines}
    workload_mismatches = []
    output_mismatches = []
    for number, order in enumerate(orders, start=1):
        for name in order:
            print(f"{'Triplet' if triplet else 'Pair'} {number}, {name}", flush=True)
            result = measure(engines[name], workload, args.output / f"{number:02d}-{name}",
                             request_timeout=args.request_timeout_seconds)
            binary, digest = executables[name]
            result["binary_sha256"] = verify_binary_identity(binary, digest)
            runs[name].append(result)
            write_report(args.output, runs, workload_mismatches, output_mismatches,
                         args.allow_cache_differences, workload_json)
        for left_name, right_name in itertools.combinations(engines, 2):
            left, right = runs[left_name][-1], runs[right_name][-1]
            identity = ({"triplet": number, "arms": [left_name, right_name]}
                        if triplet else {"pair": number})
            for phase in mismatched_phases(left, right, compare_cache=not args.allow_cache_differences):
                workload_mismatches.append({**identity, "phase": phase})
                print(f"Run {number}, {left_name}/{right_name}, {phase}: different workload or finish reason",
                      file=sys.stderr)
            output_mismatches.extend({**identity, "phase": phase}
                                     for phase in output_mismatched_phases(left, right))
        write_report(args.output, runs, workload_mismatches, output_mismatches,
                     args.allow_cache_differences, workload_json)
    if args.strict and (workload_mismatches or output_mismatches):
        sys.exit("Paired workload or output differed. See report.json.")


if __name__ == "__main__":
    main()
