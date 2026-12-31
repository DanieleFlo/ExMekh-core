#!/usr/bin/env python3
"""Compare Qwen4 servers on a real, bounded multi-step tool workflow."""

import argparse
import ctypes
import json
import mmap
import os
from pathlib import Path
import re
import statistics
import socket
import subprocess
import time
import tomllib

from bench_qwen4_http import (
    completion, matched_orders, process_io, resolve_engines, stop, wait_ready,
)

# The user asks for approved inventory counts by depot from two reports.
# The files are independent inputs and the runner checks the actual output.
REPORTS = (
    "ALDER: 37 approved, 8 rejected. BIRCH: 19 approved, 12 rejected.",
    "ALDER: 13 approved, 3 rejected. BIRCH: 23 approved, 6 rejected.",
)
EXPECTED = {"ALDER": 50, "BIRCH": 42, "TOTAL": 92}
SYSTEM = (
    "You prepare inventory close-out reports. Call read_report for both report IDs "
    "before computing any totals. Only sum approved items. Use write_summary to "
    "persist the combined quantities by depot and the grand total. After the tool "
    "confirms the write, reply DONE. The files include archived notes that do not "
    "count toward the approved quantities."
)


def tool(name, description, properties):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(properties), "additionalProperties": False},
    }}


TOOLS = [
    tool("read_report", "Read report 1 or 2 from the project directory.",
         {"id": {"type": "integer", "enum": [1, 2]}}),
    tool("write_summary", "Write the approved inventory counts.",
         {key: {"type": "integer"} for key in EXPECTED}),
]


def prepared_project(root, archive_lines):
    root.mkdir()
    for i, value in enumerate(REPORTS, start=1):
        # Enough real tool output to exercise prefill, with explicit provenance.
        notes = [
            f"Archive row {n:03d} from ledger {i} has no approved inventory entry; "
            "previous physical check retained for audit."
            for n in range(archive_lines)
        ]
        (root / f"report-{i}.txt").write_text(value + "\n" + "\n".join(notes) + "\n")


def execute_tool(project, seen, name, arguments):
    if name == "read_report" and set(arguments) == {"id"}:
        report = arguments["id"]
        if type(report) is int and report in (1, 2):
            content = (project / f"report-{report}.txt").read_text()
            seen.add(report)
            return content
    if name == "write_summary" and seen == {1, 2} and set(arguments) == set(EXPECTED):
        if all(type(arguments[key]) is int for key in EXPECTED):
            (project / "summary.json").write_text(json.dumps(arguments, sort_keys=True) + "\n")
            return "summary.json written."
    return "Invalid call. Read reports 1 and 2, then provide the three integer totals."


EDIT_PROMPT = (
    "Implement the change described by the ticket in this project's settings.toml. "
    "Read the ticket and config from disk. Use replace_line to make the change, "
    "then use check_config to verify it. Report DONE after the check passes."
)
EDIT_TOOLS = [
    tool("read_file", "Read ticket.txt or settings.toml.",
         {"name": {"type": "string", "enum": ["ticket.txt", "settings.toml"]}}),
    tool("replace_line", "Replace one exact line of settings.toml.",
         {"old": {"type": "string"}, "new": {"type": "string"}}),
    tool("check_config", "Run the project's independent configuration checks.", {}),
]
INITIAL_CONFIG = '[worker]\nretries = 2\ntimeout_seconds = 20\nname = "reconciliation"\n'
FINAL_CONFIG = INITIAL_CONFIG.replace("retries = 2", "retries = 5")


def prepare_edit(root):
    root.mkdir()
    (root / "ticket.txt").write_text(
        "The reconciliation worker has started receiving transient lock errors. "
        "Increase its retries to 5. Preserve the timeout, worker name and any other settings.\n"
    )
    (root / "settings.toml").write_text(INITIAL_CONFIG)


def check_config(path):
    try:
        config = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError:
        return False
    return config == {"worker": {"retries": 5, "timeout_seconds": 20, "name": "reconciliation"}}


def edit_tool(project, seen, name, arguments):
    config = project / "settings.toml"
    if name == "read_file" and set(arguments) == {"name"}:
        file = arguments["name"]
        if isinstance(file, str) and file in ("ticket.txt", "settings.toml"):
            seen.add(file)
            return (project / file).read_text()
    if name == "replace_line" and seen.issuperset(("ticket.txt", "settings.toml")):
        old, new = arguments.get("old"), arguments.get("new")
        if set(arguments) == {"old", "new"} and all(
            isinstance(value, str) and value and len(value) <= 128 and "\n" not in value and "\r" not in value
            for value in (old, new)
        ):
            lines = config.read_text().splitlines()
            if lines.count(old) == 1:
                lines[lines.index(old)] = new
                config.write_text("\n".join(lines) + "\n")
                seen.discard("verified")
                return "settings.toml updated."
    if name == "check_config" and not arguments:
        if check_config(config):
            seen.add("verified")
            return "PASS: retries and protected settings match the ticket."
        return "FAIL: retries or protected settings differ from the ticket."
    return "Invalid operation. Read both files and edit one complete line."


def run_task(base, model, project, seed, pid, scenario, archive_lines, max_tokens,
             request_timeout=300, text_followup=False):
    if scenario == "inventory":
        prepared_project(project, archive_lines)
        user_prompt = "Close inventory across reports 1 and 2. Save the verified counts."
        scenario_tools = TOOLS
        run_tool = execute_tool
    else:
        prepare_edit(project)
        user_prompt = EDIT_PROMPT
        scenario_tools = EDIT_TOOLS
        run_tool = edit_tool
    history = [
        {"role": "system", "content": SYSTEM if scenario == "inventory" else
            "You are a project maintainer. Apply the ticket and verify your work with the tools."},
        {"role": "user", "content": user_prompt},
    ]
    seen = set()
    request_results, tool_results = [], []
    io_before = process_io(pid)
    started = time.monotonic()
    for step in range(1, 9):
        result = completion(base, model, f"step-{step}", "", keep_tool_ids=True, timeout=request_timeout, overrides={
            "messages": history, "tools": scenario_tools, "max_tokens": max_tokens, "seed": seed,
        })
        request_results.append(result)
        calls = result["tool_calls"]
        if not calls:
            break
        records = [
            {"type": "function", "id": call.get("id") or f"call_{step}_{index}",
             "function": {"name": call["name"], "arguments": call["arguments"]}}
            for index, call in enumerate(calls)
        ]
        history.append({"role": "assistant", "content": result["text"] or None, "tool_calls": records})
        for call in records:
            name = call["function"]["name"]
            try:
                arguments = json.loads(call["function"]["arguments"])
            except (json.JSONDecodeError, TypeError):
                arguments = None
            before = time.monotonic()
            value = (run_tool(project, seen, name, arguments) if isinstance(arguments, dict)
                     else "Invalid JSON. Provide arguments as an object.")
            tool_results.append({"name": name, "arguments": arguments,
                                 "seconds": time.monotonic() - before})
            history.append({"role": "tool", "tool_call_id": call["id"], "content": value})
    if scenario == "inventory":
        path = project / "summary.json"
        good = seen == {1, 2} and path.is_file() and json.loads(path.read_text()) == EXPECTED
    else:
        good = "verified" in seen and (project / "settings.toml").read_text() == FINAL_CONFIG
    good = good and request_results[-1]["text"].strip() == "DONE"
    seconds = time.monotonic() - started
    io_after = process_io(pid)
    output_tokens = sum(request["usage"]["completion_tokens"] for request in request_results)
    http_seconds = sum(request["request_seconds"] for request in request_results)
    record = {"success": bool(good), "seconds": seconds,
              "output_tokens": output_tokens, "http_seconds": http_seconds,
              "output_tokens_per_task_second": output_tokens / seconds,
              "output_tokens_per_http_second": output_tokens / http_seconds,
              "requests": request_results, "tool_calls": tool_results,
              "process_io": {key: value - io_before[key] for key, value in io_after.items()
                             if key in io_before}}
    if text_followup and good:
        history.extend((
            {"role": "assistant", "content": request_results[-1]["text"]},
            {"role": "user", "content": (
                "Write a plain-text handover note about the completed inventory. "
                "Include ALDER, BIRCH and the overall total. Explain why the two "
                "reports exclude rejected entries from the approved counts. "
                "The task is complete. Reply in prose without calling any tools."
            )},
        ))
        try:
            extra = completion(base, model, "text-followup", "", timeout=request_timeout, overrides={
                "messages": history, "tools": scenario_tools, "max_tokens": max_tokens, "seed": seed,
            })
            extra["success"] = bool(extra["text"].strip() and not extra["tool_calls"])
        except (ValueError, RuntimeError, OSError) as exc:
            extra = {"success": False, "error": str(exc)}
        record["text_followup"] = extra
    return record


def evict_and_measure(paths):
    """Use only the requested files and verify Linux page residency."""
    if not paths:
        return {"state": "new_process_pagecache_uncontrolled", "files": []}
    mincore = ctypes.CDLL(None, use_errno=True).mincore
    mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    mincore.restype = ctypes.c_int
    files = []
    for path in paths:
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            os.posix_fadvise(stream.fileno(), 0, size, os.POSIX_FADV_DONTNEED)
            with mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_COPY) as mapping:
                pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
                vec = (ctypes.c_ubyte * pages)()
                address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mapping))
                if mincore(address, size, vec) < 0:
                    raise OSError(ctypes.get_errno(), "mincore")
                resident = sum(value & 1 for value in bytes(vec))
            files.append({"file": str(path), "pages": pages, "resident_pages": resident})
    state = "linux_shards_cold" if all(item["resident_pages"] == 0 for item in files) else "cold_unknown"
    return {"state": state, "files": files}


def expert_h2d_accounting(log, memory_tiers, request_count):
    """Compare the counter summaries of one serial server run after shutdown."""
    totals = re.findall(r"Qwen RAM cache slots=.*?\bh2d_bytes=(\d+)", log)
    phases = re.findall(
        r"Qwen reuse traffic prefill=(\d+)/\d+ decode=(\d+)/\d+ mtp=(\d+)/\d+", log
    )
    # Each second value is a subset of the first (reloaded weights).
    # With multiple cache lifetimes we cannot pair summaries safely.
    total = int(totals[0]) if len(totals) == 1 else None
    by_phase = (dict(zip(("prefill", "decode", "mtp"), map(int, phases[0])))
                if len(phases) == 1 and len(totals) <= 1 else None)
    requests = None
    if (request_count and len(memory_tiers) == request_count and
            all("expert_H2D_bytes" in tier for tier in memory_tiers)):
        requests = sum(tier["expert_H2D_bytes"] for tier in memory_tiers)
    return {
        "process_bytes": total,
        "phase_bytes": by_phase,
        "request_sum_bytes": requests,
        "process_minus_phases_bytes": (
            total - sum(by_phase.values()) if total is not None and by_phase is not None else None
        ),
        "process_minus_requests_bytes": (
            total - requests if total is not None and requests is not None else None
        ),
    }


def diagnostic_warnings(observations):
    """Report suspicious work separately from task success in this serial workflow."""
    requests = observations.get("request_phases", [])
    for i, (previous, current) in enumerate(zip(requests, requests[1:]), start=2):
        if previous["finish_reason"] == "tool_calls" and current["prefill_start"] == 0:
            yield f"request {i} after tool calls started prefill from zero ({current['prefill_tokens']} tokens)"
    accounting = observations.get("expert_h2d", {})
    for key in ("process_minus_phases_bytes", "process_minus_requests_bytes"):
        if accounting.get(key):
            yield f"expert H2D {key}={accounting[key]}"


def server_observations(path):
    decode, prefill = [], []
    verified = accepted = observations = mtp_features = advice_bytes = 0
    ranked_h2d = ranked_routed = ranked_ram_reads = ranked_layers_ready = 0
    prediction_ready_layers = []
    prefill_heads = []
    memory_tiers = []
    request_phases = []
    prompt_done = None
    log = path.read_text(errors="replace")
    for line in log.splitlines():
        span = re.search(r"chat ctx=(\d+)\.\.(\d+):(\d+)", line)
        if span and "prompt start" in line:
            prompt_done = None
        if span and (done := re.search(r"prompt done ([\d.]+)s$", line)):
            prompt_done = (int(span[1]), int(span[3]), float(done[1]))
        if span and (finish := re.search(r"gen=(\d+).* finish=(\S+) ([\d.]+)s$", line)):
            if prompt_done is not None:
                prefill_start, rows, prefill_seconds = prompt_done
                generated = int(finish[1])
                decode_seconds = max(0.0, float(finish[3]) - prefill_seconds)
                request_phases.append({
                    "prefill_start": prefill_start,
                    "prefill_tokens": rows, "prefill_seconds": prefill_seconds,
                    "decode_tokens": generated, "decode_seconds": decode_seconds,
                    "decode_tokens_per_second": generated / decode_seconds if decode_seconds else None,
                    "finish_reason": finish[2],
                })
            prompt_done = None
        rate = re.search(r"(prefill|decoding) (?:chunk \S+ \([^)]*\) )?chunk=([\d.]+) t/s", line)
        if span and rate:
            row = {"context_position": int(span[2]), "input_delta_or_decode_rows": int(span[3]),
                   "tokens_per_second": float(rate[2])}
            (prefill if rate[1] == "prefill" else decode).append(row)
        if match := re.search(r"^ds4: spec pos \d+ .* draft \d+ (accept|reject)", line):
            verified += 1
            accepted += match[1] == "accept"
        if match := re.search(r"^ds4: Mamba (?:prefill|decode) .* mtp_cycles=(\d+)", line):
            observations += 1
            mtp_features += int(match[1])
            if ready := re.search(r"ready_layer=(\d+)", line):
                prediction_ready_layers.append(int(ready[1]))
        if match := re.search(
            r"^ds4: Mamba heads pos=(\d+) rows=(\d+) horizon=(\d+) layer=(\d+) "
            r"worker_ms=([\d.]+) elapsed_ms=([\d.]+)$", line
        ):
            prefill_heads.append({
                "position": int(match[1]), "rows": int(match[2]),
                "horizon": int(match[3]), "ready_layer": int(match[4]),
                "worker_ms": float(match[5]), "elapsed_ms": float(match[6]),
            })
        if "Qwen request tiers " in line:
            fields = line.split("Qwen request tiers ", 1)[1]
            memory_tiers.append({
                name: float(value) if "." in value else int(value)
                for name, value in re.findall(r"(\w+)=([\d.]+)", fields)
            })
        if line.startswith("ds4: Mamba tiers "):
            fields = dict(re.findall(r"(ready|H2D|used|advice|ram_read)=(\d+)", line))
            ranked_h2d += int(fields.get("H2D", 0))
            ranked_routed += int(fields.get("used", 0))
            ranked_ram_reads += int(fields.get("ram_read", 0))
            ranked_layers_ready += int(fields.get("ready", 0))
            advice_bytes += int(fields.get("advice", 0))
        if match := re.search(r"^ds4: Mamba buffered read-ahead advice bytes=(\d+)", line):
            advice_bytes += int(match[1])
    # The server can emit one already-verified token as a separate window.
    # Preserve the log entry but exclude it from the diagnostic median.
    multi_token_rates = [
        row["tokens_per_second"] for row in decode if row["input_delta_or_decode_rows"] > 1
    ]
    return {"verify_cycles": verified, "accepted_first_drafts": accepted,
            "mamba_predictions": observations, "mamba_mtp_cycles_seen": mtp_features,
            "mamba_advised_bytes": advice_bytes, "prefill_windows": prefill, "decode_windows": decode,
            "ranked_h2d_bytes": ranked_h2d, "ranked_routed_h2d_bytes": ranked_routed,
            "ranked_submitted_ram_read_bytes": ranked_ram_reads, "ranked_layers_ready": ranked_layers_ready,
            "prediction_ready_layers": prediction_ready_layers, "request_phases": request_phases,
            "expert_h2d": expert_h2d_accounting(log, memory_tiers, len(request_phases)),
            "prefill_heads": prefill_heads, "request_memory_tiers": memory_tiers,
            "median_multi_token_decode_window_tps": (
                statistics.median(multi_token_rates) if multi_token_rates else None
            )}


def measure(engine, root, seed, cold_shards, scenario, archive_lines, max_tokens,
            request_timeout=300, text_followup=False, single_pass=False):
    root.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = os.environ | engine.get("env", {}) | {"DS4_LOCK_FILE": str(root / "gpu.lock")}
    command = [*engine["command"], "--host", "127.0.0.1", "--port", str(port)]
    residency = evict_and_measure(cold_shards)
    started = time.monotonic()
    with (root / "server.log").open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=log, env=env)
        try:
            model = wait_ready(proc, base, root / "server.log")
            ready = time.monotonic() - started
            phases = ("cold",) if single_pass else ("cold", "warm")
            tasks = {}
            for phase in phases:
                tasks[phase] = run_task(base, model, root / phase, seed, proc.pid, scenario,
                                        archive_lines, max_tokens, request_timeout,
                                        text_followup and phase == phases[-1])
            cold = tasks["cold"]
            cold["startup_plus_first_output_seconds"] = ready + cold["requests"][0]["first_output_seconds"]
        finally:
            stop(proc)
    observations = server_observations(root / "server.log")
    return {"scenario": scenario, "archive_lines_per_report": archive_lines if scenario == "inventory" else None,
            "max_tokens_per_step": max_tokens, "startup_seconds": ready, "cold_pages": residency, **tasks,
            "server_observations": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, help="Repetitions per arm (default 6, or 1 with --single-pass)")
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--scenario", choices=("inventory", "edit"), default="inventory")
    parser.add_argument("--archive-lines-per-report", type=int, default=12,
                        help="Number of archived ledger rows in each inventory input")
    parser.add_argument("--request-timeout", type=int, default=300,
                        help="Seconds allowed between HTTP reads, including the first token")
    parser.add_argument("--single-pass", action="store_true",
                        help="Run the fresh-server task once per arm per run, skipping the warm repeat")
    parser.add_argument("--text-followup", action="store_true",
                        help="Measure plain-text generation after the last inventory on the same server")
    parser.add_argument("--max-tokens-per-step", type=int, default=128,
                        help="Generation budget for each tool or answer request")
    parser.add_argument("--cold-shard", type=Path, action="append", default=[],
                        help="Evict pages only for the named local model file before each arm")
    args = parser.parse_args()
    if args.runs is None:
        args.runs = 1 if args.single_pass else 6
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.archive_lines_per_report < 0:
        parser.error("--archive-lines-per-report must be nonnegative")
    if args.max_tokens_per_step < 1:
        parser.error("--max-tokens-per-step must be positive")
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be positive")
    if args.text_followup and args.scenario != "inventory":
        parser.error("--text-followup requires the inventory scenario")
    engines = json.loads(args.engines.read_text())
    binaries = resolve_engines(engines, allowed_counts=(1, 2, 3))
    root = args.output.resolve()
    root.mkdir()
    runs = []
    failures = 0
    for index, order in enumerate(matched_orders(engines, args.runs, args.seed), start=1):
        for arm in order:
            destination = root / f"{index:02d}-{arm}"
            try:
                record = measure(engines[arm], destination, args.seed, args.cold_shard,
                                 args.scenario, args.archive_lines_per_report, args.max_tokens_per_step,
                                 args.request_timeout, args.text_followup, args.single_pass)
                phases = ("cold",) if args.single_pass else ("cold", "warm")
                ok = all(record[phase]["success"] for phase in phases)
                if args.text_followup:
                    ok = ok and record[phases[-1]].get("text_followup", {}).get("success", False)
                failures += not ok
            except (ValueError, RuntimeError, OSError) as exc:
                record = {"error": str(exc)}
                failures += 1
            record.update(arm=arm, run=index, order=order, binary_sha256=binaries[arm][1])
            runs.append(record)
            print(index, arm, {k: record[k].get("success") for k in ("cold", "warm") if k in record}, flush=True)
            for warning in diagnostic_warnings(record.get("server_observations", {})):
                print(index, arm, "WARNING", warning, flush=True)
            pending = root / "report.json.tmp"
            with pending.open("w", encoding="utf-8") as stream:
                json.dump(runs, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            pending.replace(root / "report.json")
            directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
