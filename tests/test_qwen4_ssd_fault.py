"""Verify HTTP recovery from failed and interrupted Engram reads on Qwen4 CUDA."""

import argparse
import http.client
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

if __package__:
    from .test_qwen4_checkpoint_replay import stop, wait_ready
else:
    from test_qwen4_checkpoint_replay import stop, wait_ready

ROOT = Path(__file__).resolve().parents[1]


def response_payload(prompt):
    return {
        "model": "qwen4-35b-a3b",
        "input": prompt,
        "temperature": 0,
        "max_output_tokens": 16,
        "reasoning": {"effort": "off"},
    }


def respond(base, prompt):
    request = urllib.request.Request(
        base + "/v1/responses", data=json.dumps(response_payload(prompt)).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        with error:
            return error.code, json.load(error)


def output_text(body):
    assert body["status"] == "completed", body
    return "".join(
        part["text"] for item in body["output"] if item["type"] == "message"
        for part in item["content"] if part["type"] == "output_text"
    )


def disconnect_while_reading(port, prompt, hold, reading):
    hold.touch()
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        body = json.dumps({**response_payload(prompt), "stream": True})
        connection.request("POST", "/v1/responses", body, {"Content-Type": "application/json"})
        deadline = time.monotonic() + 8
        while not reading.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("The request never entered the blocked Engram read")
            time.sleep(0.01)
        connection.sock.shutdown(socket.SHUT_RDWR)
    finally:
        connection.close()
        hold.unlink()


def wait_for_cancellation(trace):
    deadline = time.monotonic() + 5
    while True:
        rows = trace.read_text().split("\n")[:-1]
        if any(json.loads(row)["cancelled"] for row in rows):
            return
        if time.monotonic() >= deadline:
            raise AssertionError("The server did not record the disconnected request as cancelled")
        time.sleep(0.01)


def qualify(model, server, log_path):
    shard = model.with_name(model.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))
    if model == shard or not model.is_file() or not shard.is_file():
        raise ValueError("Both Qwen4-35B-A3B Q8_0 shards are required")

    with tempfile.TemporaryDirectory(prefix="qwen4-ssd-fault-") as directory:
        library = Path(directory) / "engram_fault.so"
        trigger = Path(directory) / "inject-eio"
        hold = Path(directory) / "hold-read"
        reading = Path(directory) / "reading"
        trace = Path(directory) / "diagnostics.jsonl"
        subprocess.run(
            [os.environ.get("CC", "cc"), "-Wall", "-Wextra", "-Werror", "-fPIC",
             "-shared", "-o", str(library), str(ROOT / "tests/qwen4_engram_fault.c"), "-ldl"],
            check=True,
        )
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        command = [
            str(server), "--cuda", "-m", str(model), "--no-mtp", "--ctx", "1024",
            "--prefill-chunk", "128", "--host", "127.0.0.1", "--port", str(port),
            "--diagnostics-jsonl", str(trace),
        ]
        env = {
            **os.environ,
            "DS4_LOCK_FILE": str(Path(directory) / "server.lock"),
            "DS4_QWEN4_ENGRAM_MODE": "pread",
            "DS4_TEST_ENGRAM_SHARD": str(shard),
            "DS4_TEST_ENGRAM_FAULT": str(trigger),
            "DS4_TEST_ENGRAM_HOLD": str(hold),
            "DS4_TEST_ENGRAM_READING": str(reading),
            "LD_PRELOAD": str(library),
        }
        with log_path.open("w") as log:
            proc = subprocess.Popen(command, env=env, stdout=log, stderr=log)
            try:
                wait_ready(proc, base)
                prompt = "Reply with only the result of adding 8 and 9."
                status, control = respond(base, prompt)
                assert status == 200 and output_text(control).strip() == "17", control

                assert respond(base, "Reply with only the word BLUE.")[0] == 200
                trigger.touch()
                try:
                    status, failed = respond(base, prompt)
                    assert status == 500, (status, failed)
                    assert "qwen4-engram-fault: injected EIO" in log_path.read_text(), failed
                finally:
                    trigger.unlink()
                status, retried = respond(base, prompt)
                assert status == 200 and output_text(retried) == output_text(control), retried

                assert respond(base, "Reply with only the word BLUE.")[0] == 200
                disconnect_while_reading(port, prompt, hold, reading)
                status, retried = respond(base, prompt)
                assert status == 200 and output_text(retried) == output_text(control), retried
                wait_for_cancellation(trace)
            finally:
                stop(proc)
    print("Qwen4 Engram: HTTP 500 on EIO, cancellation while reading, exact greedy retries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--server", type=Path, default=ROOT / "ds4-server")
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    qualify(args.model.absolute(), args.server.resolve(), args.log)


if __name__ == "__main__":
    main()
