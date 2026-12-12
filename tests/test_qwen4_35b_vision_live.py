"""Verify Qwen4-35B vision, tool output and skill restore on live Responses."""

import argparse
import base64
import json
import os
import socket
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

if __package__:
    from .test_qwen4_checkpoint_replay import stop, wait_ready
else:
    from test_qwen4_checkpoint_replay import stop, wait_ready

ROOT = Path(__file__).resolve().parents[1]


def image_url(left, right, width=256, height=256):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    row = b"\0" + bytes(left) * (width // 2) + bytes(right) * (width - width // 2)
    header = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
           chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b""))
    return {"type": "input_image", "image_url": "data:image/png;base64," +
            base64.b64encode(png).decode("ascii")}


def send(base, input_items, *, expected_status=200, **options):
    payload = {"model": "qwen4-35b-a3b", "input": input_items, "temperature": 0,
               "max_output_tokens": 64, "reasoning": {"effort": "off"}, **options}
    request = urllib.request.Request(base + "/v1/responses", data=json.dumps(payload).encode(),
                                    headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            assert response.status == expected_status, (response.status, expected_status)
            result = json.load(response)
    except urllib.error.HTTPError as error:
        with error:
            body = json.load(error)
        assert error.code == expected_status, (error.code, body)
        return body
    assert result["status"] == "completed", result
    return result


def text(result):
    return "".join(part["text"] for item in result["output"] if item["type"] == "message"
                   for part in item["content"] if part["type"] == "output_text")


def user(*parts):
    return {"role": "user", "content": list(parts)}


def context_capacity(base):
    with urllib.request.urlopen(base + "/v1/models", timeout=10) as response:
        return json.load(response)["data"][0]["context_length"]


def reject_oversized_tool_result(base, result, tools, **options):
    capacity = context_capacity(base)
    # Leave room for the explicit envelope while exceeding the limit after
    # the caller's live archive is included.
    oversized = send(
        base, [{**result, "output": " a" * (capacity - 512)}],
        tools=tools, tool_choice="none", expected_status=400, **options,
    )
    error = oversized["error"]
    assert error["code"] == "context_length_exceeded", oversized
    assert error["n_ctx"] == capacity, oversized
    assert error["n_prompt_tokens"] >= capacity + 256, oversized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--url", help="dedicated idle server with --vision")
    target.add_argument("--model", type=Path, help="start an isolated CUDA server with this GGUF")
    parser.add_argument("--vision", type=Path, help="projector for the isolated server")
    parser.add_argument("--diagnostics", type=Path, help="external server --diagnostics-jsonl file")
    parser.add_argument("--context", type=int, default=8192, help="isolated server context capacity")
    parser.add_argument("--skill-return", action="store_true", help="run only the multimodal skill-return regression")
    args = parser.parse_args()
    if args.url:
        if args.diagnostics is None:
            parser.error("--url requires --diagnostics")
        verify(args.url.rstrip("/"), args.diagnostics, vision=not args.skill_return,
               skill_return=args.skill_return)
    else:
        if args.vision is None:
            parser.error("--model requires --vision")
        run_local(args)


def run_local(args):
    with tempfile.TemporaryDirectory(prefix="qwen4-vision-live-") as directory:
        run = Path(directory)
        diagnostics = run / "diagnostics.jsonl"
        diagnostics.touch()
        with socket.socket() as available:
            available.bind(("127.0.0.1", 0))
            port = available.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        command = [
            str(ROOT / "ds4-server"), "--cuda", "-m", str(args.model.resolve()),
            "--vision", str(args.vision.resolve()), "--no-mtp", "--ctx", str(args.context),
            "--prefill-chunk", str(min(args.context, 1024)),
            "--memory-mode", "hybrid", "--vram-budget", os.environ.get("DS4_VRAM_BUDGET", "20GB"),
            "--host", "127.0.0.1", "--port", str(port),
            "--kv-disk-dir", str(run / "kv"), "--diagnostics-jsonl", str(diagnostics),
        ]
        env = {
            **os.environ,
            "DS4_LOCK_FILE": str(run / "server.lock"),
            "DS4_CUDA_QWEN4_TIERED_CACHE": "1",
            "DS4_CUDA_QWEN4_EXPERT_POLICY": "stable",
            "DS4_CUDA_QWEN4_KV_STREAMING": "1",
        }
        log_path = run / "server.log"
        with log_path.open("w") as log:
            server = subprocess.Popen(command, env=env, stdout=log, stderr=log)
            try:
                wait_ready(server, base)
                verify(base, diagnostics, vision=not args.skill_return, skill_return=True)
            except Exception:
                print("\n".join(log_path.read_text(errors="replace").splitlines()[-20:]), flush=True)
                raise
            finally:
                stop(server)


def verify(base, diagnostics, *, vision, skill_return):
    red, blue = (255, 0, 0), (0, 0, 255)
    front = image_url(red, blue)
    reverse = image_url(blue, red, 416, 224)
    if vision:
        check_vision(base, diagnostics, front, reverse)
        check_tool_continuation_context(base)
    if skill_return:
        initial_lines = len(diagnostics.read_text().splitlines())
        check_multimodal_skill_return(base, front, reverse)
        check_multimodal_skill_return(base, front, None)
        check_multimodal_skill_return(base, front, None, output_only=True)
        rows = [json.loads(line) for line in diagnostics.read_text().splitlines()[initial_lines:]]
        returns = [row for row in rows if row["skill_return_performed"]]
        assert [row["image_count"] for row in returns] == [2, 1, 0], returns
        for row in returns:
            assert row["cache_source"] == "agentic-return", row
            assert row["skill_return_deleted"], row
            assert row["cached_tokens"] == row["skill_return_restored_tokens"] > 0, row
        print("Qwen4-35B multimodal skill return across a context switch passed.")


def check_vision(base, diagnostics, front, reverse):
    initial_lines = len(diagnostics.read_text().splitlines())
    check_pair = {"type": "input_text", "text": "Name the two colors of the image from left to right."}
    first = send(base, [user(front, check_pair)])
    again = send(base, [user(front, check_pair)])
    assert text(first) == text(again), (first, again)
    assert 0 <= text(first).lower().find("red") < text(first).lower().find("blue"), first
    check_both = {"type": "input_text", "text": "Name the left color of the first image then the left color of the second image."}
    both = send(base, [user(front, reverse, check_both)])
    assert 0 <= text(both).lower().find("red") < text(both).lower().find("blue"), both

    tools = [{"type": "function", "name": "look", "description": "Get an image.", "strict": True,
              "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}]
    prompt = {"role": "user", "content": "Call look. When look returns an image, name its left color then its right color."}
    call_result = send(base, [prompt], tools=tools, tool_choice="required")
    calls = [item for item in call_result["output"] if item["type"] == "function_call"]
    assert len(calls) == 1 and calls[0]["name"] == "look", call_result
    output = {"type": "function_call_output", "call_id": calls[0]["call_id"], "output": [front]}
    live = send(base, [output], tools=tools, tool_choice="none")
    send(base, "Reply OK.")
    cold = send(base, [prompt, calls[0], output], tools=tools, tool_choice="none")
    assert text(live) == text(cold), (live, cold)
    assert live["usage"]["input_tokens"] == cold["usage"]["input_tokens"], (live, cold)

    deadline = time.monotonic() + 5
    lines = []
    while len(lines) < 7 and time.monotonic() < deadline:
        lines = diagnostics.read_text().splitlines()[initial_lines:]
        if len(lines) < 7:
            time.sleep(0.05)
    assert len(lines) == 7, lines
    rows = [json.loads(line) for line in lines]
    assert (rows[0]["vision_cache_hits"], rows[0]["vision_cache_misses"]) == (0, 1)
    assert (rows[1]["vision_cache_hits"], rows[1]["vision_cache_misses"]) == (1, 0)
    assert (rows[2]["image_count"], rows[2]["vision_cache_hits"], rows[2]["vision_cache_misses"]) == (2, 1, 1)
    assert rows[4]["cache_source"] == "responses-tool-output" and rows[4]["cached_tokens"] > 0
    check_parallel_tool_images(base, front, reverse)
    print("Qwen4-35B single image, two images, embedding cache and ordered tool images passed.")


def check_parallel_tool_images(base, first_image, second_image):
    tools = [
        {"type": "function", "name": name, "description": f"Get the {name} image.", "strict": True,
         "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}
        for name in ("first", "second")
    ]
    prompt = {"role": "user", "content": "Call first, then second, both in the same turn. "
              "Once the tools return, name the left color of the first image then of the second."}
    response = send(base, [prompt], tools=tools, tool_choice="required")
    calls = [item for item in response["output"] if item["type"] == "function_call"]
    assert [call["name"] for call in calls] == ["first", "second"], response
    results = [
        {"type": "function_call_output", "call_id": call["call_id"], "output": [image]}
        for call, image in zip(calls, (first_image, second_image), strict=True)
    ]
    live = send(base, results[::-1], tools=tools, tool_choice="none")
    assert live["usage"]["input_tokens_details"]["cached_tokens"] > 0, live
    send(base, "Reply OK.")
    cold = send(base, [prompt, *calls, *results[::-1]], tools=tools, tool_choice="none")
    send(base, "Reply OK.")
    ordered = send(base, [prompt, *calls, *results], tools=tools, tool_choice="none")
    assert text(live) == text(cold) == text(ordered), (live, cold, ordered)
    assert live["usage"]["input_tokens"] == cold["usage"]["input_tokens"]
    reply = text(cold).lower()
    assert 0 <= reply.find("red") < reply.find("blue"), cold


def check_tool_continuation_context(base):
    tools = [{
        "type": "function",
        "name": "lookup",
        "description": "Return a short fact.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }]
    prompt = {"role": "user", "content": "Call lookup exactly once. "
              "The lookup request includes this archive:" + " a" * 1024}
    opened = send(base, [prompt], tools=tools, tool_choice="required")
    calls = [item for item in opened["output"] if item["type"] == "function_call"]
    assert [call["name"] for call in calls] == ["lookup"], opened
    result = {"type": "function_call_output", "call_id": calls[0]["call_id"]}
    reject_oversized_tool_result(base, result, tools)
    reject_oversized_tool_result(base, result, tools, stream=True)
    retry = send(base, [{**result, "output": "Lookup complete."}],
                 tools=tools, tool_choice="none")
    assert retry["usage"]["input_tokens_details"]["cached_tokens"] >= 1024, retry
    print("Qwen4-35B rejects oversized effective tool prompts and allows retry.", flush=True)


def check_multimodal_skill_return(base, prefix_image, result_image, *, output_only=False):
    tools = [{"type": "function", "name": "skill-A", "description": "Open image inspection.",
              "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}]
    mode = "image-result" if result_image else "text-result"
    if output_only:
        mode = "output-only"
    context = {"agent_context_id": f"vision-skill-parent-{mode}",
               "allowed_tools": [], "allowed_skills": ["skill-A"]}
    instructions = (
        "Call skill-A exactly once. When it returns a second image, say the color "
        "on the left of the original image, then the color on the left of the second."
    )
    if output_only:
        instructions = "Archive:" + " a" * 1024 + "\n" + instructions
    prompt = user(prefix_image, {"type": "input_text", "text": instructions})
    opened = send(base, [prompt], tools=tools, tool_choice="required", agentic=context,
                  max_output_tokens=128)
    calls = [item for item in opened["output"] if item["type"] == "function_call"]
    assert [call["name"] for call in calls] == ["skill-A"], opened
    result = {"type": "function_call_output", "call_id": calls[0]["call_id"],
              "output": [result_image] if result_image else "No second image."}
    inside = {"role": "user", "content": "Inside skill-A, reply exactly OK."}
    closed_registry = {**context, "allowed_skills": []}
    send(base, [prompt, *calls, inside], tools=tools, tool_choice="none", agentic=closed_registry)
    send(base, "Reply exactly OK.", agentic={
        "agent_context_id": f"vision-skill-child-{mode}", "allowed_tools": [], "allowed_skills": [],
    })
    tail = [result]
    if result_image is None:
        tail.append({"role": "user", "content": "Say only the color on the left of the original image."})
    replay = [prompt, *calls, *tail]
    returning = {
        **closed_registry, "operation": "return", "skill_call_id": calls[0]["call_id"],
    }
    if result_image:
        # A tail with a new image needs historical spans to rebase against.
        conflict = send(base, tail, tools=tools, tool_choice="none", agentic=returning,
                        expected_status=409)
        assert "full input history" in conflict["error"]["message"], conflict
        replaced_prefix = user(result_image, *prompt["content"][1:])
        send(base, [replaced_prefix, *calls, *tail], tools=tools, tool_choice="none",
             agentic=returning, expected_status=409)
    if output_only:
        reject_oversized_tool_result(base, result, tools, agentic=returning)
    restored = send(base, tail if output_only else replay, tools=tools,
                    tool_choice="none", agentic=returning)
    assert restored["usage"]["input_tokens_details"]["cached_tokens"] > 0, restored
    send(base, "Reply OK.")
    canonical = send(base, replay, tools=tools, tool_choice="none")
    assert text(restored) == text(canonical), (restored, canonical)
    reply = text(restored).lower()
    if result_image:
        assert 0 <= reply.find("red") < reply.find("blue"), restored
    else:
        assert reply.strip().strip(".") == "red", restored


if __name__ == "__main__":
    main()
