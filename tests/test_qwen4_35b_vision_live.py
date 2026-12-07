"""Verify image input, embedding cache and tool output on live Qwen4-35B Responses."""

import argparse
import base64
import json
from pathlib import Path
import struct
import time
import urllib.request
import zlib


def image_url(left, right, width=256, height=256):
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

    row = b"\0" + bytes(left) * (width // 2) + bytes(right) * (width - width // 2)
    header = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
           chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b""))
    return {"type": "input_image", "image_url": "data:image/png;base64," +
            base64.b64encode(png).decode("ascii")}


def send(base, input_items, **options):
    payload = {"model": "qwen4-35b-a3b", "input": input_items, "temperature": 0,
               "max_output_tokens": 64, "reasoning": {"effort": "off"}, **options}
    request = urllib.request.Request(base + "/v1/responses", data=json.dumps(payload).encode(),
                                    headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    assert result["status"] == "completed", result
    return result


def text(result):
    return "".join(part["text"] for item in result["output"] if item["type"] == "message"
                   for part in item["content"] if part["type"] == "output_text")


def user(*parts):
    return {"role": "user", "content": list(parts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="dedicated idle server with --vision")
    parser.add_argument("--diagnostics", required=True, type=Path, help="server --diagnostics-jsonl file")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    initial_lines = len(args.diagnostics.read_text().splitlines())
    red, blue = (255, 0, 0), (0, 0, 255)
    front = image_url(red, blue)
    reverse = image_url(blue, red, 416, 224)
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
        lines = args.diagnostics.read_text().splitlines()[initial_lines:]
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


if __name__ == "__main__":
    main()
