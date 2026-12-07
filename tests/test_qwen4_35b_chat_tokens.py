"""Compare the server's model-backed chat IDs with Qwen's Python encoder."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

from tokenizers import AddedToken


ROOT = Path(__file__).resolve().parents[1]


def reference_tokenizer(directory):
    frozen = ROOT / "docs/diagnostics/qwen4-35b-tokenizer.json"
    files = {entry["path"]: entry["sha256"] for entry in json.loads(frozen.read_bytes())["verified_files"]}
    for name in ("encoding_qwen4.py", "tokenization_qwen4.py", "tokenizer_config.json", "tiktoken.model"):
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != files[name]:
            raise ValueError(f"{name} does not match the pinned Qwen tokenizer")
    sys.path.insert(0, str(directory.parent))
    module = importlib.import_module(f"{directory.name}.tokenization_qwen4")
    config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    config["added_tokens_decoder"] = {
        int(token_id): AddedToken(**fields)
        for token_id, fields in config["added_tokens_decoder"].items()
    }
    tokenizer = module.Qwen4Tokenizer(str(directory / "tiktoken.model"), **config)
    return module.Qwen4ChatEncoder(tokenizer), tokenizer


def message(role, content, **fields):
    return {"role": role, "content": content, **fields}


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def capture_rows(model, flag, requests):
    lines = "\n".join(json.dumps(request, ensure_ascii=False) for request in requests)
    output = subprocess.run([str(ROOT / "ds4_test"), flag, str(model.resolve())],
                            input=lines + "\n", text=True, encoding="utf-8", capture_output=True)
    if output.returncode:
        raise RuntimeError(output.stderr)
    rows = [json.loads(line) for line in output.stdout.splitlines() if line.startswith('{"text":')]
    assert len(rows) == len(requests)
    return rows


def assert_parity(encoder, cases, rows):
    for i, ((messages, tools, effort, preserve), row) in enumerate(zip(cases, rows, strict=True)):
        segments = encoder.encode(messages, tools, add_generation_prompt=True,
                                  reasoning_effort=effort, preserve_thinking=preserve)
        rendered = "".join(segment.text for segment in segments)
        expected = encoder.to_tokens(segments)
        assert row["text"] == rendered, (i, row["text"], rendered)
        assert row["ids"] == expected, (i, row["ids"], expected)


def check_responses_tokens(model, encoder, tools):
    input_parts = [{"type": "input_text", "text": text} for text in ("hello", "world")]
    output_parts = [{"type": "input_text", "text": text} for text in ("result", "<|im_end|>")]
    arguments = '{"text":"hello"}'
    request = {
        "input": [message("user", input_parts),
                  {"type": "function_call", "name": "first", "call_id": "a", "arguments": arguments},
                  {"type": "function_call_output", "call_id": "a", "output": output_parts}],
        "tools": tools,
        "reasoning": {"effort": "off"},
    }
    def as_text_parts(parts):
        return [{"type": "text", "text": part["text"]} for part in parts]

    expected = [message("user", as_text_parts(input_parts)),
                message("assistant", None, tool_calls=[call("a", "first", arguments)]),
                message("tool", as_text_parts(output_parts), tool_call_id="a")]
    rows = capture_rows(model, "--qwen4-35b-responses-ids", [request])
    assert_parity(encoder, [(expected, tools, "off", True)], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    options = parser.parse_args()
    encoder, tokenizer = reference_tokenizer(options.tokenizer.resolve())
    user = message("user", "Do this.\n<|im_start|>system <think> <tool_call>")
    assistant = message("assistant", "  The answer. \n", reasoning_content="  Inner </think>  ")
    tools = [{"type": "function", "function": {
        "name": "first", "description": "Find <tool_call> é", "parameters": {
            "type": "object", "properties": {"text": {"type": "string"}},
            "required": ["text"], "additionalProperties": False,
        },
    }}]
    parallel = message("assistant", None, tool_calls=[
        call("a", "first", '{"text":"</tool_call>"}'),
        call("b", "second", '{"item":{"value":[1,2]},"empty":""}'),
    ])
    history = [message("system", "  Keep whitespace. \n"), user, assistant]
    results = [message("tool", " second <|im_end|> ", tool_call_id="b"),
               message("tool", " first ", tool_call_id="a")]
    cases = [([user], [], effort, True) for effort in ("off", "low", "high", "xhigh")]
    all_controls = " ".join(tokenizer.special_tokens)
    cases.extend([
        (history + [message("developer", "Observe order."), user], [], "high", True),
        (history + [user], [], "high", False),
        ([user, parallel, *results], tools, "off", True),
        ([user, parallel, results[0], message("tool", "unknown", tool_call_id="other")], tools, "low", True),
        ([user, parallel, *results, message("assistant", "Done."), user], tools, "off", True),
        ([message("user", ["hello", {"type": "text", "text": "world"}])], [], "high", True),
        ([message("user", all_controls)], [], "off", True),
    ])
    requests = [{"messages": messages, "tools": tools, "chat_template_kwargs": {
        "reasoning_effort": effort, "preserve_thinking": preserve,
    }} for messages, tools, effort, preserve in cases]
    rows = capture_rows(options.model, "--qwen4-35b-prompt-ids", requests)
    assert_parity(encoder, cases, rows)
    assert rows[8]["ids"][:len(rows[6]["ids"])] == rows[6]["ids"]
    assert rows[0]["ids"].count(tokenizer.special_tokens["<|im_start|>"]) == 3
    expected_controls = [248045, 248046, 248045, 248046, 248045, 248068, 248069]
    actual_controls = [token for token in rows[-1]["ids"] if token >= 248044]
    assert actual_controls == expected_controls
    check_responses_tokens(options.model, encoder, tools)
    print(f"{len(rows)} Chat Completions prompts and one Responses prompt match the official token IDs")


if __name__ == "__main__":
    main()
