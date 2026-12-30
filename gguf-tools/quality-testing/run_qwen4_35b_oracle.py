#!/usr/bin/env python3
"""Export Qwen4-35B inputs and numerical observations from pinned references."""

import argparse
import base64
import hashlib
import io
import json
import os
import platform
import re
import struct
import sys
import tempfile
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "docs/architecture/qwen4-35b-sources.json"
CORPUS = Path(__file__).with_name("qwen4_35b_cases.json")
BF16 = "Qwen/Qwen4-35B-A3B"
FP8 = f"{BF16}-FP8"
GGUF = "unsloth/Qwen4-35B-A3B-GGUF"
GGUF_QUANT = "UD-Q8_K_XL"
GGUF_MANIFESTS = {
    "Q8_0": ROOT / "docs/diagnostics/qwen4-35b-q8-manifest.json",
    "UD-Q8_K_XL": ROOT / "docs/diagnostics/qwen4-35b-ud-q8-k-xl-manifest.json",
}
GGUF_QUANTS = (*GGUF_MANIFESTS, "UD-Q6_K_XL")
GGUF_MEDIA_MARKER = re.compile(r"<__media_[A-Za-z0-9]+__>")
ENGINES = {
    "tokenizer": ("huggingface/transformers", BF16),
    "transformers": ("huggingface/transformers", BF16),
    "llama.cpp": ("ggml-org/llama.cpp", GGUF),
    "inferssd": ("wici-ai/inferssd", GGUF),
    "vllm": ("vllm-project/vllm", FP8),
}


def gguf_shards(model, quant):
    shards = [entry["path"] for entry in model["artifacts"]
              if entry["path"].startswith(f"{quant}/") and entry["path"].endswith(".gguf")]
    if len(shards) != 2:
        raise ValueError(f"{quant}: expected two GGUF shards in the manifest")
    return shards


def verify_files(model, root, paths):
    entries = {item["path"]: item for item in model["artifacts"]}
    verified = []
    for path in paths:
        entry = entries[path]
        file = root / path
        # A Hub snapshot keeps quant subdirectories. The managed and manual
        # installers flatten the shards and qualify the projector's name.
        # Preserve the canonical manifest path and the same size/digest checks.
        if not file.exists():
            if path == "mmproj-F16.gguf":
                file = root / "mmproj-Qwen4-35B-A3B-F16.gguf"
            elif file.name.startswith("Qwen4-35B-A3B-") and file.suffix == ".gguf":
                file = root / file.name
        if file.stat().st_size != entry["size_bytes"]:
            raise ValueError(f"{file}: incorrect size")
        with file.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"{file}: incorrect SHA-256")
        verified.append({"path": path, "sha256": digest, "size_bytes": entry["size_bytes"]})
    return verified


def image_png():
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))

    size = 224
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    row = b"\0" + b"\xff\0\0" * (size // 2) + b"\0\0\xff" * (size // 2)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(
        b"IDAT", zlib.compress(row * size)
    ) + chunk(b"IEND", b"")


def case_prompt(case):
    records = "".join(
        f"Registro di riferimento: la voce {i} ha come codice univoco {(i * 131 + 19) % 9973}.\n"
        for i in range(case.get("records", 0))
    )
    return records + case["prompt"]


def messages(case, image=None, *, image_url=False):
    prompt = case_prompt(case)
    if image is None:
        return [{"role": "user", "content": prompt}]
    image_part = ({"type": "image_url", "image_url": {"url": image}}
                  if image_url else {"type": "image", "image": image})
    return [{"role": "user", "content": [image_part, {"type": "text", "text": prompt}]}]


def request(base_url, path, timeout, body=None):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("QWEN4_ORACLE_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        base_url.rstrip("/") + path,
        data=json.dumps(body).encode("utf-8") if body is not None else None,
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def http_cases(args, cases):
    def api(path, body=None):
        return request(args.url, path, args.timeout, body)

    image_b64 = base64.b64encode(image_png()).decode("ascii")
    image_url = "data:image/png;base64," + image_b64
    is_vllm = args.engine == "vllm"
    if is_vllm:
        server = {"version": api("/version"), "models": api("/v1/models")}
    else:
        # Only record version metadata. /props can also contain local model paths.
        props = api("/props")
        server = {"build_info": props.get("build_info"), "models": api("/v1/models")}
    results = []
    for case in cases:
        image = image_url if case.get("image") else None
        chat = {"messages": messages(case, image, image_url=True),
                "chat_template_kwargs": {"enable_thinking": False}}
        if case.get("tools"):
            chat["tools"] = case["tools"]
        row = {"id": case["id"]}
        if is_vllm:
            result = api("/v1/chat/completions", {
                **chat, "model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
                "logprobs": True, "top_logprobs": args.top_k, "return_token_ids": True,
                "return_tokens_as_token_ids": True, "seed": 0,
            })
            choice = result["choices"][0]
            row.update(
                input_ids=result.get("prompt_token_ids"),
                output_ids=choice.get("token_ids"),
                generated=choice["message"],
                finish_reason=choice["finish_reason"],
                logprobs=choice["logprobs"],
                usage=result.get("usage"),
            )
        else:
            rendered = api("/apply-template", chat)["prompt"]
            if image:
                # Keep the server marker in the request; it is random and adds no evidence to the capture.
                row["rendered"] = GGUF_MEDIA_MARKER.sub("<__media__>", rendered)
                prompt = {"prompt_string": rendered, "multimodal_data": [image_b64]}
            else:
                row["rendered"] = rendered
                prompt = api("/tokenize", {
                    "content": rendered, "add_special": True, "parse_special": True,
                })["tokens"]
                row["input_ids"] = prompt
            result = api("/completion", {
                "prompt": prompt, "n_predict": args.max_tokens, "temperature": -1,
                "seed": 0, "n_probs": args.top_k, "post_sampling_probs": False,
                "return_tokens": True, "cache_prompt": False,
            })
            row.update(
                output_ids=result["tokens"],
                generated=result["content"],
                finish_reason=result.get("stop_type"),
                logprobs=result.get("completion_probabilities"),
                prompt_token_count=result.get("tokens_evaluated"),
            )
        if not row["logprobs"]:
            raise ValueError(f"{args.engine}/{case['id']}: missing log probabilities")
        if not image and not row.get("input_ids"):
            raise ValueError(f"{args.engine}/{case['id']}: missing input token IDs")
        if row.get("output_ids") is None:
            raise ValueError(f"{args.engine}/{case['id']}: missing output token IDs")
        results.append(row)
    return server, results


def tensor(t):
    # BF16 elements convert exactly to float32 for JSON serialization.
    host = t.detach().cpu()
    return {
        "shape": list(host.shape), "dtype": str(host.dtype),
        "values": (host.float() if host.is_floating_point() else host).tolist(),
    }


def trace_prefill(model, inputs, steps, top_k):
    import torch

    trace = {"router": {}, "qsa_token_indices": {}, "hidden": {}, "gdn": {}}
    hooks = []

    def record(module, group, layer, select, *, with_kwargs=False):
        target = trace[group]

        def hook(_module, _args, *tail):
            target[str(layer)] = select(*tail)

        hooks.append(module.register_forward_hook(hook, with_kwargs=with_kwargs))

    for index, layer in enumerate(model.model.language_model.layers):
        record(layer.mlp.gate, "router", index, lambda out: {
            "logits": tensor(out[0][-1]), "weights": tensor(out[1][-1]),
            "indices": tensor(out[2][-1]),
        })
        if hasattr(layer, "self_attn"):
            record(layer.self_attn.indexer, "qsa_token_indices", index,
                   lambda out: tensor(out[0, -1]))
        elif index in (0, 2, 38):
            record(layer.linear_attn, "gdn", index, lambda kwargs, _out, layer_id=index: tensor(
                kwargs["cache"].get_recurrent_state(layer_id)
            ), with_kwargs=True)
        if index in (0, 2, 3, 39):
            record(layer, "hidden", index, lambda out: tensor(out[0, -1]))

    try:
        with torch.inference_mode():
            result = model(**inputs, use_cache=True, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()

    first_logits = result.logits[0, -1]
    logprobs, ids = first_logits.float().log_softmax(dim=-1).topk(top_k)
    token_ids = ids[:1].tolist()
    if steps > 1:
        with torch.inference_mode():
            generation = model.generate(
                **inputs, do_sample=False, max_new_tokens=steps, use_cache=True,
                return_dict_in_generate=True,
            )
        token_ids = generation.sequences[0, inputs["input_ids"].shape[-1]:].tolist()
        if not token_ids or token_ids[0] != ids[0].item():
            raise ValueError("the forward and generation chose different first tokens")
    trace.update(
        next_token_logits=tensor(first_logits),
        next_token_top_logprobs=[{"id": i, "logprob": p} for i, p in zip(
            ids.cpu().tolist(), logprobs.cpu().tolist()
        )],
        output_ids=token_ids,
    )
    return trace


def transformers_cases(args, cases):
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen4MoeForConditionalGeneration

    # The official checkpoint ships the tokenizer and processor as Python
    # modules. Their exact files were verified before this import is allowed.
    processor = AutoProcessor.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=True,
    )
    device = torch.device(args.device)
    model = None
    if args.engine == "transformers":
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            args.model_dir, local_files_only=True, dtype=torch.bfloat16,
            device_map=str(device), attn_implementation="eager",
        ).eval()
    metadata = {
        "torch": torch.__version__, "transformers": transformers.__version__,
        "torch_cuda": torch.version.cuda, "device": str(device) if model else None,
        "dtype": "bfloat16" if model else None,
    }
    results = []
    for case in cases:
        image = Image.open(io.BytesIO(image_png())).convert("RGB") if case.get("image") else None
        turns = messages(case, image)
        kwargs = {"add_generation_prompt": True, "enable_thinking": False}
        if case.get("tools"):
            kwargs["tools"] = case["tools"]
        rendered = processor.apply_chat_template(turns, tokenize=False, **kwargs)
        inputs = processor.apply_chat_template(
            turns, tokenize=True, return_dict=True, return_tensors="pt", **kwargs,
        )
        row = {"id": case["id"], "rendered": rendered, "input_ids": inputs["input_ids"][0].tolist()}
        if image:
            row["image_grid_thw"] = inputs["image_grid_thw"].tolist()
        if model is not None:
            row.update(trace_prefill(model, inputs.to(device), args.max_tokens, args.top_k))
        results.append(row)
    return metadata, results


def write_capture(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
        # Publish only a fully serialized capture and protect an existing fixture.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink()


def first_scores(engine, case):
    if engine == "transformers":
        entries = case["next_token_top_logprobs"]
    elif engine == "vllm":
        entries = case["logprobs"]["content"][0]["top_logprobs"]
        return {int(entry["token"].removeprefix("token_id:")): entry["logprob"]
                for entry in entries}
    else:
        entries = case["logprobs"][0]["top_logprobs"]
    return {entry["id"]: entry["logprob"] for entry in entries}


def compare(reference, candidate):
    for key in ("schema_version", "corpus_sha256", "image_sha256"):
        if reference[key] != candidate[key]:
            raise ValueError(f"captures differ in {key}")
    reference_ids = [case["id"] for case in reference["cases"]]
    other_cases = {case["id"]: case for case in candidate["cases"]}
    if len(set(reference_ids)) != len(reference_ids) or len(other_cases) != len(candidate["cases"]):
        raise ValueError("capture contains duplicate case IDs")
    if set(other_cases) != set(reference_ids):
        raise ValueError("captures contain different cases")
    results = []
    for case in reference["cases"]:
        other = other_cases[case["id"]]
        left_ids, right_ids = case.get("input_ids"), other.get("input_ids")
        same = None if left_ids is None or right_ids is None else left_ids == right_ids
        row = {"id": case["id"], "same_input_ids": same}
        if same and reference["engine"] != "tokenizer" and candidate["engine"] != "tokenizer":
            expected = first_scores(reference["engine"], case)
            actual = first_scores(candidate["engine"], other)
            common = sorted(expected.keys() & actual.keys())
            row.update(
                first_generated_id_matches=(case["output_ids"][0] == other["output_ids"][0]
                                            if case["output_ids"] and other["output_ids"] else None),
                top_k_reference=len(expected), top_k_candidate=len(actual),
                common_top_ids=common,
                max_abs_logprob_delta=max((abs(expected[i] - actual[i]) for i in common), default=None),
            )
        results.append(row)
    return {
        "reference": {"engine": reference["engine"], "model": reference["expected_model"]},
        "candidate": {"engine": candidate["engine"], "model": candidate["expected_model"]},
        "cases": results,
    }


def main():
    lock = json.loads(LOCK.read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="engine", required=True)
    verify = sub.add_parser("verify", help="hash local files against the frozen Hub inventory")
    verify.add_argument("repo", choices=lock["models"])
    verify.add_argument("model_dir", type=Path)
    verify.add_argument("paths", nargs="*")
    verify.add_argument("--quant", choices=GGUF_QUANTS, default=GGUF_QUANT)
    compare_command = sub.add_parser("compare", help="compare captures on identical token IDs")
    compare_command.add_argument("reference", type=Path)
    compare_command.add_argument("candidate", type=Path)
    for engine in ENGINES:
        command = sub.add_parser(engine)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--case", action="append", dest="cases")
        command.add_argument("--max-tokens", type=int, default=1)
        command.add_argument("--top-k", type=int, default=10)
        if engine in ("tokenizer", "transformers"):
            command.add_argument("--model-dir", type=Path, required=True)
            command.add_argument("--device", default="cuda:0")
        else:
            command.add_argument("--url", required=True)
            command.add_argument("--timeout", type=float, default=600)
            if engine == "vllm":
                command.add_argument("--model", default=FP8)
            else:
                command.add_argument("--quant", choices=GGUF_QUANTS, default=GGUF_QUANT)
                command.add_argument(
                    "--model-dir", type=Path, required=True,
                    help="verify the selected GGUF shards in this directory before capturing",
                )
                command.add_argument("--source-revision", help="revision of the serving binary")
    args = parser.parse_args()
    if args.engine == "compare":
        report = compare(json.loads(args.reference.read_bytes()), json.loads(args.candidate.read_bytes()))
        print(json.dumps(report, indent=2, allow_nan=False))
        return

    repo = args.repo if args.engine == "verify" else ENGINES[args.engine][1]
    quant = getattr(args, "quant", None)
    if repo == GGUF and quant in GGUF_MANIFESTS:
        model = json.loads(GGUF_MANIFESTS[quant].read_bytes())
    else:
        model = lock["models"][repo]

    if args.engine == "verify":
        paths = args.paths
        if not paths:
            paths = (gguf_shards(model, quant) + ["mmproj-F16.gguf"] if repo == GGUF
                     else [entry["path"] for entry in model["artifacts"]])
        print(json.dumps(verify_files(model, args.model_dir, paths), indent=2))
        return
    if args.max_tokens < 1 or not 1 <= args.top_k <= 20:
        parser.error("--max-tokens must be positive and --top-k must be between 1 and 20")
    if args.out.exists():
        parser.error(f"{args.out} already exists")

    raw_cases = CORPUS.read_bytes()
    cases = json.loads(raw_cases)
    if args.cases:
        unknown = set(args.cases) - {case["id"] for case in cases}
        if unknown:
            parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in args.cases]

    source = ENGINES[args.engine][0]
    expected_model = {"repo": repo, "revision": model["revision"]}
    verified = []
    if args.engine in ("tokenizer", "transformers"):
        paths = [entry["path"] for entry in model["artifacts"]
                 if "/" not in entry["path"] and entry["path"] not in ("README.md", "LICENSE")]
        if args.engine == "tokenizer":
            paths = [path for path in paths if not path.endswith((".safetensors", ".index.json"))]
        verified = verify_files(model, args.model_dir, paths)
        metadata, results = transformers_cases(args, cases)
    else:
        if repo == GGUF:
            expected_model["quant"] = quant
            expected_model["shards"] = gguf_shards(model, quant)
            verified = verify_files(model, args.model_dir, expected_model["shards"])
            if any(case.get("image") for case in cases):
                verified += verify_files(model, args.model_dir, ["mmproj-F16.gguf"])
        else:
            expected_model["served_name"] = args.model
        metadata, results = http_cases(args, cases)

    write_capture(args.out, {
        "schema_version": 1,
        "engine": args.engine,
        "expected_source_revision": getattr(args, "source_revision", None) or lock["sources"][source],
        "expected_model": expected_model,
        "verified_files": verified,
        "python": platform.python_version(),
        "runtime": metadata,
        "corpus_sha256": hashlib.sha256(raw_cases).hexdigest(),
        "image_sha256": hashlib.sha256(image_png()).hexdigest(),
        "settings": {"max_tokens": args.max_tokens, "top_k": args.top_k, "thinking": False},
        "cases": results,
    })


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"Qwen4 oracle: {error}")
