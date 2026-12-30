"""Check Qwen4-35B against independently captured llama.cpp token IDs."""

import argparse
import json
import math
import os
import re
import subprocess
import tempfile
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/diagnostics/qwen4-35b-llamacpp-ud-q8-k-xl.json"
VOCAB_SIZE = 248_320


def dump_tokens(ds4, model, *args):
    command = [str(ds4), "-m", str(model), "--dump-tokens", *args]
    stdout = subprocess.check_output(command, text=True, encoding="utf-8")
    return json.loads(stdout.splitlines()[0])


def check_tokenization(ds4, model, directory):
    text = "<|im_start|>user"
    rendered = dump_tokens(ds4, model, "-p", text)
    literal = dump_tokens(ds4, model, "--raw", "-p", text)
    assert rendered[:1] == [248_045]
    assert 248_045 not in literal

    alternate = directory / "backbone.gguf"
    alternate.symlink_to(model)
    shard = model.with_name(model.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))
    assert dump_tokens(ds4, alternate, "--ple", str(shard), "--raw", "-p", text) == literal


def check_loader_rejections(ds4, model, directory, retired_model):
    shard = model.with_name(model.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))
    incomplete = directory / "incomplete-00001-of-00002.gguf"
    incomplete.symlink_to(model)
    cases = [
        (shard, "open the first GGUF shard"),
        (incomplete, "cannot read Qwen4 PLE shard"),
    ]
    if retired_model:
        cases.append((retired_model, "requires Q8_0 routed experts"))
    for path, error in cases:
        result = subprocess.run(
            [str(ds4), "-m", str(path), "--inspect"], capture_output=True, text=True, check=False
        )
        assert result.returncode and error in result.stderr, (path, result.stderr)


def check_ud_nextn(ds4, model, directory):
    result = subprocess.run(
        [str(ds4), "--cuda", "-m", str(model), "--qwen4-35b-mtp-experimental",
         "--ctx", "4096", "--prefill-chunk", "32", "-p", "OK", "-n", "1"],
        env={**os.environ, "DS4_LOCK_FILE": str(directory / "nextn.lock")},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "BF16 embedded NextN active" in result.stderr, result.stderr


def check_ud_placement(log):
    # The pinned 40-layer trunk has uniform Q8_0 triplets. Including the
    # inactive BF16 draft would increase the dense total and halve the lower bound.
    cache = re.search(r"Qwen VRAM cache [^\n]*fixed_weights=([\d.]+) GiB [^\n]*"
                      r"complete_expert_capacity=(\d+)\.\.(\d+)", log)
    assert cache, log
    assert cache[1] == f"{4_679_062_016 / 2**30:.2f}", cache[0]
    assert cache[2] == cache[3], cache[0]


def capture(ds4, model, prompt_path, context, chunk, runtime, *, options):
    env = {
        **os.environ,
        "DS4_LOCK_FILE": str(prompt_path.with_suffix(".lock")),
        "DS4_CUDA_QWEN4_TIERED_CACHE": "1",
        "DS4_CUDA_QWEN4_PLE_PINNED": "1",
        "DS4_CUDA_QWEN4_PREFILL_RING": "0",
        "DS4_QWEN4_ENGRAM_MODE": "pread",
        **runtime,
    }
    env.pop("DS4_CLI_FORCE_SESSION", None)
    command = [str(ds4), "--cuda", "--no-mtp", "-m", str(model), "--ctx", str(context),
               "--prefill-chunk", str(chunk), "--nothink", "--temp", "0",
               "--prompt-file", str(prompt_path), *options]
    result = subprocess.run(command, env=env, text=True, encoding="utf-8", capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"ds4 exited with status {result.returncode}:\n{result.stderr}")
    return result


def compare_storage(ds4, model, prompt, case, directory, chunk, *, all_modes):
    reference = None
    modes = [
        ("pread", {}),
        ("mmap", {"DS4_QWEN4_ENGRAM_MODE": "mmap", "DS4_CUDA_QWEN4_PLE_PINNED": "0"}),
        ("cached", {"DS4_QWEN4_ENGRAM_MODE": "cached", "DS4_CUDA_NO_DIRECT_IO": "1",
                    "DS4_CUDA_QWEN4_EXPERT_CACHE_MB": "512"}),
        ("ring", {"DS4_CUDA_QWEN4_EXPERT_POLICY": "stable", "DS4_CUDA_QWEN4_PREFILL_RING": "1",
                  "DS4_CUDA_QWEN4_EXPERT_CACHE_MB": "512"}),
    ]
    for label, runtime in (modes if all_modes else modes[:1]):
        output = directory / f"{case['id']}-{label}.json"
        capture(ds4, model, prompt, 4096, chunk, runtime, options=["--dump-logits", str(output)])
        record = json.loads(output.read_bytes())
        assert record["prompt_tokens"] == len(case["input_ids"]), label
        assert record["argmax_token"]["id"] == case["output_ids"][0], label
        logits = record["logits"]
        assert len(logits) == VOCAB_SIZE and all(x is not None and math.isfinite(x) for x in logits), label
        encoded = array("f", logits).tobytes()
        if reference is None:
            reference = encoded
        else:
            assert encoded == reference, f"{label}: storage residency changed the logits"


def write_prompt(ds4, model, case, directory):
    prompt = directory / f"{case['id']}.txt"
    prompt.write_text(case["rendered"], encoding="utf-8")
    assert dump_tokens(ds4, model, "--prompt-file", str(prompt)) == case["input_ids"]
    return prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ds4", type=Path, default=ROOT / "ds4")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--retired-model", type=Path, help="check the Q8 loader rejects this Q6 backbone")
    parser.add_argument("--sparse", action="store_true", help="also run the 2856-token QSA case")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_bytes())
    quant = reference["expected_model"]["quant"]
    cases = {case["id"]: case for case in reference["cases"]}
    short = cases["italian"]

    with tempfile.TemporaryDirectory(prefix="qwen4-35b-") as directory:
        folder = Path(directory)
        ds4 = args.ds4.resolve()
        model = args.model.resolve()
        check_tokenization(ds4, model, folder)
        check_loader_rejections(ds4, model, folder, args.retired_model)
        if quant == "UD-Q8_K_XL":
            check_ud_nextn(ds4, model, folder)
        prompt = write_prompt(ds4, model, short, folder)
        compare_storage(ds4, model, prompt, short, folder, 32, all_modes=True)

        greedy = capture(ds4, model, prompt, 4096, 32, {}, options=["-n", "2"])
        assert "Qwen VRAM cache ctx=4096 prefill=32 " in greedy.stderr
        if quant == "UD-Q8_K_XL":
            check_ud_placement(greedy.stderr)
        assert greedy.stdout.strip() == short["generated"].strip()

        output = folder / "decode.json"
        capture(ds4, model, prompt, 4096, 32, {}, options=["-n", "2", "--dump-logprobs", str(output)])
        steps = json.loads(output.read_bytes())["steps"]
        assert [step["selected"]["id"] for step in steps] == short["output_ids"]
        print(f"Qwen4 {quant} CLI tokenization, greedy prefill/decode and storage parity passed.")

        if args.sparse:
            case = cases["qsa-over-budget"]
            prompt = write_prompt(ds4, model, case, folder)
            compare_storage(ds4, model, prompt, case, folder, 256, all_modes=False)
            print(f"Qwen4 {quant} sparse prefill matches the frozen greedy token.")


if __name__ == "__main__":
    main()
