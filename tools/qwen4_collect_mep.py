#!/usr/bin/env python3
"""Sample public prompts and collect bounded, resumable Qwen4 MTP shards."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import struct
from qwen4_mep4_format import CYCLE, FUTURE, STEPS, paired_mtp4
import subprocess
import time
import urllib.request

import numpy as np

HEADER = struct.Struct("<8s6I")
U32 = struct.Struct("<I")
DIM, LAYERS, EXPERTS, TOP_K = 2048, 40, 256, 8
ROW_BYTES = 8 + LAYERS * TOP_K + 2 * DIM
SOURCES = {
    "chat": ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a",
             "data/train_sft-", ["prompt", "prompt_id"], "MIT", 45),
    "code": ("deepmind/code_contests", "802411c3010cb00d1b05bad57ca77365a3c699d6",
             "data/train-", ["description", "name", "source", "cf_contest_id", "cf_index"], "CC-BY-4.0", 35),
    "math": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
             "main/train-", ["question"], "MIT", 20),
}


def request(url, headers=None):
    for attempt in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=45)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


class RangedParquet(io.RawIOBase):
    """Read only the footer and selected columns from a pinned Parquet shard."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        with request(url, {"Range": "bytes=0-0"}) as response:
            if response.status != 206:
                raise ValueError(f"{url} does not serve byte ranges")
            self.size = int(response.headers["Content-Range"].split("/")[-1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError("negative seek")
        self.position = base + offset
        return self.position

    def read(self, length=-1):
        stop = self.size if length < 0 else min(self.position + length, self.size)
        if stop <= self.position:
            return b""
        with request(self.url, {"Range": f"bytes={self.position}-{stop - 1}"}) as response:
            expected_range = f"bytes {self.position}-{stop - 1}/{self.size}"
            if response.status != 206 or response.headers["Content-Range"] != expected_range:
                raise ValueError(f"server returned a different byte range for {self.url}")
            data = response.read()
        if len(data) != stop - self.position:
            raise ValueError(f"truncated byte range for {self.url}")
        self.position = stop
        return data


def stream_prompts(domain, seed):
    import pyarrow.parquet as pq

    repo, rev, prefix, columns, _, _ = SOURCES[domain]
    with request(f"https://huggingface.co/api/datasets/{repo}/revision/{rev}") as response:
        files = [entry["rfilename"] for entry in json.load(response)["siblings"]]
    names = sorted(name for name in files if name.startswith(prefix) and name.endswith(".parquet"))
    rng = random.Random(f"{seed}:{domain}")
    rng.shuffle(names)
    seen = set()
    for name in names:
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
        with RangedParquet(url) as remote:
            parquet = pq.ParquetFile(remote, pre_buffer=False)
            groups = list(range(parquet.num_row_groups))
            rng.shuffle(groups)
            for group in groups:
                records = parquet.read_row_group(group, columns=columns, use_threads=False).to_pylist()
                rng.shuffle(records)
                for record in records:
                    if domain == "code" and record["source"] != 2:
                        continue
                    text = record[columns[0]].strip()
                    if not text or len(text.encode()) > 12000:
                        continue
                    key = hashlib.sha256(re.sub(r"\s+", " ", text.casefold()).encode()).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key)
                    if domain == "code":
                        ident = f'{record["cf_contest_id"]}:{record["cf_index"]}'
                    elif domain == "chat":
                        ident = record["prompt_id"]
                    else:
                        ident = key
                    group_id = f"{domain}:{ident}"
                    bucket = int(hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest()[:8], 16) % 100
                    yield {"id": group_id, "domain": domain, "hash": key, "text": text,
                           "split": "train" if bucket < 80 else "val" if bucket < 90 else "test"}


def records(path, *, validate=False):
    """Yield zero-copy slices backed by a read-only mapping of one native shard."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    if len(data) < HEADER.size:
        raise ValueError(f"{path}: missing header")
    magic, version, dim, layers, experts, top_k, feature = HEADER.unpack_from(data)
    if (magic, version, dim, layers, experts, top_k) != (b"DS4MEP1\0", 1, DIM, LAYERS, EXPERTS, TOP_K) or feature not in (0, 1):
        raise ValueError(f"{path}: invalid header")
    offset = HEADER.size

    def take(dtype, shape):
        nonlocal offset
        size = np.dtype(dtype).itemsize * int(np.prod(shape))
        if offset + size > len(data):
            raise ValueError(f"{path}: truncated array")
        values = np.ndarray(shape, dtype=dtype, buffer=data, offset=offset)
        offset += size
        return values

    while offset < len(data):
        rows = int(take("<u4", (1,))[0])
        if rows > 1024:
            raise ValueError(f"{path}: invalid row count {rows}")
        tokens = take("<i4", (rows,))
        routes = take("u1", (rows, LAYERS, TOP_K))
        drafts = take("<i4", (rows,)) if feature else None
        hidden = take("<f2", (rows, DIM)) if feature else None
        if validate:
            ordered = np.sort(routes, axis=-1)
            if np.any(ordered[..., 1:] == ordered[..., :-1]) or np.any(tokens < 0):
                raise ValueError(f"{path}: invalid committed token or repeated expert")
            if feature and (np.any(drafts[:-1] < 0) or not np.isfinite(hidden).all()):
                raise ValueError(f"{path}: invalid proposal or hidden")
        yield tokens, routes, drafts, hidden


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def prompt_file(path, prompts):
    with path.open("wb") as file:
        for prompt in prompts:
            raw = prompt["text"].encode()
            file.write(U32.pack(len(raw)))
            file.write(raw)


def collect(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("DS4_QWEN4_MEP4_OUT", None)
    env.update(DS4_QWEN4_GPU="1", DS4_CUDA_QWEN4_TIERED_CACHE="1",
               DS4_CUDA_WEIGHT_CACHE_LIMIT_GB="auto", DS4_CUDA_QWEN4_RAM_CACHE_MB="auto",
               DS4_CUDA_QWEN4_EXPERT_POLICY="recent128",
               DS4_QWEN4_MEP_THINK=str(int(args.think)),
               DS4_QWEN4_MEP_REFERENCE="0")
    manifest = out / "manifest.json"
    provenance = {
        "seed": args.seed, "thinking": args.think, "tokens_per_request": args.tokens,
        "model": [{"name": p.name, "bytes": p.stat().st_size, "sha256": digest(p)}
                  for p in (args.model, args.shard2)],
        "binary_sha256": digest(args.binary),
        "sources": {key: {"repo": s[0], "revision": s[1], "license": s[4], "quota": s[5]}
                    for key, s in SOURCES.items()},
    }
    if args.mtp4:
        provenance["mtp4"] = {"steps": STEPS, "committed_horizon": FUTURE}
    state = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {
        "format": 2 if args.mtp4 else 1, "provenance": provenance, "shards": [],
    }
    if state["provenance"] != provenance:
        raise ValueError("resume requires the original model, binary and sampling settings")
    counts = dict.fromkeys(SOURCES, 0)
    seen = set()
    seen_hashes = set()
    for entry in state["shards"]:
        if digest(out / entry["file"]) != entry["sha256"]:
            raise ValueError(f"checksum mismatch for {entry['file']}")
        if args.mtp4:
            if digest(out / entry["mtp4_file"]) != entry["mtp4_sha256"]:
                raise ValueError(f"checksum mismatch for {entry['mtp4_file']}")
            counts[entry["domain"]] += entry["origins"]
        else:
            counts[entry["domain"]] += entry["rows"]
        seen.update(item["id"] for item in entry["sequences"])
        seen_hashes.update(item["hash"] for item in entry["sequences"])
    if args.mtp4:
        pending_names = ("pending.mep", "pending.mtp4", "pending.prompts", "pending-plan.json")
        leftovers = [out / name for name in pending_names if (out / name).exists()]
        if leftovers:
            archive = out / f"interrupted-{time.time_ns()}"
            archive.mkdir()
            for item in leftovers:
                item.replace(archive / item.name)
            print(f"Preserved unfinished shard inputs and output in {archive}", flush=True)
    target = {key: args.rows * s[5] // 100 for key, s in SOURCES.items()}
    streams = {key: stream_prompts(key, args.seed) for key in SOURCES}
    print(f"Starting with {counts}, target {target}", flush=True)

    while any(counts[key] < target[key] for key in counts):
        key = max(counts, key=lambda source: (target[source] - counts[source]) / max(target[source], 1))
        if counts[key] >= target[key]:
            break
        pending = out / "pending.mep"
        prompt_path = out / "pending.prompts"
        pending_mtp4 = out / "pending.mtp4"
        # Inputs and an uncommitted shard occupy space at the same time.
        existing = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
        metadata_copy = manifest.stat().st_size if manifest.exists() else 0
        # New prompt text can be written twice, once in the binary input and once in JSON.
        maximum = args.tokens * ROW_BYTES + 2 * 12004 + U32.size + 2048
        if args.mtp4:
            maximum += FUTURE * ROW_BYTES + (args.tokens + FUTURE) * LAYERS * TOP_K * 2
            maximum += args.tokens * CYCLE.itemsize + 14000
        batch_limit = min(args.batch, 2) if args.mtp4 and not state["shards"] else args.batch
        jobs = min(batch_limit, (args.max_bytes - existing - metadata_copy - 1024 * 1024) // maximum,
                   (target[key] - counts[key] + args.tokens - 1) // args.tokens)
        if jobs < 1:
            print("Reached the disk budget", flush=True)
            break
        prompts = []
        for prompt in streams[key]:
            if prompt["id"] in seen or prompt["hash"] in seen_hashes:
                continue
            seen.add(prompt["id"])
            seen_hashes.add(prompt["hash"])
            prompts.append(prompt)
            if len(prompts) == jobs:
                break
        if not prompts:
            raise ValueError(f"exhausted {key} before reaching {target[key]} rows")
        prompt_file(prompt_path, prompts)
        env.update(DS4_QWEN4_MEP_INPUT=str(prompt_path), DS4_QWEN4_MEP_OUT=str(pending),
                   DS4_QWEN4_MEP_TOKENS=str(args.tokens))
        if args.mtp4:
            write_json(out / "pending-plan.json", {"domain": key, "prompts": prompts})
            env["DS4_QWEN4_MEP4_OUT"] = str(pending_mtp4)
        subprocess.run([str(args.binary), "--cuda", "-m", str(args.model), "--no-mtp",
                        "--ctx", "4096", "--prefill-chunk", "128",
                        "--first-token-test", "-p", "mep"], env=env, check=True)
        base_records = records(pending, validate=True)
        if args.mtp4:
            sizes = [(len(base[0]), len(side[1])) for base, side in paired_mtp4(base_records, pending_mtp4)]
        else:
            sizes = [(len(tokens), 0) for tokens, _, _, _ in base_records]
        if len(sizes) != len(prompts):
            raise ValueError("prompt/shard length mismatch")
        stem = f"trace-{len(state['shards']):05}"
        filename = f"{stem}.mep"
        entry = {"file": filename, "domain": key, "rows": sum(rows for rows, _ in sizes),
                 "sha256": digest(pending),
                 "sequences": [dict(item, rows=rows) for item, (rows, _) in zip(prompts, sizes)]}
        if args.mtp4:
            entry["origins"] = sum(origins for _, origins in sizes)
            entry["mtp4_file"] = f"{stem}.mtp4"
            entry["mtp4_sha256"] = digest(pending_mtp4)
            for record, (_, origins) in zip(entry["sequences"], sizes):
                record["future40_origins"] = origins
            pending_mtp4.replace(out / entry["mtp4_file"])
        pending.replace(out / filename)
        state["shards"].append(entry)
        write_json(manifest, state)
        prompt_path.unlink()
        if args.mtp4:
            (out / "pending-plan.json").unlink()
        counts[key] += entry["origins"] if args.mtp4 else entry["rows"]
        unit = "origins with 40 labels" if args.mtp4 else "rows"
        print(f"Collected {sum(counts.values()):,} {unit} {counts}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--model", required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--shard2", required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=750000, help="target rows or complete MTP4 origins")
    parser.add_argument("--mtp4", action="store_true", help="capture four draft states and forty committed horizons")
    parser.add_argument("--tokens", type=int, default=256, choices=range(32, 1025), metavar="32..1024")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--max-bytes", type=int, default=5_000_000_000)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--think", action="store_true")
    args = parser.parse_args()
    if args.rows < 100 or args.batch < 1 or args.max_bytes < 2 * 1024 * 1024:
        parser.error("need at least 100 rows, a positive batch and 2 MiB of space")
    if args.mtp4 and args.tokens > 1024 - FUTURE:
        parser.error("MTP4 collection requires room for the 40-token tail")
    collect(args)


if __name__ == "__main__":
    main()
