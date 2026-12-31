"""Replay the route-only SSD-L kernel against the pre-change CPU code.
Run at the repo root. Arguments are a scratch directory and the SSD-L pack.
"""
import csv
import ctypes as c
import hashlib
from pathlib import Path
import subprocess
import sys
import time

BASE = "f90b76ae2851136a1f18d34867ff1af24e27bcf9"
FLAGS = ("-I. -O3 -march=native -g -Wall -Wextra -std=c99 "
         "-funsafe-math-optimizations -fno-finite-math-only -ffp-contract=off").split()
S = 40 * 256
ROW = 40 * 8


class History(c.Structure):
    _fields_ = [("routes", c.c_uint8 * (201 * ROW)),
                ("valid", c.c_uint8 * 201),
                ("normalized", c.c_float * (201 * 40 * 64))]


def build(folder, label, src):
    lib = folder / f"{label}.so"
    subprocess.run(["cc", *FLAGS, "-shared", "-fPIC", src, "-lm", "-o", lib], check=True)
    return c.CDLL(str(lib))


def check_queries(kernel, ref, weights, routes, visible):
    # Sparse and duplicate queries exercise both paths for the boundary logit.
    features = (c.c_float * (51 * 4 * 2048))()
    for i in range(len(features)):
        features[i] = ((i * 13) % 521 - 260) / 256
    depth = (c.c_uint8 * 51)(*(i % 5 for i in range(51)))
    query = (c.c_uint * 9)(120, 1, 8, 8, 17, 72, 81, 5, 65)
    out = (c.c_float * (len(query) * S))()
    args = (weights, c.c_size_t(len(weights)), routes, visible, features, depth,
            query, c.c_size_t(len(query)), out)
    assert ref.ds4_qwen4_mamba_score(*args)
    expected = bytes(out)
    assert kernel.ds4_qwen4_mamba_score(*args)
    assert bytes(out) == expected
    print("MTP logits", hashlib.sha256(expected).hexdigest(), file=sys.stderr)


def main():
    folder = Path(sys.argv[1]).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    pack = Path(sys.argv[2]).read_bytes()[8:]
    weights = (c.c_float * (len(pack) // 4)).from_buffer_copy(pack)
    old = subprocess.check_output(["git", "show", f"{BASE}:ds4_qwen4_mamba.c"]).decode()
    assert old.count("HORIZON = 120") == 1
    kernel = build(folder, "new", "ds4_qwen4_mamba.c")
    results = csv.writer(sys.stdout, lineterminator="\n")
    results.writerow("rows,blocks,mode,iteration,ms,sha256".split(","))
    for blocks in (15, 1, 2, 4):
        # Only the query limit and count change. All learned offsets stay frozen.
        src = folder / f"reference-{blocks}.c"
        src.write_text(old.replace("HORIZON = 120", f"HORIZON = {blocks * 8}"))
        ref = build(folder, f"ref-{blocks}", src)
        for rows in (53, 201):
            visible = (c.c_uint8 * 201)(*([0] * (201 - rows) + [1] * rows))
            routes = (c.c_uint8 * (201 * ROW))()
            scratch = (c.c_float * (blocks * 8 * S))()
            out = (c.c_float * (blocks * S))()
            args = (weights, c.c_size_t(len(weights)), routes, visible, scratch, out)
            history = History()
            for offset in (0, 8, 11, 0):
                for i in range(len(routes)):
                    routes[i] = ((i // ROW + offset) * 17 + (i % ROW) * 3) % 256
                origin = c.c_uint32(201 + offset)
                assert ref.ds4_qwen4_mamba_reuse(*args)
                expected = bytes(out)
                assert kernel.ds4_qwen4_mamba_reuse_window(*args, blocks, c.byref(history), origin)
                assert bytes(out) == expected, (blocks, rows, offset)
            if blocks == 15:
                check_queries(kernel, ref, weights, routes, visible)
            digest = hashlib.sha256(expected).hexdigest()
            for it in range(-2, 10):
                for mode in (("old", "new", "cached") if it % 2 else ("cached", "new", "old")):
                    cache = c.byref(history) if mode == "cached" else None
                    start = time.perf_counter_ns()
                    if mode == "old":
                        ok = ref.ds4_qwen4_mamba_reuse(*args)
                    elif blocks == 15 and mode == "new":
                        ok = kernel.ds4_qwen4_mamba_reuse(*args)
                    else:
                        ok = kernel.ds4_qwen4_mamba_reuse_window(*args, blocks, cache, origin)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    assert ok and bytes(out) == expected, (mode, blocks, rows)
                    if it >= 0:
                        results.writerow((rows, blocks, mode, it, elapsed, digest))


if __name__ == "__main__":
    main()
