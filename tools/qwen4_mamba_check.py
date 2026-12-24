#!/usr/bin/env python3
"""Compare the native-format SSD-L weights against the training implementation.

Add the original mtp_training directory and this repo's tools to PYTHONPATH.
The trace is an existing DS4BULK1 validation shard.
"""

import argparse
import ctypes
import hashlib
import time
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import torch

from dati.bulk import records
from qwen4_mamba_export import tensor_shapes
from qwen4_mamba_reference import forecast, rank_experts
from routing120.data import frequency
from routing120.models import Forecaster


def native_forecast(library, weights):
    score = ctypes.CDLL(str(library.resolve())).ds4_qwen4_mamba_score
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    u32 = np.ctypeslib.ndpointer(dtype=np.uintc, flags="C_CONTIGUOUS")
    score.argtypes = [f32, ctypes.c_size_t, u8, u8, f32, u8, u32, ctypes.c_size_t, f32]
    score.restype = ctypes.c_int
    flat = np.concatenate([weights[name].ravel() for name in tensor_shapes()])

    def predict(routes, visible, features, depths, horizons):
        h = horizons.astype(np.uintc)
        output = np.empty((len(h), 40, 256), dtype=np.float32)
        ok = score(flat, flat.size, routes, visible.astype(np.uint8),
                   features[-51:].astype(np.float32), depths[-51:].astype(np.uint8),
                   h, h.size, output)
        if ok != 1:
            raise RuntimeError("The native predictor rejected the fixture")
        return output

    return predict


def main():
    parser = argparse.ArgumentParser(description="Cross-check the exported SSD-L predictor")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--trace-sha256", required=True)
    parser.add_argument("--native-library", type=Path)
    args = parser.parse_args()
    with args.trace.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != args.trace_sha256:
            parser.error("Unexpected trace SHA-256")
    torch.set_num_threads(3)
    weights = load_file(args.bundle)
    native = native_forecast(args.native_library, weights) if args.native_library else None
    chk = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = Forecaster(chk["config"]).eval()
    model.load_state_dict(chk["model"])
    horizons = np.array([1, 8, 9, 20, 32, 63, 64, 65, 81, 119, 120])
    tolerable_absolute_error = 2e-4
    timings = []
    max_diff = 0.0
    differing_ids = 0
    total_pairs = 0
    _, route, _, _, feature, depth = next(x for x in records(args.trace, check=True) if len(x[3]) >= 201)
    for seen, mtp_depth, early, holes in [
        (0, 0, False, False), (1, 0, True, False), (1, 1, False, False),
        (5, 2, False, False), (20, 4, True, False), (50, 2, False, False),
        (51, 4, False, True), (200, 1, False, False), (201, 4, False, False),
    ]:
        r = np.zeros((201, 40, 8), dtype=np.uint8)
        rm = np.zeros(201, dtype=np.bool_)
        g = np.zeros((201, 4, 2048), dtype=np.float16)
        d = np.zeros(201, dtype=np.int32)
        if seen:
            r[-seen:] = route[:seen]
            rm[-seen:] = True
        n = min(seen, 51)
        if n:
            g[-n:] = feature[seen - n:seen]
            d[-n:] = depth[seen - n:seen].clip(max=mtp_depth)
        if early:
            d[-1] = 0
        if holes:
            rm[-4] = False
            d[-8] = 0
        index = torch.arange(201).unsqueeze(0)
        mask = torch.from_numpy(rm[None])
        ids = torch.from_numpy(r.astype(np.int64))
        counts, latest = frequency(ids, index, mask)
        # Training encodes a valid padded row everywhere and masks it afterwards.
        # The independent reference skips those projections completely.
        data = dict(g=torch.from_numpy(g), depth=torch.from_numpy(d.clip(min=1)),
                    route=ids, weight=None, index=index, rm=mask,
                    mm=torch.from_numpy(d[None] > 0), counts=counts, latest=latest)
        with torch.inference_mode():
            expected = model(data, torch.from_numpy(horizons[None]), 120)[0].numpy()
        t0 = time.perf_counter()
        actual = native(r, rm, g, d, horizons) if native else forecast(weights, r, rm, g, d, horizons)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        timings.append(elapsed_ms)
        np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
        finite = np.isfinite(actual)
        diff = np.abs(actual[finite] - expected[finite]).max()
        max_diff = max(max_diff, diff)
        low, high = rank_experts(actual, 32), rank_experts(expected, 32)
        mismatch = np.count_nonzero(np.sort(low, axis=-1) != np.sort(high, axis=-1))
        total_pairs += len(horizons) * 40
        differing_ids += mismatch
        print(f"history={seen:3} depth={mtp_depth} early={int(early)} holes={int(holes)} "
              f"max_abs={diff:.8g} top32_set_diff={mismatch} reference_ms={elapsed_ms:.2f}", flush=True)
        assert diff <= tolerable_absolute_error
        if mismatch:
            scores = np.take_along_axis(expected, high, axis=-1)
            near_cutoff = np.take_along_axis(expected, low, axis=-1).min(-1)
            assert np.all(scores[..., -1] - near_cutoff <= 2 * tolerable_absolute_error)
    print(f"max_abs={max_diff:.8g} top32 differing IDs={differing_ids} of {total_pairs * 32} "
          f"median_reference_ms={np.median(timings):.2f}")


if __name__ == "__main__":
    main()
