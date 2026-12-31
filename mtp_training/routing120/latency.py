"""Batch-one offline ranking latency, using confirmed history already on device."""

import time

import numpy as np
import torch

from .data import frequency
from .metrics import LARGE_KS, autocast
from .reference import ordered_experts, ranking


@torch.inference_mode()
def latency(model, data, weighted, repeats=32):
    model.eval()
    device = data.device
    for slab, start, n in data.batches("val", 64):
        valid = torch.where(slab.age[start : start + n] >= 200)[0]
        if len(valid):
            start += int(valid[0])
            break
    else:
        return None
    args = slab.inputs(start, 1, False, weighted=weighted)[0]
    prior = data.prior()

    def measure(f):
        for _ in range(3):
            f()

        def sync():
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        sync()
        timings = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            f()
            sync()
            timings.append((time.perf_counter_ns() - start) / 1e6)
        return {
            "p50": float(np.median(timings)),
            "p95": float(np.percentile(timings, 95)),
            "raw_ms": timings,
        }

    results = {}
    for k in LARGE_KS:

        def reference(k=k):
            return ranking(args, prior, k)

        result = {"classic": measure(reference), "net": {}}
        with autocast(device):
            for size in (1, 8, 32, 64, 120):
                h = torch.arange(1, size + 1, device=device)[None]

                def predict(h=h, size=size, k=k):
                    counts, latest = frequency(args["route"], args["index"], args["rm"])
                    return ordered_experts(
                        model(dict(args, counts=counts, latest=latest), h, size), k
                    )

                result["net"][str(size)] = measure(predict)
        results[str(k)] = result
    # Retain the original Top 32 fields for older consumers.
    return dict(results["32"], by_k=results)
