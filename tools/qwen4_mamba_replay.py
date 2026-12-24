#!/usr/bin/env python3
"""Replay Qwen4 MoE prefetch opportunities with bounded copy time and staging.

A window shares one deadline per layer. Transfer rates and compute lead time
are explicit assumptions. The report measures traffic and coverage in this
model, without estimating end-to-end CUDA latency.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from dati.bulk import records
from qwen4_mamba_reference import forecast, rank_experts

MIB = 1024**2
LAYERS = 40
HORIZONS = np.array([8, 16, 24, 32, 48, 64, 80, 96, 104, 112, 120])


def probabilities(logits):
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def observed_prefix(routes, features, depths, length, weights):
    route = np.zeros((201, LAYERS, 8), dtype=np.uint8)
    visible = np.zeros(201, dtype=np.bool_)
    depth = np.zeros(201, dtype=np.int32)
    feature = np.zeros((201, 4, 2048), dtype=np.float16)
    route[-length:] = routes[:length]
    visible[-length:] = True
    feature[-length:] = features[:length]
    depth[-length:] = depths[:length]

    classic = 16 * weights["prior"].copy()
    layers = np.arange(LAYERS)[:, None]
    for age in range(length):
        classic[layers, route[-1 - age]] += np.exp2(-age / 64) + 2 * np.exp2(-age / 4)
    baseline = probabilities(np.log(classic))
    mtp = probabilities(forecast(weights, route, visible, feature, depth, HORIZONS))
    masked = probabilities(forecast(weights, route, visible, feature, np.zeros_like(depth), HORIZONS))
    return baseline, masked, mtp


def demand_mask(routes):
    mask = np.zeros((LAYERS, 256), dtype=np.bool_)
    for layer in range(LAYERS):
        mask[layer, routes[:, layer, :].ravel()] = True
    return mask


def replay_prefetch(ranking, demand, resident, *, layer_ms, overhead_ms, ssd_ms, h2d_ms,
                    max_candidates, capacity, admission, ram_only):
    """Schedule one candidate at a time, keeping in-flight bytes until use."""
    stats = Counter()
    pending = []
    ssd_free = h2d_free = overhead_ms
    stats["baseline_misses"] = int((demand & ~resident).sum())
    for layer in range(LAYERS):
        deadline = (layer + 1) * layer_ms
        accepted = 0
        for expert in rank_experts(ranking[layer], 256):
            if ranking[layer, expert] <= 0:
                break
            if resident[layer, expert]:
                continue
            if accepted >= max_candidates:
                break
            start = ssd_free
            pending = [end for end in pending if end > start]
            if len(pending) >= capacity:
                # The next staging region becomes available after consumption.
                if admission:
                    break
                start = min(pending)
                pending = [end for end in pending if end > start]
            ssd_done = start + ssd_ms
            device_done = max(ssd_done, h2d_free) + h2d_ms
            ready = ssd_done if ram_only else device_done
            if admission and ready > deadline:
                break
            accepted += 1
            ssd_free = ssd_done
            if not ram_only:
                h2d_free = device_done
            pending.append(max(ready, deadline))
            stats["submitted"] += 1
            if demand[layer, expert]:
                stats["needed"] += 1
                if ready <= deadline:
                    stats["on_time"] += 1
                else:
                    stats["late"] += 1
            else:
                stats["unused"] += 1
    return stats


def evaluate(args):
    with args.trace.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != args.trace_sha256:
            raise ValueError("Unexpected validation trace SHA-256")
    weights = load_file(args.bundle)
    capacity = int(args.staging_mib * MIB) // args.expert_bytes
    if not capacity:
        raise ValueError("Staging cannot fit one full expert")
    ssd_ms = args.expert_bytes / (args.ssd_mib_ms * MIB * args.copy_fraction)
    h2d_ms = args.expert_bytes / (args.link_mib_ms * MIB * args.copy_fraction)
    totals = {}
    evaluated = 0
    for _, routes, _, _, features, depths in records(args.trace):
        if len(routes) < args.history + max(args.windows) or len(features) < args.history:
            continue
        baseline, masked, mtp = observed_prefix(routes, features, depths, args.history, weights)
        observed = demand_mask(routes[:args.history])
        for window in args.windows:
            demand = demand_mask(routes[args.history:args.history + window])
            if window <= 120:
                selected = HORIZONS <= max(window, 8)
            else:
                selected = HORIZONS >= 81
            for init, resident in (("empty", np.zeros_like(observed)), ("prefix", observed)):
                rankings = {
                    "classic": baseline,
                    "mamba_masked": masked[selected].mean(axis=0),
                    "mamba_mtp": mtp[selected].mean(axis=0),
                    # Hindsight is restricted to the same staging and bandwidth.
                    "hindsight": demand.astype(np.float32),
                }
                for name, ranking in rankings.items():
                    for transport in ("gpu", "ram"):
                        for admission in (True, False):
                            key = f"{window}/{init}/{name}/{transport}/{'deadline' if admission else 'top-k'}"
                            options = dict(
                                layer_ms=args.layer_ms, ssd_ms=ssd_ms, h2d_ms=h2d_ms,
                                capacity=capacity, max_candidates=args.top_k, admission=admission,
                                ram_only=transport == "ram",
                                overhead_ms=args.forecast_ms if name.startswith("mamba") else 0,
                            )
                            counters = replay_prefetch(ranking, demand, resident, **options)
                            totals.setdefault(key, Counter()).update(counters)
        evaluated += 1
        if evaluated == args.responses:
            break
    if not evaluated:
        raise ValueError("No validation responses with all requested windows")
    return {
        "responses": evaluated,
        "arguments": vars(args),
        "staging_expert_capacity": capacity,
        "estimates_only": True,
        "results": {name: {
            **counts,
            "on_time_fraction": counts["on_time"] / counts["baseline_misses"] if counts["baseline_misses"] else None,
            "wasted_bytes": counts["unused"] * args.expert_bytes,
        } for name, counts in totals.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--trace-sha256", required=True)
    parser.add_argument("--history", type=int, default=20)
    parser.add_argument("--windows", type=int, nargs="+", required=True)
    parser.add_argument("--responses", type=int, default=12)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--expert-bytes", type=int, required=True)
    parser.add_argument("--staging-mib", type=float, required=True)
    parser.add_argument("--layer-ms", type=float, required=True)
    parser.add_argument("--forecast-ms", type=float, required=True)
    parser.add_argument("--ssd-mib-ms", type=float, required=True)
    parser.add_argument("--link-mib-ms", type=float, required=True)
    parser.add_argument("--copy-fraction", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (not 1 <= args.history <= 51 or args.responses <= 0 or not 1 <= args.top_k <= 256
            or min(args.expert_bytes, args.staging_mib, args.layer_ms, args.ssd_mib_ms, args.link_mib_ms) <= 0
            or not 0 < args.copy_fraction <= 1 or args.forecast_ms < 0 or min(args.windows) < 1):
        parser.error("Invalid replay geometry or non-positive transfer budget")
    result = evaluate(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, default=str, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
