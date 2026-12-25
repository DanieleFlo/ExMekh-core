#!/usr/bin/env python3
"""Measure the frozen SSD-L predictor with CUDA, including host input and output.

Add the original training repository to PYTHONPATH as for qwen4_mamba_check.py.
The CUDA and CPU implementations use the same verified DS4BULK1 inputs.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np
from safetensors.numpy import load_file
import torch
from torch import nn

from dati.bulk import records
from qwen4_mamba_check import native_forecast
from routing120.data import frequency
from routing120.models import Forecaster


HORIZONS = np.arange(8, 121, 8)
TOP = (32, 64, 90)
TOLERANCE = 2e-4


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summary(samples):
    return {"median_ms": statistics.median(samples), "min_ms": min(samples),
            "max_ms": max(samples), "samples_ms": samples}


def fixture_rows(trace):
    _, routes, _, _, features, depths = next(row for row in records(trace, check=True) if len(row[4]) >= 201)
    for seen, depth in ((0, 0), (5, 1), (20, 1), (201, 0), (201, 1), (201, 4)):
        routes_input = np.zeros((201, 40, 8), dtype=np.uint8)
        visible = np.zeros(201, dtype=np.uint8)
        feature_input = np.zeros((201, 4, 2048), dtype=np.float16)
        depth_input = np.zeros(201, dtype=np.int32)
        if seen:
            routes_input[-seen:] = routes[:seen]
            visible[-seen:] = 1
        count = min(seen, 51)
        if count:
            feature_input[-count:] = features[seen-count:seen]
            depth_input[-count:] = depths[seen-count:seen].clip(max=depth)
        yield (seen, depth), (routes_input, visible, feature_input, depth_input)


def compact_encode(model, routes, visible, features, depths, counts, latest):
    valid = torch.arange(4, device=routes.device) < depths.clamp_min(1)[:, None]
    x = model.shared(features.float()) + model.inner
    att = model.pool(x).squeeze(-1).masked_fill(~valid, -torch.inf).softmax(-1)
    x = (att[..., None] * x).sum(1) * (depths > 0)[:, None]
    x = nn.functional.pad(x, (0, 0, 150, 0))

    ids = routes + torch.arange(40, device=routes.device)[None, :, None] * 256
    pooled = nn.functional.embedding_bag(ids.reshape(-1, 8), model.table.weight, mode="sum")
    pooled = model.expert[0](pooled.reshape(201, -1)) * visible.T
    patch_routes = torch.cat((pooled[:200].reshape(25, 8, -1).mean(1), pooled[200:]))
    patch_mask = torch.cat((visible[0, :200].float().reshape(25, 8).mean(1), visible[0, 200:].float()))
    route_signal = nn.functional.linear(patch_routes, model.expert[1].weight)
    route_signal = route_signal + patch_mask[:, None] * model.expert[1].bias
    mtp_visible = nn.functional.pad(depths > 0, (150, 0))
    observed = x + model.signals(torch.stack((visible[0], mtp_visible), -1).float())
    patch_obs = torch.cat((observed[:200].reshape(25, 8, -1).mean(1),
                           observed[200:] + model.empty))
    z = (patch_obs + route_signal)[None]
    for layer in model.temporal:
        z = layer(z)
    base = (counts + 16 * model.prior).log()
    recency = torch.where(latest > 0, torch.exp((latest.float() - 201) / 16), 0.0)
    return z, base, recency


def gpu_forward(model, index, input_tensors, query, rank_weight, compact):

    routes, visible, features, depths = input_tensors
    routes = routes.long()
    visible = visible.bool()[None]
    counts, latest = frequency(routes, index, visible)
    if compact:
        encoded = compact_encode(model, routes, visible, features, depths, counts, latest)
        logits = model.predict(encoded, query, 120)[0]
    else:
        # Match the original training module and mask the padded rows.
        depth = torch.nn.functional.pad(depths, (150, 0))
        features = torch.nn.functional.pad(features, (0, 0, 0, 0, 150, 0))
        logits = model(dict(g=features, depth=depth.clamp_min(1), route=routes, weight=None,
                            index=index, rm=visible, mm=depth[None] > 0, counts=counts, latest=latest),
                       query, 120)[0]
    scores = (logits.softmax(-1) * rank_weight).sum(0)
    # Stable tie break by expert ID, as in the native ranking.
    order = scores.argsort(dim=-1, descending=True, stable=True)[:, :TOP[-1]].to(torch.uint8)
    return logits, order.contiguous()


def compare(expected, actual, order, weight):
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
    error = float(np.abs(actual - expected).max())
    if error > TOLERANCE:
        raise ValueError(f"GPU logit difference {error:.8g} exceeds {TOLERANCE:.8g}")
    p = np.exp(expected - expected.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    scores = (p * weight).sum(0)
    rank = np.argsort(-scores, axis=-1, kind="stable")
    differences = [int(np.count_nonzero(np.sort(rank[:, :k]) != np.sort(order[:, :k]))) for k in TOP]
    return error, differences


def measure(run, device_output, pinned_output, stream, upload, repeats, pressure):
    first = torch.cuda.Event(enable_timing=True)
    rest = torch.cuda.Event(enable_timing=True)
    done = torch.cuda.Event(enable_timing=True)
    shuffle_input, shuffle_output, load_stream = pressure
    predicted, end_to_end, load_only, load_together = [], [], [], []
    for _ in range(repeats):
        if load_stream is not None:
            load_start = torch.cuda.Event(enable_timing=True)
            load_end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(load_stream):
                load_start.record()
                for _ in range(8):
                    torch.mm(shuffle_input, shuffle_input, out=shuffle_output)
                load_end.record()
            load_end.synchronize()
            load_only.append(load_start.elapsed_time(load_end))
            with torch.cuda.stream(load_stream):
                load_start.record()
                for _ in range(8):
                    torch.mm(shuffle_input, shuffle_input, out=shuffle_output)
                load_end.record()
        wall = time.perf_counter()
        with torch.cuda.stream(stream):
            upload()
            first.record()
            result = run()
            ranks = result if device_output is None else device_output
            rest.record()
            pinned_output.copy_(ranks, non_blocking=True)
            done.record()
        done.synchronize()
        end_to_end.append((time.perf_counter() - wall) * 1000)
        predicted.append(first.elapsed_time(rest))
        if load_stream is not None:
            load_end.synchronize()
            load_together.append(load_start.elapsed_time(load_end))
    result = {"cuda_forward": summary(predicted), "wall_input_to_ranking": summary(end_to_end)}
    if load_only:
        result.update(synthetic_mm_only=summary(load_only), synthetic_mm_with_forecast=summary(load_together))
    return result


def measure_qwen(engine_path, output, forecast):
    engine = json.loads(engine_path.read_text())
    output.mkdir()
    observations = []
    # The forecast process and its VRAM remain present for both modes.
    for index, active in enumerate((False, True, True, False), start=1):
        times = []
        prefix = output / str(index)
        with prefix.with_suffix(".csv").open("w") as data_file, prefix.with_suffix(".log").open("w") as log:
            env = os.environ | engine.get("env", {}) | {"DS4_BENCH_PROGRESS": "1",
                                                       "DS4_LOCK_FILE": str(prefix.with_suffix(".lock"))}
            proc = subprocess.Popen(engine["command"], env=env, stdout=data_file,
                                    stderr=subprocess.PIPE, text=True)
            try:
                for line in proc.stderr:
                    log.write(line)
                    if line.startswith("ds4-bench: prefill progress current="):
                        fields = dict(field.split("=", 1) for field in line.split()[3:])
                        if active and int(fields["current"]) < int(fields["total"]):
                            times.append(forecast())
                if proc.wait():
                    raise RuntimeError(f"Qwen failed, see {prefix.with_suffix('.log')}")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        with prefix.with_suffix(".csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if not rows or int(rows[-1]["ctx_tokens"]) != int(engine["frontier"]):
            raise ValueError(f"Qwen failed to finish the requested frontier in run {index}")
        observations.append({"forecast_active": active, "qwen": rows, "forecast_wall_ms": times})
    return observations


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    model_ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = Forecaster(model_ckpt["config"]).eval()
    model.load_state_dict(model_ckpt["model"])
    torch.cuda.synchronize()
    init_free, _ = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    model.to(device)
    weights_bytes = sum(x.numel() * x.element_size() for x in model.state_dict().values())
    native = native_forecast(args.native_library, load_file(args.bundle))
    query = torch.tensor(HORIZONS[None], device=device)
    index = torch.arange(201, device=device)[None]
    weight = ((8 + 98 * (HORIZONS >= 96)) / (1 + HORIZONS / 32)).astype(np.float32)[:, None, None]
    rank_weight = torch.from_numpy(weight).to(device)
    cases = list(fixture_rows(args.trace))

    def host_case(inputs):
        routes, visible, hidden, depth = inputs
        return tuple(torch.from_numpy(x).pin_memory() for x in (routes, visible, hidden[-51:], depth[-51:]))

    hosts = [host_case(inputs) for _, inputs in cases]
    input_tensors = tuple(torch.empty_like(x, device=device) for x in hosts[0])
    rank_host = torch.empty((40, TOP[-1]), dtype=torch.uint8, pin_memory=True)
    stream = torch.cuda.Stream(device, priority=0)
    stream.wait_stream(torch.cuda.current_stream(device))

    def upload(inputs):
        for dst, src in zip(input_tensors, inputs):
            dst.copy_(src, non_blocking=True)

    def eager():
        return gpu_forward(model, index, input_tensors, query, rank_weight, args.compact_input)

    with torch.cuda.stream(stream):
        upload(hosts[-2])
        for _ in range(4):
            eager()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    graph_started = time.perf_counter()
    with torch.cuda.graph(graph, stream=stream):
        graph_logits, graph_order = eager()
    stream.synchronize()
    graph_capture_ms = (time.perf_counter() - graph_started) * 1000
    numerical = []
    for (label, inputs), host in zip(cases, hosts):
        expected = native(*inputs, HORIZONS)
        with torch.cuda.stream(stream):
            upload(host)
            eager_logits, eager_order = eager()
            graph.replay()
        stream.synchronize()
        eager_result = compare(expected, eager_logits.cpu().numpy(), eager_order.cpu().numpy(), weight)
        graph_result = compare(expected, graph_logits.cpu().numpy(), graph_order.cpu().numpy(), weight)
        if not torch.equal(graph_order, eager_order):
            raise ValueError("The GPU graph changed the expert ranking")
        numerical.append({"history": label[0], "max_mtp_depth": label[1],
                          "eager": eager_result, "graph": graph_result})
    peak_reserved = torch.cuda.max_memory_reserved()
    peak_allocated = torch.cuda.max_memory_allocated()
    ready_free, _ = torch.cuda.mem_get_info()
    modes = {}

    def eager_ranks():
        return eager()[1]

    for (label, inputs), host in zip(cases, hosts):
        if label[0] != 201:
            continue
        timings = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            native(*inputs, HORIZONS)
            timings.append((time.perf_counter()-start)*1000)
        modes[str(label[1])] = {
            "cpu_logits": summary(timings),
            "eager": measure(eager_ranks, None, rank_host, stream, lambda: upload(host),
                             args.repeats, (None, None, None)),
            "graph": measure(graph.replay, graph_order, rank_host, stream, lambda: upload(host),
                             args.repeats, (None, None, None)),
        }
    x = torch.ones((4096, 4096), device=device, dtype=torch.float16)
    y = torch.empty_like(x)
    torch.mm(x, x, out=y)
    torch.cuda.synchronize()
    load_stream = torch.cuda.Stream(device, priority=-1)
    pressure = measure(graph.replay, graph_order, rank_host, stream, lambda: upload(hosts[-2]),
                       args.repeats, (x, y, load_stream))
    qwen = None
    if args.qwen_engine:
        del load_stream, x, y
        torch.cuda.empty_cache()
        real_host = hosts[-2]

        def forecast_for_qwen():
            wall = time.perf_counter()
            with torch.cuda.stream(stream):
                upload(real_host)
                graph.replay()
                rank_host.copy_(graph_order, non_blocking=True)
            stream.synchronize()
            return (time.perf_counter() - wall) * 1000

        qwen = measure_qwen(args.qwen_engine, args.output.with_suffix(".qwen"), forecast_for_qwen)
    return {"gpu": props.name, "sm": [props.major, props.minor], "torch": torch.__version__,
            "cuda": torch.version.cuda, "compact_input": args.compact_input, "weights_bytes": weights_bytes,
            "predictor_peak_torch_allocated_bytes": peak_allocated,
            "predictor_peak_torch_reserved_bytes": peak_reserved,
            "device_free_difference_bytes": init_free - ready_free, "graph_capture_ms": graph_capture_ms,
            "input_bytes": sum(x.numel() * x.element_size() for x in hosts[0]),
            "ranking_bytes": rank_host.numel(), "sha256": {str(p): digest(p) for p in
                    (args.checkpoint, args.bundle, args.trace, args.native_library)},
            "numerical": numerical, "full_history": modes, "synthetic_pressure": pressure,
            "qwen_concurrent_process": qwen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--trace-sha256", required=True)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--compact-input", action="store_true",
                        help="Project pooled route patches and skip 150 padding rows for MTP features")
    parser.add_argument("--qwen-engine", type=Path,
                        help="Optional JSON command for Qwen co-residency with a forecast per prefill chunk")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if digest(args.trace) != args.trace_sha256:
        parser.error("Unexpected validation trace SHA-256")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evaluate(args), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
