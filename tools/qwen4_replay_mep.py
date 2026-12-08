#!/usr/bin/env python3
"""Estimate the transfer headroom of an ideal forecast on recorded decode rows."""
import argparse
from collections import OrderedDict, deque
import json
from pathlib import Path

from qwen4_collect_mep import LAYERS, digest, records, write_json

MIB = 1024 ** 2


class Tier:
    def __init__(self, budget):
        self.items = OrderedDict()
        self.budget = budget
        self.bytes = 0

    def hit(self, key):
        if key not in self.items:
            return False
        self.items.move_to_end(key)
        return True

    def admit(self, key, size):
        if size > self.budget:
            return
        while self.bytes + size > self.budget:
            _, old_size = self.items.popitem(last=False)
            self.bytes -= old_size
        self.items[key] = size
        self.bytes += size


class Oracle:
    def __init__(self, horizon, token_ms, ssd_speed, h2d_speed, inflight_bytes, lead_tokens):
        self.horizon = horizon
        self.token_ms = token_ms
        self.ssd_speed = ssd_speed
        self.h2d_speed = h2d_speed
        self.capacity = inflight_bytes
        self.lead_ms = lead_tokens * token_ms
        self.total = [0, 0]
        self.on_time = [0, 0]

    def reset(self):
        self.pending = deque()
        self.reserved = 0
        self.ssd_end = 0.
        self.h2d_end = 0.

    def observe_miss(self, token, layer, size, on_ssd):
        if token < self.horizon:
            return
        tier = int(on_ssd)
        self.total[tier] += size
        deadline = (token + layer / LAYERS) * self.token_ms
        known = (token - self.horizon + 1) * self.token_ms
        release = max(known, deadline - self.lead_ms)
        while self.pending and self.pending[0][0] <= release:
            _, freed = self.pending.popleft()
            self.reserved -= freed
        if self.reserved + size > self.capacity:
            return

        ssd_end = max(self.ssd_end, release) + size / self.ssd_speed if on_ssd else release
        gpu_end = max(self.h2d_end, ssd_end) + size / self.h2d_speed
        if gpu_end <= deadline:
            if on_ssd:
                self.ssd_end = ssd_end
            self.h2d_end = gpu_end
            self.reserved += size
            self.pending.append((deadline, size))
            self.on_time[tier] += size

    def summary(self):
        return {
            tier: dict(demand_bytes=total, hidden_bytes=covered,
                       covered_fraction=covered / total if total else None)
            for tier, total, covered in zip(("ram", "ssd"), self.total, self.on_time)
        }


def expert_sizes(model):
    from gguf import GGUFReader

    directory = {tensor.name: tensor for tensor in GGUFReader(str(model)).tensors}
    result = []
    for layer in range(LAYERS):
        tensors = [directory[f"blk.{layer}.ffn_{part}_exps.weight"] for part in ("gate", "up", "down")]
        if any(tensor.n_bytes % 256 or tensor.shape[-1] != 256 for tensor in tensors):
            raise ValueError(f"unexpected expert layout at layer {layer}")
        result.append(sum(tensor.n_bytes // 256 for tensor in tensors))
    return result


def replay(args):
    config = vars(args)
    manifest_path = args.dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sizes = expert_sizes(args.model)
    gpu = Tier(args.gpu_mib * MIB)
    ram = Tier(args.ram_mib * MIB)
    oracles = {n: [Oracle(h, args.token_ms, args.ssd_mib_ms * MIB, args.h2d_mib_ms * MIB,
                           args.inflight_mib * MIB, args.lead_tokens) for h in args.horizons]
               for n in (4, LAYERS)}
    total_bytes = ssd_bytes = h2d_bytes = 0
    sequences = 0
    for entry in manifest["shards"]:
        path = args.dataset / entry["file"]
        if digest(path) != entry["sha256"]:
            raise ValueError(f"{path}: checksum mismatch")
        for meta, (_, routes, _, _) in zip(entry["sequences"], records(path), strict=True):
            if meta["split"] not in args.splits:
                continue
            sequences += 1
            for selected in oracles.values():
                for oracle in selected:
                    oracle.reset()
            for token, layer_routes in enumerate(routes):
                for layer, experts in enumerate(layer_routes):
                    size = sizes[layer]
                    for expert in experts:
                        key = layer * 256 + int(expert)
                        total_bytes += size
                        if gpu.hit(key):
                            continue
                        h2d_bytes += size
                        on_ssd = not ram.hit(key)
                        if on_ssd:
                            ram.admit(key, size)
                            ssd_bytes += size
                        for n, selected in oracles.items():
                            if layer < n:
                                for oracle in selected:
                                    oracle.observe_miss(token, layer, size, on_ssd)
                        gpu.admit(key, size)
    report = {
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in config.items()},
        "manifest_sha256": digest(manifest_path), "expert_bytes_by_layer": sizes,
        "workload": dict(sequences=sequences, routed_bytes=total_bytes, ssd_bytes=ssd_bytes, h2d_bytes=h2d_bytes),
        "perfect_forecast": {f"first_{n}_layers": {str(oracle.horizon): oracle.summary()
                                                    for oracle in selected}
                             for n, selected in oracles.items()},
        "assumptions": [
            "Decode routes only. LRU on complete experts approximates baseline admission.",
            "Baseline misses and their tier are known to the oracle. Perfect forecast has zero overfetch.",
            "A constant token period and uniformly spaced layer deadlines approximate the compute timeline.",
            "Transfers can be deferred until the lead window. Staging is bounded. Demand contention is omitted.",
            "This is a transfer headroom estimate and does not predict speedup.",
        ],
    }
    write_json(args.output, report)
    print(json.dumps(report["perfect_forecast"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu-mib", type=int, default=4096)
    parser.add_argument("--ram-mib", type=int, default=8192)
    parser.add_argument("--inflight-mib", type=int, default=128)
    parser.add_argument("--token-ms", type=float, default=40.98)
    parser.add_argument("--lead-tokens", type=float, default=2)
    parser.add_argument("--ssd-mib-ms", type=float, default=1.29)
    parser.add_argument("--h2d-mib-ms", type=float, default=2.8)
    parser.add_argument("--horizons", nargs="+", type=int, default=[2, 20, 30])
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["train", "val"])
    args = parser.parse_args()
    if min(args.token_ms, args.ssd_mib_ms, args.h2d_mib_ms, args.inflight_mib, args.lead_tokens) <= 0 or min(args.horizons) < 2:
        parser.error("transfer rates and staging budget must be positive, and horizons at least 2")
    if min(args.gpu_mib, args.ram_mib) < 0:
        parser.error("cache budgets cannot be negative")
    replay(args)


if __name__ == "__main__":
    main()
