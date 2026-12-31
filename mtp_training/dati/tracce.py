"""Load committed labels once. Keep the four draft states, never verifier outputs."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from qwen4_collect_mep import digest, records
from qwen4_mep4_format import paired_mtp4

SPLITS = ("train", "val", "test")


def partitions(manifest, seed, fraction):
    """Nested stratified pilot. Keep the original holdouts untouched."""
    if not 0 < fraction <= 1:
        raise ValueError("pilot fraction must be in (0,1]")
    seqs = [s for shard in manifest["shards"] for s in shard["sequences"]]
    if any(len({s[key] for s in seqs}) != len(seqs) for key in ("id", "hash")):
        raise ValueError("Duplicate prompt or group")
    full = {k: [] for k in SPLITS}
    groups = {}
    for s in seqs:
        if s["future40_origins"]:
            full[s["split"]].append(s["id"])
            if s["split"] == "train":
                groups.setdefault(s["domain"], []).append(s["id"])
    small = {k: [] for k in SPLITS}
    for domain, ids in sorted(groups.items()):
        if len(ids) < 3:
            raise ValueError("Need at least three train sequences per domain")
        random.Random(f"{seed}-{domain}").shuffle(ids)
        ids = ids[:max(3, round(len(ids) * fraction))]
        n = max(1, round(len(ids) * .1))
        small["val"] += ids[:n]
        small["test"] += ids[n:2*n]
        small["train"] += ids[2*n:]
    return {"pilot": small, "full": full}


def lfu(routes, n, window=128):
    # At t, rows [max(0,t-window+1),t] are known. Reset at each sequence.
    counts = np.zeros((n, 40, 256), dtype=np.uint8)
    np.put_along_axis(counts, routes[:n].astype(np.intp), 1, axis=-1)
    np.cumsum(counts, axis=0, dtype=np.uint8, out=counts)
    if n > window:
        counts[window:] = counts[window:] - counts[:-window]
    return counts


class Traces:
    def __init__(self, path, seed=35, fraction=.10, verify=True):
        self.path = Path(path)
        source = self.path / "manifest.json"
        self.sha = digest(source)
        manifest = json.loads(source.read_text())
        if manifest["format"] != 2 or manifest["provenance"]["mtp4"] != {
                "steps": 4, "committed_horizon": 40}:
            raise ValueError("Expected paired MTP4 traces")
        self.splits = partitions(manifest, seed, fraction)
        self.ranges = {}
        self.domains = {}
        shards = manifest["shards"]
        n = sum(sh["origins"] for sh in shards)
        rows = sum(sh["rows"] for sh in shards)
        g = np.empty((n, 4, 2048), np.float16)
        depth = np.empty(n, np.int32)
        counts = np.empty((n, 40, 256), np.uint8)
        route = np.empty((rows, 40, 8), np.uint8)
        anchors = np.empty(n, np.int64)
        i = j = 0
        for sh in shards:
            base, side = (self.path / sh[k] for k in ("file", "mtp4_file"))
            if verify and (digest(base) != sh["sha256"] or digest(side) != sh["mtp4_sha256"]):
                raise ValueError(f"{base}: checksum failed")
            stream = paired_mtp4(records(base, validate=True), side)
            for meta, ((_, ids, _, _), (_, cycles)) in zip(sh["sequences"], stream, strict=True):
                m, r = len(cycles), len(ids)
                if (m, r) != (meta["future40_origins"], meta["rows"]):
                    raise ValueError("Sequence length mismatch")
                if m:
                    part = slice(i, i+m)
                    g[part] = cycles["hidden"]
                    depth[part] = cycles["steps"]
                    counts[part] = lfu(ids, m)
                    route[j:j+r] = ids
                    anchors[part] = np.arange(j, j+m)
                    self.ranges[meta["id"]] = (i, i+m)
                    self.domains[meta["id"]] = meta["domain"]
                i += m
                j += r
        if (i, j) != (n, rows):
            raise ValueError("Shard totals do not match")
        self.g, self.depth, self.counts, self.route, self.anchors = map(
            torch.from_numpy, (g, depth, counts, route, anchors))
        self.stats = {phase: {k: self.describe(ids) for k, ids in splits.items()}
                      for phase, splits in self.splits.items()}

    def describe(self, ids):
        domains = {}
        for key in ids:
            lo, hi = self.ranges[key]
            d = self.domains[key]
            domains[d] = domains.get(d, 0) + hi - lo
        return dict(sequences=len(ids), origins=sum(domains.values()), domains=domains)

    def to(self, device):
        for key in ("g", "depth", "counts", "route", "anchors"):
            setattr(self, key, getattr(self, key).to(device))
        return self

    def indices(self, phase, split):
        return torch.cat([torch.arange(*self.ranges[key]) for key in
                          self.splits[phase][split]]).to(self.g.device)

    def batch(self, idx, horizons):
        # horizons are one-based, shared [H] or sampled separately [B,H].
        anchor = self.anchors[idx]
        return (self.g[idx].float(), self.depth[idx], self.counts[idx].float(),
                self.route[anchor[:, None] + horizons].long())
