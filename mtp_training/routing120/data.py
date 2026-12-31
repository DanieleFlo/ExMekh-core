"""Whole-sequence splits, bounded host cache and contiguous temporal windows."""

import hashlib
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dati.bulk import records

DOMAINS = ("chat", "code", "math")
SPLITS = ("train", "val", "test")


def available():
    with open("/proc/meminfo") as f:
        return int(next(x for x in f if x.startswith("MemAvailable:")).split()[1]) * 1024


def partition(manifest, target, seed):
    """Proportional allocation by original split, domain and length band."""
    groups = defaultdict(list)
    unique = {}
    total = 0
    for i, shard in enumerate(manifest["shards"]):
        split = shard["split"]
        if split not in SPLITS or sum(r["used"] for r in shard["sequences"]) != shard["origins"]:
            raise ValueError("Invalid split or shard count")
        for j, r in enumerate(shard["sequences"]):
            n = r["used"]
            if not n:
                continue
            if n < 0 or n + 40 != r["rows"]:
                raise ValueError("Invalid sequence length")
            for field in ("hash", "answer_hash", "id"):
                key = (field, r[field])
                if key in unique:
                    raise ValueError(f"Repeated {field} in {unique[key]} and {split}")
                unique[key] = split
            groups[split, r["domain"], n // 256].append((i, j, n))
            total += n
    if total != manifest["origins"] or total == 0:
        raise ValueError("Invalid manifest count")
    fraction = min(1.0, target / total) if target else 1.0
    rng = random.Random(seed)
    chosen = {s: defaultdict(dict) for s in SPLITS}
    for (split, _, _), group in sorted(groups.items()):
        rng.shuffle(group)
        goal = sum(n for _, _, n in group) * fraction
        used = 0
        for i, j, n in group:
            if used and abs(used - goal) <= abs(used + n - goal):
                break
            chosen[split][i][j] = n
            used += n
    return chosen


def panel_indices(parts, count, seed):
    """Proportional systematic draw across whole responses, randomized within each."""
    total = sum(sum(js.values()) for js in parts.values())
    count = min(count, total)
    if count <= 0:
        raise ValueError("Empty evaluation panel")
    rng = random.Random(seed)
    carry = rng.randrange(total)
    selected = {}
    for i, js in sorted(parts.items()):
        selected[i] = {}
        for j, n in sorted(js.items()):
            quota, carry = divmod(n * count + carry, total)
            selected[i][j] = [
                rng.randrange(k * n // quota, (k + 1) * n // quota) for k in range(quota)
            ]
    return selected


class Corpus:
    def __init__(self, path, manifest, target, seed, device, panel):
        self.path, self.manifest = Path(path), manifest
        self.device = torch.device(device)
        self.seed, self.panel = seed, panel
        self.parts = partition(manifest, target, seed)
        self.size = {
            s: sum(sum(js.values()) for js in shards.values()) for s, shards in self.parts.items()
        }
        self.groups = {
            s: {
                key: g
                for g, key in enumerate((i, j) for i in sorted(shards) for j in sorted(shards[i]))
            }
            for s, shards in self.parts.items()
        }
        self.cache, self.checked = {}, set()
        self.room = int(available() * 0.62)
        self.subset = bool(target)
        self._prior = None

    def load(self, i, split):
        if i not in self.parts[split] or self.manifest["shards"][i]["split"] != split:
            raise ValueError("Shard outside requested split")
        if i in self.cache:
            return self.cache[i]
        sh = self.manifest["shards"][i]
        p = self.path / sh["file"]
        if i not in self.checked:
            with p.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != sh["sha256"]:
                    raise ValueError(f"Bad checksum {p}")
            self.checked.add(i)
        selected = self.parts[split][i]
        result = []
        for j, (rec, meta) in enumerate(
            zip(records(p, buffered=True), sh["sequences"], strict=True)
        ):
            if j not in selected:
                continue
            _, route, weight, _, g, depth = rec
            if len(g) != selected[j] or len(route) != len(g) + 40:
                raise ValueError(p)
            arrays = (route, weight, g, depth)
            if self.subset:
                arrays = tuple(a.copy() for a in arrays)
            result.append((j, DOMAINS.index(meta["domain"]), *arrays))
        cost = sum(a.nbytes for r in result for a in r[2:])
        if self.room >= cost and (self.subset or split == "val" or p.is_symlink()):
            self.cache[i] = result
            self.room -= cost
        return result

    def prior(self):
        if self._prior is None:
            counts = np.zeros(10240, dtype=np.int64)
            for i in self.parts["train"]:
                for _, _, r, _, g, _ in self.load(i, "train"):
                    ids = r[: len(g)] + np.arange(40)[None, :, None] * 256
                    counts += np.bincount(ids.ravel(), minlength=10240)
            if counts.sum() != self.size["train"] * 320:
                raise ValueError("Invalid training profile")
            self._prior = torch.tensor(
                (counts.reshape(40, 256) + 1) / (self.size["train"] + 32),
                device=self.device,
                dtype=torch.float32,
            )
        return self._prior

    def batches(self, split, micro, seed=None, panel=False):
        # Contiguous spans reuse the MTP and expert projections for nearby anchors.
        rng = random.Random(self.seed if seed is None else seed)
        order = list(self.parts[split])
        rng.shuffle(order)
        left = min(self.panel, self.size[split]) if panel else self.size[split]
        if panel:
            sample = panel_indices(self.parts[split], left, self.seed)
        for i in order:
            seqs = self.load(i, split).copy()
            rng.shuffle(seqs)
            slab = Slab(seqs, self.device, [self.groups[split][i, r[0]] for r in seqs])
            if panel:
                # Bound dense projection work for sparse origins. Ordering and assigned
                # horizons must be identical across architectures and microbatch sizes.
                idx = []
                base = 0
                for r in seqs:
                    for p in sample[i][r[0]]:
                        if idx and (len(idx) == micro or base + p - idx[0] >= 2048):
                            yield slab, idx, len(idx)
                            left -= len(idx)
                            idx = []
                        idx.append(base + p)
                    base += len(r[4])
                if idx:
                    yield slab, idx, len(idx)
                    left -= len(idx)
                del slab
                continue
            spans = list(range(0, slab.n, 256))
            rng.shuffle(spans)
            for offset in spans:
                end = min(offset + 256, slab.n)
                for start in range(offset, end, micro):
                    n = min(micro, end - start)
                    yield slab, start, n
                    left -= n
            del slab
        if left:
            raise ValueError("Incomplete sampling")


class Slab:
    def __init__(self, seqs, device, groups=None):
        def cat(items):
            return torch.from_numpy(np.concatenate(list(items))).to(device)

        self.g = cat(r[4] for r in seqs)
        self.depth = cat(r[5] for r in seqs)
        self.routes = cat(r[2] for r in seqs)
        self.weights = cat(r[3] for r in seqs)
        self.domain = cat(np.full(len(r[4]), r[1], dtype=np.int64) for r in seqs)
        self.age = cat(np.arange(len(r[4])) for r in seqs)
        self.future = cat(np.arange(len(r[2]) - 1, 39, -1) for r in seqs)
        self.anchor = torch.arange(len(self.g), device=device) + cat(
            np.full(len(r[4]), i * 40, dtype=np.int64) for i, r in enumerate(seqs)
        )
        self.n = len(self.g)
        self.lengths = [len(r[4]) for r in seqs]
        if groups is not None:
            self.group = cat(
                np.full(n, k, dtype=np.int64) for n, k in zip(self.lengths, groups, strict=True)
            )
        self.reference = None

    def classic128(self, k):
        # Exactly the older policy: counts in 128 rows, recency tie across
        # the entire observed prefix of this sequence, smallest ID last.
        if self.reference is None:
            result = []
            for route in self.routes[self.anchor].split(self.lengths):
                n = len(route)
                stamp = torch.arange(1, n + 1, device=route.device, dtype=torch.int32)
                ids = route.long()
                last = torch.zeros((n, 40, 256), dtype=torch.int32, device=route.device)
                last.scatter_(2, ids, stamp[:, None, None].expand_as(ids))
                prefix = (last > 0).cumsum(0, dtype=torch.int32)
                if n > 128:
                    prefix[128:] = prefix[128:] - prefix[:-128]
                priority = (prefix * (n + 1) + last.cummax(0).values) * 256
                priority -= torch.arange(256, device=route.device, dtype=torch.int32)
                result.append(priority.topk(k).indices.to(torch.uint8))
            self.reference = torch.cat(result)
        return self.reference

    def inputs(
        self, start, n, training, history=200, cycles=50, depth=4, early=False, weighted=False
    ):
        device = self.g.device
        if isinstance(start, list):
            idx = torch.tensor(start, device=device)
            left, stop = start[0], start[-1] + 1
        else:
            idx = torch.arange(start, start + n, device=device)
            left, stop = start, start + n
        age = self.age[idx]
        extent = self.future[idx].clamp(max=120)
        if training:
            u = torch.rand(n, device=device)
            level = torch.bucketize(u, torch.tensor([0.1, 0.25, 0.4, 0.6, 0.8], device=device))
            lo = torch.tensor([0, 1, 5, 17, 65, 129], device=device)[level]
            hi = torch.tensor([0, 4, 16, 64, 128, 200], device=device)[level]
            length = lo + ((hi - lo + 1) * torch.rand(n, device=device)).long()
            length = length.clamp(max=history)
            cycles = torch.tensor([0, 1, 4, 16, 50], device=device)[
                torch.randint(5, (n,), device=device)
            ].clamp(max=cycles)
            early = torch.rand(n, device=device) < 0.15
        else:
            length = torch.full_like(age, history)
        # 0 means no observed routes. Otherwise include t and up to 200 prior events.
        visible = torch.minimum(age + 1, length + (length > 0).long())
        offset = torch.arange(200, -1, -1, device=device)
        route_mask = offset < visible[:, None]
        earliest = torch.as_tensor(early, device=device).long().expand(n)
        mtp_mask = (
            offset <= torch.minimum(age, torch.as_tensor(cycles, device=device))[:, None]
        ) & (offset >= earliest[:, None])
        base = max(0, left - 200)
        part = slice(base, stop)
        local = (idx[:, None] - offset - base).clamp(min=0)
        anchor = self.anchor[part]
        route = self.routes[anchor].long()
        d = self.depth[part].long().clamp(max=depth)
        if training:
            random_d = torch.randint(2, 5, d.shape, device=device)
            shared = torch.randint(2, 5, (1,), device=device)
            d = torch.minimum(d, torch.where(torch.rand((), device=device) < 0.5, random_d, shared))
        counts, latest = frequency(route, local, route_mask)
        args = {
            "g": self.g[part],
            "depth": d,
            "route": route,
            "weight": self.weights[anchor] if weighted else None,
            "index": local,
            "rm": route_mask,
            "mm": mtp_mask,
            "counts": counts,
            "latest": latest,
        }
        return args, self.anchor[idx], extent, age, self.domain[idx]


def frequency(route, local, mask):
    """Causal counts and last observed use, including position t when visible."""
    b, t = mask.shape
    ids = route[local].transpose(1, 2).reshape(b, 40, t * 8)
    when = torch.arange(1, t + 1, device=mask.device, dtype=torch.int32)
    when = (mask * when)[:, None, :, None].expand(-1, 40, -1, 8).reshape_as(ids)
    zeros = torch.zeros(b, 40, 256, dtype=torch.int32, device=mask.device)
    counts = zeros.scatter_add(2, ids, (when > 0).int())
    latest = zeros.scatter_reduce_(2, ids, when, reduce="amax")
    return counts.float(), latest


def classic(counts, latest):
    ids = torch.arange(256, device=counts.device)
    return (counts.int() * 202 + latest) * 256 - ids
