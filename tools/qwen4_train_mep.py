#!/usr/bin/env python3
"""Train expert forecasts with PyTorch from collected traces alone."""
import argparse
from dataclasses import dataclass
import hashlib
import math
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from qwen4_collect_mep import DIM, EXPERTS, LAYERS, TOP_K, digest, records, write_json

RECALL_K = (8, 10, 12)
BLEND_WEIGHTS = (0.25, 0.5, 0.75, 0.9)


@dataclass
class Sequence:
    domain: str
    tokens: np.ndarray
    routes: np.ndarray
    drafts: np.ndarray
    hidden: np.ndarray
    context: np.ndarray | None = None


def causal_context(hidden, window):
    prefix = np.empty((len(hidden) + 1, hidden.shape[1]), dtype=np.float32)
    prefix[0] = 0
    np.cumsum(hidden, axis=0, dtype=np.float32, out=prefix[1:])
    stop = np.arange(1, len(hidden) + 1)
    start = np.maximum(0, stop - window)
    return ((prefix[stop] - prefix[start]) / (stop - start)[:, None]).astype(np.float16)


def validation_groups(manifest, seed):
    groups = {}
    for shard in manifest["shards"]:
        for record in shard["sequences"]:
            if record["rows"] > 2:
                groups.setdefault(record["domain"], set()).add(record["id"])
    validation = set()
    for ids in groups.values():
        ordered = sorted(ids, key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).digest())
        count = min(len(ordered) - 1, max(1, round(0.2 * len(ordered))))
        validation.update(ordered[:count])
    return validation


def read_dataset(root, window, split_policy, seed):
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = {key: [] for key in ("train", "val", "test")}
    validation = validation_groups(manifest, seed) if split_policy == "80-20" else None
    seen_ids, seen_hashes = {}, {}
    for shard in manifest["shards"]:
        path = root / shard["file"]
        if digest(path) != shard["sha256"]:
            raise ValueError(f"{path}: checksum mismatch")
        with_data = zip(shard["sequences"], records(path, validate=True), strict=True)
        for meta, (tokens, routes, drafts, hidden) in with_data:
            if len(tokens) != meta["rows"] or hidden is None:
                raise ValueError(f"{path}: missing or misaligned MTP features")
            split = meta["split"] if validation is None else (
                "val" if meta["id"] in validation else "train")
            for key, seen in (("id", seen_ids), ("hash", seen_hashes)):
                if seen.setdefault(meta[key], split) != split:
                    raise ValueError(f"prompt {key} crosses splits")
            if len(tokens) > 2:
                # Keep one FP16 array only for the optional temporal ablation.
                context = causal_context(hidden, window) if window > 1 else None
                splits[split].append(Sequence(meta["domain"], tokens, routes, drafts, hidden, context))
    return splits, digest(manifest_path)


class Predictor(nn.Module):
    def __init__(self, rank, max_horizon, layers, window):
        super().__init__()
        self.layers = layers
        features = 2 * DIM if window > 1 else DIM
        self.encode = nn.Sequential(nn.LayerNorm(features), nn.Linear(features, rank))
        self.offset = nn.Embedding(max_horizon + 1, rank)
        self.decode = nn.Linear(rank, layers * EXPERTS)

    def forward(self, hidden, distance):
        features = F.silu(self.encode(hidden) + self.offset(distance))
        return self.decode(features).reshape(-1, self.layers, EXPERTS)


class LinearPredictor(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers
        self.decode = nn.Linear(DIM, layers * EXPERTS)

    def forward(self, hidden, distance):
        return self.decode(hidden).reshape(-1, self.layers, EXPERTS)


def index_rows(sequences):
    size = np.array([len(seq.tokens) - 1 for seq in sequences], dtype=np.int64)
    return np.repeat(np.arange(len(size)), size), np.concatenate([np.arange(n) for n in size])


def training_batch(sequences, owners, starts, horizons, layers, device):
    features = np.stack([sequences[s].hidden[t] for s, t in zip(owners, starts)])
    if sequences[0].context is not None:
        context = np.stack([sequences[s].context[t] for s, t in zip(owners, starts)])
        features = np.concatenate((features, context), axis=-1)
    labels = np.stack([sequences[s].routes[t + h, :layers] for s, t, h in zip(owners, starts, horizons)])
    return (torch.as_tensor(features, device=device, dtype=torch.float32),
            torch.as_tensor(horizons, device=device),
            torch.as_tensor(labels, device=device, dtype=torch.long))


def frequency(sequences, layers):
    counts = np.zeros((layers, EXPERTS), dtype=np.int64)
    for seq in sequences:
        for layer in range(layers):
            counts[layer] += np.bincount(seq.routes[:, layer, :].ravel(), minlength=EXPERTS)
    return counts


def parent_priors(sequences, layers, horizons, count=128):
    # Restrict the conditional table to frequent IDs in the training split.
    token_counts = np.bincount(np.concatenate([s.tokens[1:] for s in sequences]))
    common = np.argsort(-token_counts, kind="stable")[:count]
    slots = np.full(len(token_counts), -1, dtype=np.int32)
    slots[common] = np.arange(len(common))
    base = frequency(sequences, layers)
    indices = np.arange(layers, dtype=np.int32)[None, :, None] * EXPERTS
    result = {}
    for horizon in horizons:
        counts = np.zeros((len(common), layers, EXPERTS), dtype=np.int64)
        for seq in sequences:
            num = len(seq.tokens) - horizon
            if num < 1:
                continue
            parent = slots[seq.tokens[1:1 + num]]
            usable = parent >= 0
            offset = parent[usable, None, None] * layers * EXPERTS
            expert = seq.routes[horizon:horizon + num, :layers][usable]
            np.add.at(counts.ravel(), (offset + indices + expert).ravel(), 1)
        # A small layer frequency prior breaks ties and covers rare observations.
        result[horizon] = counts + base / (1 + base.max())
    return slots, base, result


def recalls(candidates, targets):
    matches = (candidates[..., :, None] == targets[..., None, :]).any(-1)
    return torch.stack([matches[..., :k].sum(-1) for k in RECALL_K], dim=-1)


@torch.inference_mode()
def evaluate(model, sequences, horizons, layers, device, priors=None, blends=None):
    results = {}
    for horizon in horizons:
        totals = {}
        comparison = []
        if priors is not None:
            slots, base, conditional = priors
            freq = torch.as_tensor(base, device=device)
            frequent = freq.topk(RECALL_K[-1], dim=-1).indices
            parent_top = torch.as_tensor(conditional[horizon], device=device).topk(RECALL_K[-1]).indices
        for seq in sequences:
            n = len(seq.tokens) - horizon
            if n < 1:
                continue
            actual = torch.as_tensor(seq.routes[horizon:, :layers].copy(), device=device)
            x = seq.hidden[:n].copy()
            if seq.context is not None:
                x = np.concatenate((x, seq.context[:n]), axis=-1)
            x = torch.as_tensor(x, dtype=torch.float32, device=device)
            h = torch.full((n,), horizon, device=device)
            logits = model(x, h)
            forecast = logits.topk(RECALL_K[-1], dim=-1).indices
            scores = {"head": recalls(forecast, actual)}
            if priors is not None:
                previous = torch.as_tensor(seq.routes[:n, :layers].copy(), device=device, dtype=torch.long)
                fresh = freq.expand(n, -1, -1).clone()
                fresh.scatter_(2, previous, int(base.max()) + 1)
                parent = seq.tokens[1:1 + n]
                slot = np.full(n, -1, dtype=np.int64)
                in_vocab = parent < len(slots)
                slot[in_vocab] = slots[parent[in_vocab]]
                conditioned = frequent.expand(n, -1, -1).clone()
                known = slot >= 0
                conditioned[known] = parent_top[slot[known]]
                scores["frequency"] = recalls(frequent, actual)
                scores["previous"] = recalls(fresh.topk(RECALL_K[-1]).indices, actual)
                observed = torch.zeros((n, layers, EXPERTS), device=device, dtype=torch.int32)
                observed.scatter_(2, previous, 1)
                recent = observed.cumsum(dim=0, dtype=torch.int32)
                if n > 32:
                    recent = torch.cat((recent[:32], recent[32:] - recent[:-32]), dim=0)
                recent_rank = recent * (int(base.max()) + 1) + freq
                scores["recent32"] = recalls(recent_rank.topk(RECALL_K[-1]).indices, actual)
                if blends is not None:
                    # Invert the logit shift from the uniform positive weight used in training.
                    posterior = torch.sigmoid(logits - math.log((EXPERTS - TOP_K) / TOP_K))
                    age = torch.arange(1, n + 1, device=device).clamp(max=32)[:, None, None]
                    history = recent / age
                    for name, weight in blends[horizon].items():
                        fused = torch.lerp(history, posterior, weight)
                        scores[name] = recalls(fused.topk(RECALL_K[-1]).indices, actual)
                scores["known_token"] = recalls(conditioned, actual)
            agreed = np.zeros(n, dtype=bool)
            compare_n = min(n, len(seq.tokens) - 2)
            agreed[:compare_n] = seq.drafts[:compare_n] == seq.tokens[2:2 + compare_n]
            groups = {"all": slice(None), seq.domain: slice(None),
                      "draft_correct": agreed, "draft_wrong": ~agreed}
            sample_scores = {key: value.cpu().numpy() for key, value in scores.items()}
            for group, mask in groups.items():
                accum = totals.setdefault(group, {**{
                    key: np.zeros((layers, len(RECALL_K)), dtype=np.int64)
                    for key in scores}, "rows": 0})
                accum["rows"] += n if isinstance(mask, slice) else int(mask.sum())
                for key, value in sample_scores.items():
                    accum[key] += value[mask].sum(axis=0)
            comparison.append((n, [int(score[:, :, 1].sum()) for score in sample_scores.values()]))
        summary = {}
        for group, accum in totals.items():
            n = accum.pop("rows")
            if not n:
                continue
            summary[group] = {"rows": n, "recall": {
                key: (value.mean(axis=0) / (n * TOP_K)).tolist() for key, value in accum.items()},
                "recall_by_layer": {key: (value / (n * TOP_K)).tolist() for key, value in accum.items()}}
        if priors is not None and comparison:
            lengths = np.array([n for n, _ in comparison])
            paired = np.array([score for _, score in comparison])
            names = list(scores)
            controls = [names.index(name) for name in ("frequency", "previous", "recent32", "known_token")]
            baseline = controls[int(np.argmax(paired[:, controls].sum(axis=0)))]
            if len(paired) >= 2:
                rng = np.random.default_rng(42)
                draws = rng.integers(len(paired), size=(1000, len(paired)))
                denominator = lengths[draws].sum(axis=1) * TOP_K * layers
                for name in ("head", "combined"):
                    if name in names:
                        delta = paired[:, names.index(name)] - paired[:, baseline]
                        values = delta[draws].sum(axis=1) / denominator
                        key = "paired_bootstrap_at_10" if name == "head" else "combined_bootstrap_at_10"
                        summary[key] = dict(baseline=names[baseline], low=float(np.quantile(values, .025)),
                                            high=float(np.quantile(values, .975)))
        results[str(horizon)] = summary
    return results


def train(args):
    splits, manifest_sha = read_dataset(args.dataset, args.window, args.split, args.seed)
    required = ("train", "val") if args.split == "80-20" else ("train", "val", "test")
    if any(not splits[key] for key in required):
        raise ValueError(f"{', '.join(required)} must all contain sequences")
    max_horizon = max(args.horizons)
    layers = args.layers
    if args.linear and (len(args.horizons) != 1 or args.window != 1):
        raise ValueError("the linear control fits one horizon from the current feature")
    for split in required:
        if not any(len(s.tokens) > max_horizon for s in splits[split]):
            raise ValueError(f"{split} has no examples at horizon {max_horizon}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model = (LinearPredictor(layers) if args.linear else Predictor(args.rank, max_horizon, layers, args.window)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sequences = splits["train"]
    owners, starts = index_rows(sequences)
    lengths = np.array([len(s.tokens) for s in sequences])
    candidates = (np.asarray(args.horizons) if args.linear else np.arange(1, max_horizon + 1))
    prior = parent_priors(sequences, layers, args.horizons)
    checkpoint = args.output / "head.pt"
    history = []
    best = -1.0
    stale = 0
    stopped_early = False
    selection = args.selection_horizons or args.horizons
    start = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(owners))
        loss_total = 0.0
        fitted = 0
        for pos in range(0, len(order), args.batch):
            indices = order[pos:pos + args.batch]
            owner, first = owners[indices], starts[indices]
            available = np.searchsorted(candidates, lengths[owner] - first, side="left")
            valid = available > 0
            if not valid.any():
                continue
            owner, first = owner[valid], first[valid]
            horizon = candidates[rng.integers(available[valid])]
            x, h, ids = training_batch(sequences, owner, first, horizon, layers, device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, h)
            target = torch.zeros_like(logits).scatter_(2, ids, 1)
            loss = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=logits.new_tensor((EXPERTS - TOP_K) / TOP_K))
            loss.backward()
            optimizer.step()
            fitted += len(x)
            loss_total += loss.detach().item() * len(x)
        model.eval()
        validation = evaluate(model, splits["val"], args.horizons, layers, device)
        score = float(np.mean([validation[str(h)]["all"]["recall"]["head"][1] for h in selection]))
        row = dict(epoch=epoch, train_loss=loss_total / fitted, samples=fitted, mean_recall_at_10=score,
                   validation={h: group["all"]["recall"]["head"] for h, group in validation.items()})
        history.append(row)
        print(json.dumps(row), flush=True)
        if score > best:
            best = score
            stale = 0
            pending = checkpoint.with_suffix(".tmp")
            torch.save({"state_dict": model.state_dict(), "manifest_sha256": manifest_sha,
                        "horizons": candidates.tolist(), "layers": layers, "linear": args.linear,
                        "rank": args.rank, "window": args.window, "epoch": epoch,
                        "validation_recall_at_10": best, "selection_horizons": selection,
                        "split": args.split, "seed": args.seed}, pending)
            pending.replace(checkpoint)
        else:
            stale += 1
            if args.patience and stale >= args.patience:
                stopped_early = True
                print(f"Early stop at epoch {epoch}; restoring best recall@10 {best:.6f}", flush=True)
                break
    saved = torch.load(checkpoint, weights_only=True, map_location=device)
    model.load_state_dict(saved["state_dict"])
    blends = {h: {str(w): w for w in BLEND_WEIGHTS} for h in args.horizons}
    calibration = evaluate(model, splits["val"], args.horizons, layers, device, prior, blends)
    combination = {}
    for h in args.horizons:
        scores = calibration[str(h)]["all"]["recall"]
        combination[h] = max(BLEND_WEIGHTS, key=lambda w: scores[str(w)][1])
    selected = {h: {"combined": w} for h, w in combination.items()}
    evaluation_split = "val" if args.split == "80-20" else "test"
    evaluation = evaluate(model, splits[evaluation_split], args.horizons, layers, device, prior, selected)
    report = dict(manifest_sha256=manifest_sha, horizons=args.horizons,
                  split_policy=args.split, selection_horizons=selection, patience=args.patience,
                  epochs_requested=args.epochs, epochs_run=len(history), stopped_early=stopped_early,
                  best_validation_recall_at_10=saved["validation_recall_at_10"],
                  evaluation_split=evaluation_split, evaluation=evaluation,
                  trained_horizons=candidates.tolist(), layers=layers,
                  recall_k=RECALL_K, blend_weights=combination, window=args.window, best_epoch=saved["epoch"], epochs=history,
                  sequences={key: len(value) for key, value in splits.items()},
                  torch=torch.__version__, device=str(device), elapsed_seconds=time.monotonic() - start)
    if evaluation_split == "test":
        report["test"] = evaluation
    write_json(args.output / "metrics.json", report)
    print(json.dumps({h: block["all"]["recall"] for h, block in evaluation.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--horizons", default=[2, 4, 8, 12, 16, 20, 24, 30], nargs="+", type=int)
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--linear", action="store_true")
    parser.add_argument("--window", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=0, help="stop after this many non-improving epochs")
    parser.add_argument("--split", choices=("80-10-10", "80-20"), default="80-10-10")
    parser.add_argument("--selection-horizons", nargs="+", type=int)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.horizons = sorted(set(args.horizons))
    if args.horizons[0] < 2 or args.horizons[-1] > 30 or not 1 <= args.layers <= LAYERS:
        parser.error("horizons must be in 2..30 and layers in 1..40")
    if args.selection_horizons and set(args.selection_horizons) - set(args.horizons):
        parser.error("selection horizons must also appear in --horizons")
    if args.patience < 0:
        parser.error("patience cannot be negative")
    if min(args.rank, args.epochs, args.batch, args.lr, args.window) <= 0:
        parser.error("rank, epochs, batch size, learning rate and window must be positive")
    train(args)


if __name__ == "__main__":
    main()
