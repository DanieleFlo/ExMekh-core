#!/usr/bin/env python3
"""Train separate 512/1024 prefill heads with frozen Qwen4 token embeddings."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import mmap
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from routing120.data import frequency
from routing120.models import Forecaster
from routing120.runtime_horizon_pilot import EXPERTS, LAYERS, SPLITS, prefill_records, sha


EDGES_512 = (0, 8, 32, 64, 90, 120, 160, 256, 384, 512)
EDGES_1024 = EDGES_512 + (640, 768, 1024)
WIDTH = 48
HISTORY = 201
ORIGIN_STRIDE = 128
TOKEN_BUCKETS = 4096


class FrozenQwenEmbedding:
    """Map the native GGUF tensor and dequantize only the requested Q8_0 rows."""
    def __init__(self, path, reader_type):
        reader = reader_type(str(path))
        try:
            kind, dims, offset = reader.tensors["token_embd.weight"]
            if reader.kv.get("general.architecture") != "qwen4exp" or kind != 8 or len(dims) != 2:
                raise ValueError("Expected the Qwen4 qwen4exp Q8_0 token embedding tensor")
            self.width, self.tokens = dims
            if self.width <= 0 or self.width % 32 or self.tokens <= 0:
                raise ValueError("Invalid Q8_0 token embedding dimensions")
            self.offset = reader.data_start + offset
            shape = (self.tokens, self.width // 32, 34)
            offset_in_mapping = self.offset % mmap.ALLOCATIONGRANULARITY
            self.mapping = mmap.mmap(reader.f.fileno(), math.prod(shape) + offset_in_mapping,
                                     access=mmap.ACCESS_READ, offset=self.offset - offset_in_mapping)
            self.rows = np.ndarray(shape, dtype="u1", buffer=self.mapping, offset=offset_in_mapping)
            self.tokenizer = {}
            for key, value in reader.kv.items():
                if key.startswith("tokenizer."):
                    self.tokenizer[key] = getattr(value, "values", value)
        finally:
            reader.f.close()

    def lookup(self, ids):
        if np.any(ids < 0) or np.any(ids >= self.tokens):
            raise ValueError("A trace token is outside the GGUF vocabulary")
        blocks = self.rows[ids]
        scale = blocks[..., :2].copy().view("<f2").astype(np.float32)
        values = blocks[..., 2:].view("i1").astype(np.float32)
        return (scale * values).reshape(len(ids), self.width)

    def metadata(self, *, release_pages=False):
        tensor_sha256 = hashlib.sha256(memoryview(self.rows).cast("B")).hexdigest()
        if release_pages and sys.platform == "linux":
            self.mapping.madvise(mmap.MADV_DONTNEED)
        return {
            "tensor": "token_embd.weight", "format": "Q8_0", "shape": [self.tokens, self.width],
            "tensor_sha256": tensor_sha256,
            "tokenizer_metadata_sha256": hashlib.sha256(
                json.dumps(self.tokenizer, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest(),
        }


class PrefillHead(nn.Module):
    def __init__(self, state_width, bank, windows, feature_kind, embedding_width, normalize_qwen=False):
        super().__init__()
        self.register_buffer("bank", bank.detach().clone(), persistent=False)
        self.windows = nn.Embedding(windows, WIDTH)
        self.state = nn.Linear(state_width, WIDTH, bias=False)
        self.norm = nn.LayerNorm(WIDTH)
        self.feature_kind = feature_kind
        self.normalize_qwen = normalize_qwen
        if feature_kind == "qwen":
            self.token_projection = nn.Linear(embedding_width, WIDTH, bias=False)
        elif feature_kind == "hashed":
            self.token_projection = nn.Embedding(TOKEN_BUCKETS, WIDTH, padding_idx=0)
        self.experts = nn.Linear(WIDTH, LAYERS * bank.shape[-1])
        nn.init.zeros_(self.experts.weight)
        nn.init.zeros_(self.experts.bias)

    def forward(self, state, features, prior):
        hidden = self.state(state)[:, None] + self.windows.weight[None]
        if self.feature_kind == "qwen":
            if self.normalize_qwen:
                rms = features.square().mean(-1, keepdim=True).clamp_min(1e-10).sqrt()
                features = features / rms
            hidden = hidden + self.token_projection(features)
        elif self.feature_kind == "hashed":
            count = features.ne(0).sum(-1, keepdim=True).clamp_min(1)
            hidden = hidden + self.token_projection(features).sum(-2) / count
        query = self.experts(F.silu(self.norm(hidden)))
        query = query.reshape(*prior.shape[:-1], self.bank.shape[-1])
        return prior + torch.einsum("bwlr,ler->bwle", query, self.bank) / math.sqrt(self.bank.shape[-1])


@dataclass
class Fixture:
    state: torch.Tensor
    pooled_qwen: torch.Tensor
    hashed_ids: torch.Tensor
    classical: torch.Tensor
    prior: torch.Tensor
    counts: torch.Tensor
    document: torch.Tensor
    origin: torch.Tensor

    def inputs(self, kind, windows, indices=slice(None)):
        ids = self.pooled_qwen if kind == "qwen" else self.hashed_ids
        return self.state[indices], ids[indices, :windows], self.prior[indices, :windows]


@torch.inference_mode()
def prepare(spec_path, embedding, model, compact_encode):
    spec = json.loads(spec_path.read_text())
    seen = set()
    index = torch.arange(HISTORY)[None]
    horizons = torch.arange(1, 121)[None]
    no_mtp = torch.zeros((51, 4, 2048), dtype=torch.float32)
    depth = torch.zeros(51, dtype=torch.long)
    extrapolation_length = EDGES_1024[-1] - horizons.shape[-1]
    rank_layers = np.arange(LAYERS)[None, :, None]
    fixtures = {}
    evidence = {}
    edges = EDGES_1024
    for split in SPLITS:
        batches = []
        evidence[split] = []
        for doc, name in enumerate(spec[split]):
            path = spec_path.parent / name
            rows = prefill_records(path)
            tokens, routes = rows["token"], rows["routes"]
            fingerprint = hashlib.sha256(tokens.tobytes()).hexdigest()
            if fingerprint in seen:
                raise ValueError(f"{path}: repeated tokenized document")
            seen.add(fingerprint)
            distinct, inverse = np.unique(tokens, return_inverse=True)
            vector = embedding.lookup(distinct)[inverse]
            num_origins = 0
            for origin in range(0, len(rows) - edges[-1] + 1, ORIGIN_STRIDE):
                history = min(origin, HISTORY)
                hist = torch.zeros((HISTORY, LAYERS, 8), dtype=torch.long)
                visible = torch.zeros((1, HISTORY), dtype=torch.bool)
                if history:
                    hist[-history:] = torch.tensor(routes[origin-history:origin], dtype=torch.long)
                    visible[0, -history:] = True
                counts, latest = frequency(hist, index, visible)
                state, base, recency = compact_encode(model, hist, visible, no_mtp, depth, counts, latest)
                probabilities = model.predict((state, base, recency), horizons, 120)[0].softmax(-1)
                probabilities = torch.cat((probabilities, probabilities[80:].mean(0).expand(extrapolation_length, -1, -1)))
                log_survival = 8 * torch.log1p(-probabilities.clamp_max(1 - 1e-6))
                prior = []
                hits = np.zeros((len(edges) - 1, LAYERS, EXPERTS), dtype=np.int16)
                pooled = []
                hashed = np.zeros((len(edges) - 1, max(np.diff(edges))), dtype=np.int64)
                for w, (a, b) in enumerate(zip(edges, edges[1:])):
                    presence = -torch.expm1(log_survival[a:b].sum(0))
                    prior.append(torch.logit(presence.clamp(1e-6, 1 - 1e-6)))
                    np.add.at(hits[w], (rank_layers, routes[origin+a:origin+b]), 1)
                    pooled.append(vector[origin+a:origin+b].mean(0))
                    hashed[w, :b-a] = tokens[origin+a:origin+b] % (TOKEN_BUCKETS - 1) + 1
                batches.append((state[0, -1], torch.from_numpy(np.stack(pooled)), torch.from_numpy(hashed),
                                base[0], torch.stack(prior), torch.from_numpy(hits),
                                torch.tensor(doc), torch.tensor(origin)))
                num_origins += 1
            if not num_origins:
                raise ValueError(f"{path}: no complete +1024 window")
            evidence[split].append({"path": name, "trace_sha256": sha(path), "token_sha256": fingerprint,
                                    "observations": num_origins})
        if not batches:
            raise ValueError(f"Empty {split} set")
        fixtures[split] = Fixture(*(torch.stack(items).detach() for items in zip(*batches)))
    return fixtures, evidence


def presence_loss(predictions, counts):
    return F.binary_cross_entropy_with_logits(predictions, (counts > 0).float())


def train(bank, fixtures, widths, kind, epochs, seed, normalize_qwen):
    training, validation = fixtures["train"], fixtures["val"]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    windows, dimension = widths
    model = PrefillHead(training.state.shape[-1], bank, windows, kind, dimension, normalize_qwen)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    def validate():
        model.eval()
        with torch.no_grad():
            candidate = model(*validation.inputs(kind, windows))
            return float(presence_loss(candidate, validation.counts[:, :windows]))

    best_epoch = 0
    best = validate(), {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, epochs + 1):
        model.train()
        for ids in torch.randperm(len(training.state), generator=generator).split(8):
            candidate = model(*training.inputs(kind, windows, ids))
            loss = presence_loss(candidate, training.counts[ids, :windows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        score = validate()
        if score < best[0]:
            best_epoch = epoch
            best = score, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best[1])
    return model, {"val_bce": best[0], "selected_epoch": best_epoch}


def summarize(scores, counts, classical_prior=None):
    order = scores.topk(90, dim=-1).indices
    captured = counts.gather(-1, order)
    total = counts.sum(dim=(0, 2, 3))
    result = {
        "recall": {str(k): (100 * captured[..., :k].sum(dim=(0, 2, 3)) / total).tolist()
                   for k in (32, 64, 90)},
        "presence_bce": float(presence_loss(scores, counts)),
    }
    if classical_prior is not None:
        # Keep the hypothetical VRAM placement identical across predictors.
        # Rank the missing candidates only, then count activated slots covered.
        missing_recall = {}
        for quota in (53, 82):
            resident = torch.zeros_like(classical_prior,dtype=torch.bool)
            resident.scatter_(-1, classical_prior.topk(quota,dim=-1).indices, True)
            miss_counts = counts.masked_fill(resident[:, None], 0)
            miss_total = miss_counts.sum(dim=(0,2,3))
            ranked_missing = scores.masked_fill(resident[:, None], -torch.inf).topk(64,dim=-1).indices
            captured_missing = miss_counts.gather(-1,ranked_missing)
            missing_recall[str(quota)] = {
                "activation_count": miss_total.tolist(),
                "recall": {str(k): (100*captured_missing[..., :k].sum(dim=(0,2,3)) /
                                    miss_total.clamp_min(1)).tolist() for k in (32,64)}
            }
        result["missing_recall_static_vram"] = missing_recall
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill-manifest", type=Path, required=True)
    parser.add_argument("--inference-root", type=Path, required=True)
    parser.add_argument("--qwen-gguf", type=Path, required=True)
    parser.add_argument("--ssd-l", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--normalize-qwen", action="store_true",
                        help="Normalize RMS of each pooled Qwen embedding before the linear projection")
    args = parser.parse_args()
    args.output.mkdir()
    torch.set_num_threads(3)
    sys.path[:0] = [str(args.inference_root / directory) for directory in ("gguf-tools", "tools")]
    from qwen4_pack_to_qwen4exp import Reader
    from qwen4_mamba_gpu_bench import compact_encode

    embedding = FrozenQwenEmbedding(args.qwen_gguf, Reader)
    identity = embedding.metadata()
    checkpoint = torch.load(args.ssd_l, weights_only=True, map_location="cpu")
    frozen = Forecaster(checkpoint["config"]).eval().requires_grad_(False)
    frozen.load_state_dict(checkpoint["model"])
    base_hash = sha(args.ssd_l)
    fixtures, evidence = prepare(args.prefill_manifest, embedding, frozen, compact_encode)
    print({split: len(fixture.state) for split, fixture in fixtures.items()}, flush=True)
    test = fixtures["test"]
    results = {}
    frozen_tail_512 = None
    for edges in (EDGES_512, EDGES_1024):
        windows = len(edges) - 1
        counts = test.counts[:, :windows]
        runs = {}
        for label, scores in (("classical_scores",
                               test.classical[:, None].expand_as(test.prior)[:, :windows]),
                              ("ssd_l_tail", test.prior[:, :windows])):
            # The classical score is rank-only; its raw logits have no presence calibration.
            runs[label] = summarize(scores, counts, test.classical)
            if label == "classical_scores":
                runs[label].pop("presence_bce")
        if frozen_tail_512 is not None:
            repeats = windows - frozen_tail_512.shape[1]
            tail = frozen_tail_512[:, -1:].expand(-1, repeats, -1, -1)
            continuation = torch.cat((frozen_tail_512, tail), dim=1)
            runs["prefill_512_held_tail"] = summarize(continuation, counts, test.classical)
            runs["prefill_512_held_tail"].pop("presence_bce")
        for kind in ("routes", "hashed", "qwen"):
            model, diagnostics = train(frozen.table.weight.view(LAYERS, EXPERTS, -1),
                                       fixtures, (windows, embedding.width), kind, args.epochs, args.seed, args.normalize_qwen)
            model.eval()
            with torch.no_grad():
                scores = model(*test.inputs(kind, windows))
            cold = test.origin == 0
            details = summarize(scores, counts, test.classical) | diagnostics
            details["cold_prefix"] = summarize(scores[cold], counts[cold])
            details["observed_prefix"] = summarize(scores[~cold], counts[~cold])
            details["documents"] = {name["path"]: summarize(scores[test.document == i], counts[test.document == i])
                                    for i, name in enumerate(evidence["test"])}
            runs[kind] = details
            if kind == "qwen":
                if edges == EDGES_512:
                    frozen_tail_512 = scores
                path = args.output / f"prefill-{edges[-1]}.pt"
                torch.save({"format": "qwen4-ssd-l-prefill-v1", "weights": model.state_dict(),
                            "edges": edges, "state_width": test.state.shape[-1],
                            "embedding": identity, "ssd_l_sha256": base_hash,
                            "pooling": "mean-before-linear", "normalize_qwen": args.normalize_qwen}, path)
                runs[kind]["checkpoint_sha256"] = sha(path)
            print(edges[-1], kind, diagnostics, flush=True)
        results[str(edges[-1])] = {"edges": edges, "runs": runs}
    report = {"embedding": identity, "ssd_l_sha256": base_hash, "source_sha256": sha(Path(__file__)),
              "encoder_sha256": sha(args.inference_root / "tools/qwen4_mamba_gpu_bench.py"),
              "training_manifest_sha256": sha(args.prefill_manifest),
              "seed": args.seed, "epochs": args.epochs, "normalize_qwen": args.normalize_qwen,
              "documents": evidence, "results": results}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
