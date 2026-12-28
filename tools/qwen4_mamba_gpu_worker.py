#!/usr/bin/env python3
"""Persistent local CUDA forecast worker for ExMekh's experimental reuse policy."""

import argparse
import hashlib
import os
from pathlib import Path
import socket
import stat
import struct
import sys

import numpy as np
import torch

from qwen4_mamba_gpu_bench import compact_encode
from routing120.data import frequency
from routing120.models import Forecaster


TAG = b"DS4GPU1\n"
PREFILL_TAG = b"DS4GPU2\n"
PREFIX_TAG = b"DS4GPU3\n"
PREFIX_ROWS = 35  # stride 32 plus root and two drafts
COUNTS = (201 * 40 * 8, 201, 51, 51 * 2048 * 4)
CHECKPOINT_SHA256 = "0151a7e51b67a2dcbb2dbc7694a4a653bf4ae90f0b7c8ac5eba3487fc793a542"


def receive(channel, count):
    data = bytearray(count)
    pending = memoryview(data)
    while pending:
        size = channel.recv_into(pending)
        if not size:
            raise EOFError("short forecast request")
        pending = pending[size:]
    return data


class Predictor:
    @torch.inference_mode()
    def __init__(self, checkpoint, device):
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        self.device = torch.device(device)
        with checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("Unexpected SSD-L checkpoint")
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.model = Forecaster(saved["config"]).eval()
        self.model.load_state_dict(saved["model"])
        self.model.to(self.device)
        self.index = torch.arange(201, device=self.device)[None]
        self.horizons = torch.arange(1, 121, device=self.device)[None]
        shapes = ((201, 40, 8), (201,), (51,), (51, 1, 2048))
        types = (torch.uint8, torch.uint8, torch.uint8, torch.float32)
        self.host = [torch.zeros(shape, dtype=dtype, pin_memory=True)
                     for shape, dtype in zip(shapes, types)]
        self.inputs = [torch.zeros_like(x, device=self.device) for x in self.host]
        self.output = torch.empty((15, 40, 256), dtype=torch.float32, pin_memory=True)
        self.stream = torch.cuda.Stream(self.device, priority=0)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.forward()
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.prediction = self.forward()

    def forward(self):
        routes, visible, depth, features = self.inputs
        routes = routes.long()
        visible = visible.bool()[None]
        counts, latest = frequency(routes, self.index, visible)
        hidden = torch.nn.functional.pad(features, (0, 0, 0, 3))
        encoded = compact_encode(self.model, routes, visible, hidden, depth, counts, latest)
        logits = self.model.predict(encoded, self.horizons, 120)[0]
        # Independent-draw survival proxy for a top-8 router. Sum the
        # complete horizon in blocks, then discount first use by block age.
        probabilities = logits.softmax(-1).clamp_max(1 - 1e-6)
        # Retain this graph output for opt-in per-position requests only.
        self.row_probabilities = probabilities
        no_use = torch.exp(8 * torch.log1p(-probabilities).reshape(15, 8, 40, 256).sum(1))
        value = torch.zeros_like(no_use[0])
        backward = []
        for block in reversed(range(15)):
            survive = no_use[block]
            value = (1 - survive) + 0.875 * survive * value
            backward.append(value)
        return torch.stack(list(reversed(backward)))

    @torch.inference_mode()
    def predict(self, blocks, *, prefix=False):
        for raw, tensor in zip(blocks, self.host):
            view = tensor.numpy()
            np.copyto(view, np.frombuffer(raw, dtype=view.dtype).reshape(view.shape))
        with torch.cuda.stream(self.stream):
            for device, host in zip(self.inputs, self.host):
                device.copy_(host, non_blocking=True)
            self.graph.replay()
            self.output.copy_(self.prediction, non_blocking=True)
            if prefix:
                # Same top-8 approximation as the survival calculation above.
                if not hasattr(self, "prefix_output"):
                    self.prefix_output = torch.empty((PREFIX_ROWS, 40, 256),
                                                     dtype=torch.float32, pin_memory=True)
                inclusion = -torch.expm1(8 * torch.log1p(-self.row_probabilities[:PREFIX_ROWS]))
                self.prefix_output.copy_(inclusion, non_blocking=True)
        self.stream.synchronize()
        if prefix:
            return self.output.numpy(), self.prefix_output.numpy()
        return self.output.numpy()


class PrefillPredictor:
    """Use a trained known-token head for a single prefill origin."""

    @torch.inference_mode()
    def __init__(self, base, embedding, checkpoint, spec, head_type, supported_edges):
        self.edges = tuple(spec["edges"])
        if (spec.get("format") != "qwen4-ssd-l-prefill-v1" or
                spec["ssd_l_sha256"] != CHECKPOINT_SHA256 or
                self.edges not in supported_edges or
                spec.get("pooling") != "mean-before-linear"):
            raise ValueError(f"{checkpoint}: incompatible prefill head")
        self.base = base
        self.embedding = embedding
        self.horizon = self.edges[-1]
        self.head = head_type(spec["state_width"], base.model.table.weight.view(40, 256, -1),
                              len(self.edges) - 1, "qwen", embedding.width,
                              spec["normalize_qwen"]).to(base.device).eval()
        self.head.load_state_dict(spec["weights"])
        shape = (1, len(self.edges) - 1, embedding.width)
        self.pool = torch.empty(shape, dtype=torch.float32, pin_memory=True)
        self.pool_gpu = torch.zeros(shape, dtype=torch.float32, device=base.device)
        self.fraction = torch.zeros(len(self.edges) - 1, dtype=torch.float32, pin_memory=True)
        self.fraction_gpu = torch.zeros_like(self.fraction, device=base.device)
        self.output = torch.empty((2, 40, 256), dtype=torch.float32, pin_memory=True)
        # These heads were trained without MTP-derived inputs.
        self.depth = torch.zeros_like(base.inputs[2], dtype=torch.long)
        self.hidden = torch.zeros((51, 4, 2048), dtype=torch.float32, device=base.device)
        self.stream = base.stream
        self.stream.wait_stream(torch.cuda.current_stream(base.device))
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.forward()
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.prediction = self.forward()

    def forward(self):
        routes, visible = self.base.inputs[:2]
        routes = routes.long()
        visible = visible.bool()[None]
        counts, latest = frequency(routes, self.base.index, visible)
        state, base, recency = compact_encode(
            self.base.model, routes, visible, self.hidden, self.depth, counts, latest)
        p = self.base.model.predict((state, base, recency), self.base.horizons, 120)[0].softmax(-1)
        p = torch.cat((p, p[80:].mean(0).expand(self.horizon - 120, -1, -1)))
        log_survival = 8 * torch.log1p(-p.clamp_max(1 - 1e-6))
        offset = torch.stack([
            torch.logit((-torch.expm1(log_survival[a:b].sum(0))).clamp(1e-6, 1 - 1e-6))
            for a, b in zip(self.edges, self.edges[1:])
        ])[None]
        presence = self.head(state[:, -1], self.pool_gpu, offset)[0]
        # Add log-survival costs without losing the order of large scores to
        # sigmoid saturation. The second queue considers reuse after this chunk.
        cost = torch.nn.functional.softplus(presence)
        fraction = self.fraction_gpu[:, None, None]
        scores = torch.stack(((cost * fraction).sum(0), (cost * (1 - fraction)).sum(0)))
        return scores / scores.amax(dim=-1, keepdim=True).clamp_min(1e-12)

    @torch.inference_mode()
    def predict(self, blocks, ids, rows):
        if len(ids) != self.horizon or rows <= 8:
            raise ValueError("Invalid prefill score request")
        # Small vocabulary projection lookups for the known suffix only.
        distinct, inverse = np.unique(ids, return_inverse=True)
        embeddings = self.embedding.lookup(distinct)[inverse]
        for i, (a, b) in enumerate(zip(self.edges, self.edges[1:])):
            self.pool.numpy()[0, i] = embeddings[a:b].mean(0)
            self.fraction[i] = min(max(rows - a, 0), b - a) / (b - a)
        for raw, tensor in zip(blocks, self.base.host[:2]):
            view = tensor.numpy()
            np.copyto(view, np.frombuffer(raw, dtype=view.dtype).reshape(view.shape))
        with torch.cuda.stream(self.stream):
            for device, host in zip(self.base.inputs[:2], self.base.host[:2]):
                device.copy_(host, non_blocking=True)
            self.pool_gpu.copy_(self.pool, non_blocking=True)
            self.fraction_gpu.copy_(self.fraction, non_blocking=True)
            self.graph.replay()
            self.output.copy_(self.prediction, non_blocking=True)
        self.stream.synchronize()
        return self.output.numpy()


def open_prefill_heads(args, predictor):
    if not args.prefill_head:
        return {}
    if not args.qwen_gguf:
        raise ValueError("--qwen-gguf is required with --prefill-head")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-tools"))
    from qwen4_pack_to_qwen4exp import Reader
    from routing120.runtime_prefill_heads import EDGES_512, EDGES_1024, FrozenQwenEmbedding, PrefillHead
    embedding = FrozenQwenEmbedding(args.qwen_gguf, Reader)
    identity = embedding.metadata(release_pages=True)
    heads = {}
    for path in args.prefill_head:
        spec = torch.load(path, weights_only=True, map_location="cpu")
        if spec.get("embedding") != identity:
            raise ValueError(f"{path}: GGUF embedding or tokenizer does not match the prefill head")
        head = PrefillPredictor(predictor, embedding, path, spec, PrefillHead, (EDGES_512, EDGES_1024))
        if head.horizon in heads:
            raise ValueError(f"Duplicate prefill head for {head.horizon}")
        heads[head.horizon] = head
    return heads


def score_request(connection, predictor, heads):
    tag = bytes(receive(connection, len(TAG)))
    if tag not in (TAG, PREFILL_TAG, PREFIX_TAG):
        return
    counts = COUNTS[:2] if tag == PREFILL_TAG else COUNTS
    blocks = [receive(connection, size) for size in counts]
    if tag == PREFILL_TAG:
        horizon, rows = struct.unpack("<II", receive(connection, 8))
        if horizon not in heads or rows <= 8:
            return
        ids = np.frombuffer(receive(connection, horizon * 4), dtype="<u4")
        result = heads[horizon].predict(blocks, ids, rows)
    elif tag == PREFIX_TAG:
        result, rows = predictor.predict(blocks, prefix=True)
    else:
        result = predictor.predict(blocks)
    connection.sendall(tag)
    connection.sendall(memoryview(result).cast("B"))
    if tag == PREFIX_TAG:
        connection.sendall(memoryview(rows).cast("B"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prefill-head", type=Path, action="append", default=[])
    parser.add_argument("--qwen-gguf", type=Path)
    args = parser.parse_args()
    parent = args.socket.absolute().parent
    mode = parent.stat()
    if mode.st_uid != os.getuid() or stat.S_IMODE(mode.st_mode) & 0o077:
        parser.error("Use a private socket directory owned by the current user")
    predictor = Predictor(args.checkpoint, args.device)
    heads = open_prefill_heads(args, predictor)
    if heads:
        print(f"prefill heads loaded {sorted(heads)}", flush=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(args.socket))
        try:
            args.socket.chmod(0o600)
            server.listen()
            print(f"forecast worker ready {args.socket}", flush=True)
            while True:
                connection, _ = server.accept()
                with connection:
                    connection.settimeout(0.5)
                    try:
                        score_request(connection, predictor, heads)
                    except (EOFError, OSError, ValueError):
                        continue
        finally:
            args.socket.unlink()


if __name__ == "__main__":
    main()
