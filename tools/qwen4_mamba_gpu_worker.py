#!/usr/bin/env python3
"""Persistent local CUDA forecast worker for ExMekh's experimental reuse policy."""

import argparse
import hashlib
import os
from pathlib import Path
import socket
import stat

import numpy as np
import torch

from qwen4_mamba_gpu_bench import compact_encode
from routing120.data import frequency
from routing120.models import Forecaster


TAG = b"DS4GPU1\n"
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
        no_use = torch.exp(8 * torch.log1p(-probabilities).reshape(15, 8, 40, 256).sum(1))
        value = torch.zeros_like(no_use[0])
        backward = []
        for block in reversed(range(15)):
            survive = no_use[block]
            value = (1 - survive) + 0.875 * survive * value
            backward.append(value)
        return torch.stack(list(reversed(backward)))

    @torch.inference_mode()
    def predict(self, blocks):
        for raw, tensor in zip(blocks, self.host):
            view = tensor.numpy()
            np.copyto(view, np.frombuffer(raw, dtype=view.dtype).reshape(view.shape))
        with torch.cuda.stream(self.stream):
            for device, host in zip(self.inputs, self.host):
                device.copy_(host, non_blocking=True)
            self.graph.replay()
            self.output.copy_(self.prediction, non_blocking=True)
        self.stream.synchronize()
        return self.output.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    parent = args.socket.absolute().parent
    mode = parent.stat()
    if mode.st_uid != os.getuid() or stat.S_IMODE(mode.st_mode) & 0o077:
        parser.error("Use a private socket directory owned by the current user")
    predictor = Predictor(args.checkpoint, args.device)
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
                        if bytes(receive(connection, len(TAG))) != TAG:
                            continue
                        result = predictor.predict([receive(connection, size) for size in COUNTS])
                        connection.sendall(TAG)
                        connection.sendall(memoryview(result).cast("B"))
                    except (EOFError, OSError):
                        continue
        finally:
            args.socket.unlink()


if __name__ == "__main__":
    main()
