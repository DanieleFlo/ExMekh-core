"""Matched horizon draws independent of architecture, dropout and batch size."""

import random

import torch

TILE = 256
SCHEDULE = (8, 32, 64, 120)


class HorizonSampler:
    """One deterministic stream per epoch. Origins arrive in Corpus.batches order."""

    def __init__(self, seed, epoch, epochs, device):
        self.rng = random.Random(f"curriculum:{seed}")
        self.generator = torch.Generator(device=device).manual_seed(0x5EED0000 + seed)
        self.stage = SCHEDULE[min(3, 4 * (epoch - 1) // epochs)]
        self.counts = torch.zeros(120, dtype=torch.int64, device=device)
        self.edges = torch.arange(5, device=device)
        self.position = 0

    def draw(self, extent):
        offset = self.position % TILE
        n = len(extent)
        if not n or offset + n > TILE:
            raise ValueError("Invalid horizon tile")
        if not offset:
            self.cap = 120 if self.rng.random() < 0.25 else self.stage
            self.uniform = torch.rand((TILE, 4), generator=self.generator, device=extent.device)
        # One distinct integer per stratum, including non-multiple-of-four extents.
        boundaries = (extent.clamp(max=self.cap)[:, None] * self.edges) // 4
        width = boundaries[:, 1:] - boundaries[:, :-1]
        h = (
            1
            + boundaries[:, :-1]
            + (self.uniform[offset : offset + n] * width).long().minimum(width - 1)
        )
        self.counts.scatter_add_(0, (h - 1).flatten(), torch.ones_like(h).flatten())
        self.position += n
        return h, self.cap
