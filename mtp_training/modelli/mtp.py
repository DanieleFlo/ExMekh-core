import torch
from torch import nn


class DraftEncoder(nn.Module):
    """Same projection at all steps. Mask absent proposals before mixing."""
    def __init__(self, width, dropout, mixer):
        super().__init__()
        self.encode = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, width), nn.SiLU())
        self.position = nn.Parameter(torch.randn(4, width) * .02)
        self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                   nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, width))
        if mixer == "gate":
            self.gate = nn.Linear(width, 1)
        elif mixer == "mean":
            self.gate = None
        else:
            raise ValueError(mixer)
        self.register_buffer("steps", torch.arange(4))

    def forward(self, g, depth):
        valid = self.steps[None, :, None] < depth[:, None, None]
        x = self.encode(g.masked_fill(~valid, 0)) + self.position
        x = x + self.block(x)
        if self.gate is None:
            return (x * valid).sum(1) / depth[:, None]
        alpha = self.gate(x).float().masked_fill(~valid, -torch.inf).softmax(1)
        return (alpha * x).sum(1)
