import torch
from torch import nn
from .mtp import DraftEncoder
from .storia import ExpertMemory


class Predictor(nn.Module):
    """Forecast actual routes after drafting, before verification."""
    def __init__(self, width, rank, dropout, mixer, history=True, pool=True, draft=True):
        super().__init__()
        self.history = history
        self.pool = pool
        self.use_draft = draft
        self.draft = DraftEncoder(width, dropout, mixer)
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 40 * rank))
        self.memory = ExpertMemory(rank)
        self.horizon = nn.Embedding(40, rank)
        self.layer = nn.Parameter(torch.zeros(40, rank))
        self.bias = nn.Parameter(torch.zeros(40, 256))
        self.frequency = nn.Parameter(torch.ones(40, 1, 1))
        self.norm = nn.LayerNorm(rank)

    def forward(self, g, depth, counts, horizons):
        if not self.use_draft:
            g, depth = torch.zeros_like(g), torch.ones_like(depth)
        state = self.project(self.draft(g, depth)).reshape(-1, 40, self.layer.size(-1))
        state = state + self.layer
        if self.history and self.pool:
            state = state + self.memory(counts)
        h = horizons - 1
        query = self.norm(state[:, None] + self.horizon(h).unsqueeze(-2))
        logits = self.memory.decode(query) + self.bias
        if self.history:
            logits = logits + self.frequency[h] * counts.log1p()[:, None]
        return logits

    @torch.no_grad()
    def probabilities(self, *args):
        return self(*args).float().softmax(-1)
