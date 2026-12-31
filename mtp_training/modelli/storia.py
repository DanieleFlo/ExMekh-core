from torch import nn


class ExpertMemory(nn.Module):
    """A weighted sum of learned (layer, expert) embeddings, tied to the decoder."""
    def __init__(self, rank):
        super().__init__()
        self.table = nn.Embedding(40 * 256, rank)
        self.norm = nn.LayerNorm(rank)
        self.mix = nn.Linear(rank, rank, bias=False)

    def forward(self, counts):
        # Equivalent to embedding lookup + pooling over all occurrences,
        # without expanding [batch,128,40,8,rank].
        bank = self.table.weight.view(40, 256, -1)
        pooled = counts.transpose(0, 1).bmm(bank).transpose(0, 1)
        return self.mix(self.norm(pooled))

    def decode(self, query):
        b, h, layers, r = query.shape
        bank = self.table.weight.view(layers, 256, r)
        by_layer = query.reshape(b*h, layers, r).transpose(0, 1)
        logits = by_layer.bmm(bank.transpose(1, 2)) * (r ** -.5)
        return logits.transpose(0, 1).reshape(b, h, layers, 256)
