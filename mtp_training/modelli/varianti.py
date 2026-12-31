"""Shared MTP encoders and lightweight multi-horizon expert decoders."""
import torch
from torch import nn
from .storia import ExpertMemory


class Mixer(nn.Module):
    def __init__(self, mode, width, dropout):
        super().__init__()
        self.mode = mode
        self.project = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, width), nn.SiLU())
        self.pos = nn.Parameter(torch.randn(4, width)*.02)
        self.register_buffer("steps", torch.arange(4))
        self.drop = nn.Dropout(dropout)
        if mode.startswith("transformer"):
            self.layers = nn.ModuleList([
                nn.TransformerEncoderLayer(width, 4, 2*width, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
                for _ in range(2 if mode == "transformer2" else 1)])
        elif mode == "gru":
            self.rnn = nn.GRU(width, width, batch_first=True)
        elif mode == "dense":
            self.first = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,width), nn.SiLU())
            self.second = nn.Linear(2*width, width)
        elif mode == "glu":
            self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                       nn.GLU(), nn.Dropout(dropout), nn.Linear(width,width))
        elif mode in ("mean","gate","first","cross","linear"):
            if mode != "linear":
                self.block = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,width), nn.SiLU(),
                                           nn.Dropout(dropout), nn.Linear(width,width))
        else:
            raise ValueError(mode)
        if mode == "cross":
            self.pool = nn.MultiheadAttention(width, 4, batch_first=True)
            self.query = nn.Parameter(torch.randn(1,1,width)*.02)
        elif mode not in ("mean","first","linear"):
            self.gate = nn.Linear(width,1)

    def forward(self, g, depth):
        valid = self.steps[None] < depth[:,None]
        x = self.project(g.masked_fill(~valid[:,:,None], 0)) + self.pos
        if self.mode.startswith("transformer"):
            for layer in self.layers:
                x = layer(x, src_key_padding_mask=~valid)
        elif self.mode == "gru":
            with torch.autocast(x.device.type, enabled=False):
                x = self.rnn(x.float())[0]
        elif self.mode == "dense":
            x = x + self.second(torch.cat([x, self.drop(self.first(x))], -1))
        elif self.mode != "linear":
            x = x + self.block(x)
        if self.mode == "first":
            z = x[:,0]
        elif self.mode == "cross":
            z = self.pool(self.query.expand(len(x),-1,-1), x, x,
                          key_padding_mask=~valid, need_weights=False)[0][:,0]
        elif self.mode in ("mean","linear"):
            z = (x*valid[:,:,None]).sum(1)/depth[:,None]
        else:
            weight = self.gate(x).squeeze(-1).float().masked_fill(~valid,-torch.inf).softmax(-1)
            z = (x * weight[:,:,None]).sum(1)
        return self.drop(z)


class Variant(nn.Module):
    def __init__(self, mixer, width, rank, dropout, head, prior):
        super().__init__()
        self.mode, self.head, self.prior = mixer, head, prior
        self.memory = ExpertMemory(rank)
        self.layer = nn.Parameter(torch.randn(40,rank)*.1)
        self.horizon = nn.Embedding(40, rank)
        nn.init.normal_(self.horizon.weight, std=.10)
        self.norm = nn.LayerNorm(rank)
        self.bias = nn.Parameter(torch.zeros(40,256))
        self.register_buffer("base", torch.full((40,256), 8/256))
        self.strength = nn.Parameter(torch.full((40,1,1), 1.))
        if mixer != "history":
            self.mixer = Mixer(mixer, width, dropout)
            size = 2*rank if head == "film" else 40*rank
            self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,size))
        if head == "layer_attn":
            self.inter = nn.TransformerEncoderLayer(rank,4,rank*2,dropout,batch_first=True,
                                                    activation="gelu",norm_first=True)
        elif head == "residual":
            self.inter = nn.Sequential(nn.LayerNorm(rank),nn.Linear(rank,rank*2),nn.SiLU(),
                                       nn.Dropout(dropout),nn.Linear(rank*2,rank))
        if head == "temporal":
            self.scale = nn.Linear(rank,rank)
        self.gain = nn.Parameter(torch.full((40,1,1), .20 if prior else .5))

    def forward(self, g, depth, counts, horizons):
        state = self.memory(counts) + self.layer
        if self.mode != "history":
            latent = self.project(self.mixer(g, depth))
            if self.head == "film":
                a,b = latent.chunk(2,-1)
                state = state*(1+a[:,None].tanh()) + b[:,None]
            else:
                state = state + latent.reshape_as(state)
        if self.head == "layer_attn":
            state = self.inter(state)
        elif self.head == "residual":
            state = state + self.inter(state)
        h = horizons-1
        context = self.horizon(h).unsqueeze(-2)
        query = state[:,None] + context
        if self.head == "temporal":
            query = query + self.scale(context).tanh()*state[:,None]
        correction = self.memory.decode(self.norm(query))
        # Training-only empirical Bayes pseudo-counts per expert.
        baseline = (counts + self.prior*self.base).log() if self.prior else counts.log1p()
        return self.strength[h]*baseline[:,None] + self.gain[h]*correction + self.bias

    @torch.no_grad()
    def probabilities(self, *args):
        return self(*args).float().softmax(-1)
