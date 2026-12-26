"""Shared encoder for observed cycles, distinct direct and free-running decoders."""

import math

import torch
import torch.nn.functional as F
from torch import nn

NAMES = {
    "linear": "Linear Sum",
    "gru": "GRU",
    "hybrid": "Transformer + GRU",
    "direct": "Transformer diretto",
    "ssd": "Mamba-2 SSD",
    "axial": "Transformer assiale",
    "tcn": "TCN causale",
    "gru_attn": "GRU + attenzione",
    "ssd_attn": "Mamba-2 SSD + attenzione",
    "seq2seq": "Transformer encoder-decoder",
}
AR = {"hybrid", "gru", "gru_attn", "ssd", "ssd_attn"}


class Attention(nn.Module):
    """External time uses distances in real positions, including gaps."""

    def __init__(self, d, heads, p):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.heads = heads
        self.qkv = nn.Linear(d, d * 3)
        self.out = nn.Sequential(nn.Linear(d, d), nn.Dropout(p))
        self.ff = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(2 * d, d),
            nn.Dropout(p),
        )
        freq = 10000.0 ** (-torch.arange(0, d // heads, 2) / (d // heads))
        theta = torch.arange(-200, 1, 8)[:, None] * freq
        self.register_buffer("phase", torch.stack([theta.cos(), theta.sin()]))

    def rotate(self, x):
        a, b = x.chunk(2, -1)
        cos, sin = self.phase.to(x.dtype)
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
        )
        y = F.scaled_dot_product_attention(self.rotate(q), self.rotate(k), v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class SSD(nn.Module):
    """Short-context Mamba-2 variant. Dense semiseparable form, one B/C group."""

    def __init__(self, d, heads, p):
        super().__init__()
        self.h, self.d, self.state = heads, d, 32
        self.norm = nn.LayerNorm(d)
        self.project = nn.Linear(d, 4 * d + 64 + heads)
        self.conv = nn.Conv1d(2 * d + 64, 2 * d + 64, 4, groups=2 * d + 64, padding=3)
        self.log_a = nn.Parameter(torch.linspace(0, 2, heads))
        self.dt_bias = nn.Parameter(torch.linspace(-4, -2, heads))
        self.skip = nn.Parameter(torch.ones(heads))
        self.out = nn.Sequential(nn.RMSNorm(2 * d), nn.Linear(2 * d, d), nn.Dropout(p))

    def forward(self, x):
        b, t, d = x.shape
        gate, u, dt = self.project(self.norm(x)).split([2 * d, 2 * d + 64, self.h], -1)
        u = F.silu(self.conv(u.transpose(1, 2))[:, :, :t].transpose(1, 2))
        value, B, C = u.split([2 * d, 32, 32], -1)
        value = value.reshape(b, t, self.h, -1).transpose(1, 2)
        dt = F.softplus(dt.float() + self.dt_bias).transpose(1, 2)
        acc = (-self.log_a.exp()[None, :, None] * dt).cumsum(-1)
        decay = (acc.unsqueeze(-1) - acc.unsqueeze(-2)).clamp_max(0).exp().tril()
        matrix = (C @ B.transpose(1, 2))[:, None] * decay
        y = matrix @ (value * dt.unsqueeze(-1))
        y = y + value * self.skip[None, :, None, None]
        return x + self.out(y.transpose(1, 2).reshape(b, t, -1) * F.silu(gate))


class TemporalConv(nn.Module):
    def __init__(self, d, p, dilation):
        super().__init__()
        self.pre = nn.LayerNorm(d)
        self.pad = dilation * 2
        self.net = nn.Sequential(
            nn.Conv1d(d, 2 * d, 3, dilation=dilation),
            nn.SiLU(),
            nn.Conv1d(2 * d, d, 1),
            nn.Dropout(p),
        )

    def forward(self, x):
        y = F.pad(self.pre(x).transpose(1, 2), (self.pad, 0))
        return x + self.net(y).transpose(1, 2)


class Forecaster(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, r, layers, heads = c["shape"]
        a, p = c["arch"], c["dropout"]
        if a not in NAMES:
            raise ValueError(a)
        self.arch, self.block, self.rank = a, c["block"], r
        self.table = nn.Embedding(40 * 256, r)
        self.expert = nn.Sequential(nn.LayerNorm(40 * r), nn.Linear(40 * r, d))
        self.shared = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, d), nn.SiLU())
        self.inner = nn.Parameter(torch.randn(4, d) * 0.02)
        self.pool = nn.Linear(d, 1)
        self.empty = nn.Parameter(torch.zeros(d))
        self.signals = nn.Linear(2, d, bias=False)
        self.dropout = nn.Dropout(p)
        if a == "axial":
            self.axis = nn.MultiheadAttention(d, heads, batch_first=True)
        self.temporal = nn.ModuleList()
        if a.startswith("gru"):
            self.gru = nn.GRU(d, d, layers, batch_first=True, dropout=p if layers > 1 else 0.0)
        elif a != "linear":
            for j in range(layers):
                if a == "tcn":
                    block = TemporalConv(d, p, 2**j)
                elif a.startswith("ssd"):
                    block = SSD(d, heads, p)
                else:
                    block = Attention(d, heads, p)
                self.temporal.append(block)
        if a.endswith("_attn"):
            self.read = nn.MultiheadAttention(d, heads, batch_first=True)
        if a == "seq2seq":
            self.cross = nn.TransformerDecoderLayer(
                d, heads, d * 2, dropout=p, batch_first=True, norm_first=True
            )
            self.cross_query = nn.Embedding(120, d)
        if a in AR:
            self.cell = nn.GRUCell(d, d)
        self.to_layers = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 40 * r))
        self.h = nn.Embedding(120, r)
        nn.init.normal_(self.h.weight, std=0.10)
        self.norm = nn.LayerNorm(r)
        self.strength = nn.Parameter(torch.ones(120, 1, 1))
        self.gain = nn.Parameter(torch.full((120, 1, 1), 0.2))
        self.recent = nn.Parameter(torch.zeros(120, 1, 1))
        self.bias = nn.Parameter(torch.zeros(40, 256))
        self.register_buffer("prior", torch.full((40, 256), 8 / 256))

    def encode(self, g, depth, route, weight, index, rm, mm, counts, latest):
        valid = torch.arange(4, device=g.device) < depth[:, None]
        x = self.shared(g.float()) + self.inner
        if self.arch == "axial":
            x = x + self.axis(x, x, x, key_padding_mask=~valid, need_weights=False)[0]
        att = self.pool(x).squeeze(-1).masked_fill(~valid, -torch.inf).softmax(-1)
        x = (att[..., None] * x).sum(1)
        ids = route + torch.arange(40, device=g.device)[None, :, None] * 256
        w = None if weight is None else F.normalize(weight.float(), p=1, dim=-1).reshape(-1, 8)
        pooled = F.embedding_bag(
            ids.reshape(-1, 8), self.table.weight, mode="sum", per_sample_weights=w
        )
        e = self.expert(pooled.reshape(len(x), -1))
        # One projection per unique position. 25 history patches plus current turn.
        observed = e[index] * rm[..., None] + x[index] * mm[..., None]
        observed = observed + self.signals(torch.stack([rm, mm], -1).float())
        patches = observed[:, :200].reshape(len(index), 25, 8, -1).mean(2)
        last = observed[:, 200:] + self.empty
        z = self.dropout(torch.cat([patches, last], 1))
        if self.arch == "linear":
            z = z[:, -1:] + z[:, :-1].mean(1, keepdim=True)
        if self.arch.startswith("gru"):
            # Avoid mixed-precision RNN dtype differences between CPU and CUDA.
            with torch.autocast(device_type=g.device.type, enabled=False):
                z = self.gru(z.float())[0]
        for layer in self.temporal:
            z = layer(z)
        if self.arch.endswith("_attn"):
            z = z[:, -1:] + self.read(z[:, -1:], z, z, need_weights=False)[0]
        base = (counts + 16 * self.prior).log()
        recency = torch.where(latest > 0, torch.exp((latest.float() - 201) / 16), 0.0)
        return z, base, recency

    def decode(self, state, h, base, recent):
        # [batch, queried horizons, layers, rank] -> scores of 256 expert IDs.
        query = self.norm(state + self.h(h).unsqueeze(-2))
        b, n = h.shape
        bank = self.table.weight.view(40, 256, -1)
        dots = query.reshape(b * n, 40, -1).transpose(0, 1).bmm(bank.transpose(1, 2))
        dots = dots.transpose(0, 1).reshape(b, n, 40, 256) / math.sqrt(self.rank)
        return (
            self.strength[h] * base[:, None]
            + self.gain[h] * dots
            + self.recent[h] * recent[:, None]
            + self.bias
        )

    def predict(self, encoded, h, limit):
        """One-based queries. No target routes or future MTP in the decoder."""
        z, base, recent = encoded
        h = h - 1
        b = len(z)
        if self.arch == "seq2seq":
            # Independent queries make predictions invariant to other requested horizons.
            q = self.cross_query(h)
            mask = ~torch.eye(h.size(1), device=h.device, dtype=torch.bool)
            state = self.to_layers(self.cross(q, z, tgt_mask=mask)).view(b, h.size(1), 40, -1)
        elif self.arch in AR:
            hidden = z[:, -1]
            states = []
            for start in range(0, limit, self.block):
                state = self.to_layers(hidden).reshape(b, 40, -1)
                states.append(state)
                if start + self.block >= limit:
                    break
                # Feed the expected expert embedding at each block boundary back into the GRU.
                boundary = torch.full(
                    (b, 1), start + self.block - 1, device=h.device, dtype=torch.long
                )
                probs = self.decode(state[:, None], boundary, base, recent)[:, 0].softmax(-1)
                emb = probs.transpose(0, 1).bmm(self.table.weight.view(40, 256, -1))
                u = self.expert(emb.transpose(0, 1).reshape(b, -1))
                with torch.autocast(device_type=u.device.type, enabled=False):
                    hidden = self.cell(u.float(), hidden.float())
            state = torch.stack(states, 1)[
                torch.arange(b, device=h.device)[:, None], h // self.block
            ]
        else:
            state = self.to_layers(z[:, -1]).view(b, 1, 40, -1)
        return self.decode(state, h, base, recent)

    def forward(self, inputs, h, limit=120):
        return self.predict(self.encode(**inputs), h, limit)

    @torch.no_grad()
    def probabilities(self, inputs, h):
        return self(inputs, h, int(h.max())).float().softmax(-1)
