"""Matched recall panels, no look-ahead. Ranks of the 8 true experts per layer."""

import torch

from .reference import ordered_experts
from .reference import score as classic_score

# Extra reporting budgets are deliberately excluded from the selection score.
PANEL_KS = (8, 16, 32, 64, 90)
LARGE_KS = (32, 64, 90)
BANDS = [(1, 4), (5, 19), (20, 30), (31, 40), (41, 80), (81, 120)]
# Paired input interventions on the fixed validation panel, never used for selection.
ABLATIONS = {
    "senza MTP e storico": {"cycles": 0, "early": True, "history": 0},
    "senza MTP": {"cycles": 0, "early": True},
    "senza storico": {"history": 0},
}
PROBES = {
    "standard": {},
    **ABLATIONS,
    "prima del genitore": {"early": True},
    **{f"storico {k}": {"history": k} for k in (0, 1, 4, 16, 64, 128)},
    **{f"cicli {k}": {"cycles": k} for k in (0, 1, 4, 16)},
    **{f"MTP {k}": {"depth": k} for k in (2, 3)},
}


def autocast(device):
    return torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
    )


def masked_nll(log_probs, y, valid):
    """Sum over valid horizons, layers and the eight equally weighted targets."""
    selected = log_probs.expand(-1, y.size(1), -1, -1).gather(-1, y)
    return -selected.masked_fill(~valid[:, :, None, None], 0).sum()


class Totals:
    def __init__(self, ks, device, groups=0):
        if groups:
            self.hits = torch.zeros(groups, 120, device=device, dtype=torch.long)
            self.den = torch.zeros_like(self.hits)
        self.ks = ks
        self.windows = torch.zeros(len(ks) + 1, 3, device=device, dtype=torch.long)
        self.sums = torch.zeros(
            len(ks) + 1, 120 + 40 + 3 + 6 + 120, device=device, dtype=torch.long
        )

    def update(self, top, y, h, valid, age, domain, extent, group=None):
        # rank 255 denotes an expert outside the requested top-K.
        ranks = torch.full((*top.shape[:-1], 256), 255, device=y.device, dtype=torch.uint8)
        ranks.scatter_(
            -1,
            top,
            torch.arange(1, top.size(-1) + 1, device=y.device, dtype=torch.uint8).expand_as(top),
        )
        hits = ranks.expand(-1, h.size(1), -1, -1).gather(-1, y)
        agebin = torch.bucketize(age, torch.tensor([0, 4, 16, 64, 128], device=y.device))
        mask = valid[:, :, None].long()
        for row, k in zip(self.sums, (*self.ks, None), strict=True):
            x = (hits <= k).sum(-1) * mask if k else (8 * mask).expand(-1, -1, 40)
            z = x.sum(-1)
            if group is not None:
                # Full evaluation uses all horizons in order. Sum the three K
                # numerators before transfer; their denominators are identical.
                if k in (8, 16, 32):
                    self.hits.index_add_(0, group, z)
                elif k is None:
                    self.den.index_add_(0, group, z)
            row[:120].scatter_add_(0, (h - 1).flatten(), z.flatten())
            row[120:160] += x.sum((0, 1))
            row[160:163].scatter_add_(0, domain, z.sum(1))
            row[163:169].scatter_add_(0, agebin, z.sum(1))
            row[169:].scatter_add_(0, (h - 1).flatten(), (z * (extent == 120)[:, None]).flatten())

    def window(self, forecast, y, extent, network):
        # One fixed set per layer, reused across the entire future window.
        for j, length in enumerate((10, 40, 120)):
            keep = extent >= length
            if network:
                mass = forecast[:, :length].float().softmax(-1).sum(1)
                top = ordered_experts(mass, max(self.ks))
            else:
                top = forecast[:, 0]
            ranks = torch.full((*top.shape[:-1], 256), 255, device=y.device, dtype=torch.uint8)
            ranks.scatter_(
                -1,
                top,
                torch.arange(1, top.size(-1) + 1, device=y.device, dtype=torch.uint8).expand_as(
                    top
                ),
            )
            hits = ranks[:, None].expand(-1, length, -1, -1).gather(-1, y[:, :length])
            for i, k in enumerate(self.ks):
                self.windows[i, j] += ((hits <= k).sum((1, 2, 3)) * keep).sum()
            self.windows[-1, j] += keep.sum() * length * 320

    def finish(self):
        counts = self.sums[-1]
        result = {"observations": counts.tolist()}
        for k, r in zip(self.ks, self.sums[:-1], strict=True):
            values = [
                x / n if n else None
                for x, n in zip(r.tolist(), result["observations"], strict=True)
            ]

            def mean(a, b, values=values):
                vals = [v for v in values[a - 1 : b] if v is not None]
                return sum(vals) / len(vals) if vals else None

            window = [
                x / n if n else None
                for x, n in zip(
                    self.windows[self.ks.index(k)].tolist(), self.windows[-1].tolist(), strict=False
                )
            ]
            result[str(k)] = {
                "window": window,
                "h": values[:120],
                "layer": values[120:160],
                "domain": values[160:163],
                "age": values[163:169],
                "common": values[169:],
                "bands": [mean(a, b) for a, b in BANDS],
                "avg": mean(1, 120),
            }
        # Equal weight to three practical cache sizes and six horizon bands.
        score = [v for k in ("8", "16", "32") for v in result[k]["bands"] if v is not None]
        if len(score) != 18:
            raise ValueError("Incomplete validation bands")
        result["score"] = sum(score) / len(score)
        if hasattr(self, "hits"):
            result["by_response"] = {"hits": self.hits.tolist(), "den": self.den.tolist()}
        return result


@torch.inference_mode()
def evaluate(
    model, data, split, ks, micro, panel=True, probe="standard", weighted=False, with_classic=True
):
    model.eval()
    groups = 0 if panel else len(data.groups[split])
    totals = {"net": Totals(ks, data.device, groups)}
    if with_classic:
        totals.update(classic=Totals(ks, data.device, groups), lfu128=Totals(ks, data.device))
        # Same immutable train-only profile for all models, independent of weights.
        prior = data.prior()
    # Reuse the same forward pass as panel Recall. Accumulate sums, never
    # averages of batches with different numbers of valid labels.
    losses = {
        name: torch.zeros((), device=data.device, dtype=torch.float64)
        for name in totals
        if panel and name != "lfu128"
    }
    finite = torch.ones((), dtype=torch.bool, device=data.device)
    seen = 0
    for slab, start, n in data.batches(split, micro, panel=panel):
        args, anchor, extent, age, domain = slab.inputs(
            start, n, False, weighted=weighted, **PROBES[probe]
        )
        if panel:
            seq = torch.arange(seen, seen + n, device=data.device)
            h = torch.stack([a + seq % (b - a + 1) for a, b in BANDS], 1)
        else:
            h = torch.arange(1, 121, device=data.device).expand(n, -1)
        valid = h <= extent[:, None]
        y = slab.routes[anchor[:, None] + torch.minimum(h, extent[:, None])].long()
        with autocast(data.device):
            z = model(args, h, 120)
        finite.logical_and_(torch.isfinite(z).all())
        top = ordered_experts(z, max(ks))
        if panel:
            losses["net"] += masked_nll(z.float().log_softmax(-1), y, valid)
        else:
            totals["net"].window(z, y, extent, True)
        del z
        group = None if panel else slab.group[start : start + n]
        totals["net"].update(top, y, h, valid, age, domain, extent, group)
        if with_classic:
            raw = classic_score(args["route"], args["index"], args["rm"], prior)
            best = ordered_experts(raw, max(ks))[:, None]
            if panel:
                # The train-only smoothed prior makes every score positive.
                # Convert these counts to mass without changing their order.
                log_probs = raw.log() - raw.sum(-1, keepdim=True).log()
                losses["classic"] += masked_nll(log_probs[:, None], y, valid)
            totals["classic"].update(best, y, h, valid, age, domain, extent, group)
            selection = start if isinstance(start, list) else slice(start, start + n)
            legacy = slab.classic128(max(ks))[selection][:, None].long()
            totals["lfu128"].update(legacy, y, h, valid, age, domain, extent)
            if not panel:
                totals["classic"].window(best, y, extent, False)
                totals["lfu128"].window(legacy, y, extent, False)
        seen += n
    if not finite.item():
        raise FloatingPointError("Non-finite evaluation logits")
    if seen != (min(data.panel, data.size[split]) if panel else data.size[split]):
        raise ValueError("Incomplete evaluation")
    results = {name: t.finish() for name, t in totals.items()}
    for name, value in losses.items():
        results[name]["loss"] = value.item() / sum(results[name]["observations"][:120])
    if not panel:
        # Derive the number of usable origins independently of the tensor masks.
        # Each response of length n supplies max(0,n+40-h) origins at h>40.
        import numpy as np

        sizes = np.asarray([data.parts[split][i][j] for i, j in data.groups[split]])
        expected = 320 * np.maximum(0, sizes[:, None] - np.maximum(0, np.arange(1, 121) - 40))
        for entry in results.values():
            if not np.array_equal(expected.sum(0), entry["observations"][:120]):
                raise ValueError("Invalid horizon denominators")
            if "by_response" in entry and not np.array_equal(expected, entry["by_response"]["den"]):
                raise ValueError("Invalid response alignment")
    return results
