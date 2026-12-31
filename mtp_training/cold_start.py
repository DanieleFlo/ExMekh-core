"""Phase 3 diagnostics. No test access before the frozen decision."""

import random

import numpy as np
import torch
from routing120.data import Slab
from routing120.metrics import PANEL_KS, Totals, autocast, masked_nll
from routing120.reference import ordered_experts, score
from routing120.train import microbatch

LENGTHS = range(5, 21)
MATCHED = (5, 10, 15, 20)


class Prefixes:
    """Retain only 20 input rows, separately keeping up to 140 route labels per response."""

    def __init__(self, data, split):
        if split not in ("val", "test"):
            raise ValueError(split)
        self.data, self.split = data, split
        seqs, keys, sizes = [], [], []
        labels = np.zeros((len(data.groups[split]), 140, 40, 8), dtype=np.uint8)
        for i in sorted(data.parts[split]):
            for j, domain, route, w, g, d in data.load(i, split):
                if len(g) < 20 or len(route) != len(g) + 40:
                    raise ValueError("Incomplete prefix cohort")
                n = min(len(route), 140)
                labels[len(keys), :n] = route[:n]
                sizes.append(n)
                keys.append([i, j])
                seqs.append(
                    (j, domain, route[:60].copy(), w[:60].copy(), g[:20].copy(), d[:20].copy())
                )
        if keys != [list(pair) for pair in data.groups[split]]:
            raise ValueError("Incomplete or unsorted cohort")
        self.keys = keys
        self.slab = Slab(seqs, data.device)
        self.labels = torch.from_numpy(labels).to(data.device)
        self.sizes = torch.tensor(sizes, device=data.device)
        self.mixed = [5 + i % 16 for i in range(len(keys))]
        random.Random(data.seed).shuffle(self.mixed)

    def inputs(self, start, stop, length, matched, weighted):
        # The anchor is the last observed token, never the first target.
        lengths = self.mixed[start:stop] if length is None else [length] * (stop - start)
        anchors = [20 * i + (19 if matched else l - 1) for i, l in enumerate(lengths, start)]
        cap = (length or 20) - 1
        args, _, _, age, domain = self.slab.inputs(
            anchors, len(anchors), False, history=cap, cycles=cap, weighted=weighted
        )
        dev = self.data.device
        extent = (self.sizes[start:stop] - age - 1).clamp(max=120)
        h = torch.arange(1, 121, device=dev).expand(len(anchors), -1)
        valid = h <= extent[:, None]
        rows = torch.arange(start, stop, device=dev)
        y = self.labels[rows[:, None], age[:, None] + torch.minimum(h, extent[:, None])].long()
        return args, y, h, valid, age, domain, extent

    @torch.inference_mode()
    def evaluate(self, model, c, length=None, matched=False):
        if (length is not None and length not in LENGTHS) or (matched and length not in MATCHED):
            raise ValueError(length)
        model.eval()
        dev = self.data.device
        prior = self.data.prior()
        micro = microbatch(self.data, c, 32, full=True)
        totals = {k: Totals(PANEL_KS, dev) for k in ("net", "classic")}
        loss = {k: torch.zeros((), device=dev, dtype=torch.float64) for k in totals}
        good = torch.ones((), device=dev, dtype=torch.bool)
        for start in range(0, len(self.keys), micro):
            stop = min(start + micro, len(self.keys))
            args, y, h, valid, age, domain, extent = self.inputs(
                start, stop, length, matched, c["weighted"]
            )
            observed = (
                torch.tensor(self.mixed[start:stop], device=dev) if length is None else length
            )
            for mask in ("rm", "mm"):
                good.logical_and_((args[mask].sum(-1) == observed).all())
            with autocast(dev):
                z = model(args, h, 120)
            good.logical_and_(torch.isfinite(z).all())
            loss["net"] += masked_nll(z.float().log_softmax(-1), y, valid)
            top = ordered_experts(z, max(PANEL_KS))
            totals["net"].update(top, y, h, valid, age, domain, extent)
            totals["net"].window(z, y, extent, True)
            del top, z
            raw = score(args["route"], args["index"], args["rm"], prior)
            logp = raw.log() - raw.sum(-1, keepdim=True).log()
            loss["classic"] += masked_nll(logp[:, None], y, valid)
            top = ordered_experts(raw, max(PANEL_KS))[:, None]
            totals["classic"].update(top, y, h, valid, age, domain, extent)
            totals["classic"].window(top, y, extent, False)
            del top
        if not good.item():
            raise ValueError("Invalid history or non-finite logits")
        results = {key: t.finish() for key, t in totals.items()}
        offsets = 20 if matched else (length or torch.tensor(self.mixed, device=dev))
        expected = ((self.sizes - offsets)[:, None] >= torch.arange(1, 121, device=dev)).sum(
            0
        ) * 320
        counts = expected.tolist()
        for name, value in results.items():
            if value["observations"][:120] != counts:
                raise ValueError("Inconsistent future target counts")
            value["loss"] = loss[name].item() / sum(counts)
        return results

    def sweep(self, model, c):
        natural = {str(k): self.evaluate(model, c, k) for k in LENGTHS}
        matched = {str(k): self.evaluate(model, c, k, True) for k in MATCHED if k < 20}
        matched["20"] = natural["20"]
        return {"natural": natural, "matched": matched}
