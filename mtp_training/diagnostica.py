"""Frozen-model diagnostics. No re-selection on the test set."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from allenamento import amp, hits, restore, train, write_json
from dati.tracce import Traces
from esegui import DEFAULT, ROOT


@torch.inference_mode()
def paired(model, data, batch):
    """Paired bootstrap of the improvement, sampling entire test sequences."""
    device = data.g.device
    h = torch.arange(20, 31, device=device)
    pairs = []
    for key in data.splits["full"]["test"]:
        idx = torch.arange(*data.ranges[key], device=device)
        delta = torch.zeros((), device=device, dtype=torch.long)
        for part in idx.split(batch):
            g, depth, counts, y = data.batch(part, h)
            with amp(device):
                pred = model(g, depth, counts, h)
            delta += (hits(pred.topk(16).indices[..., :8], y)
                      - hits(counts[:, None].topk(16).indices[..., :8], y)).sum()
        pairs.append([delta.item(), len(idx)*11*320])
    pairs = np.asarray(pairs)
    rng = np.random.default_rng(35)
    draws = pairs[rng.integers(len(pairs), size=(5000, len(pairs)))].sum(1)
    return dict(delta=pairs[:, 0].sum()/pairs[:, 1].sum(), sequences=len(pairs),
                ci95=np.quantile(draws[:, 0]/draws[:, 1], [.025, .975]).tolist())


@torch.inference_mode()
def latency(model, data):
    """Batch one. Inputs already on GPU, includes top-k but not host transfers."""
    idx = data.indices("pilot", "val")[:1]
    result = {}
    for length in (4, 40):
        h = torch.arange(1, length+1, device=idx.device)
        g, depth, counts, _ = data.batch(idx, h)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(201)]
        with amp(idx.device):
            for _ in range(30):
                model(g, depth, counts, h).topk(8)
            events[0].record()
            for e in events[1:]:
                model(g, depth, counts, h).topk(8)
                e.record()
        torch.cuda.synchronize()
        ms = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        result[str(length)] = dict(median_ms=float(np.median(ms)),
                                   p95_ms=float(np.percentile(ms, 95)))
    return result


def diagnose(name, dataset, device):
    folder = ROOT/"risultati"/name
    info = json.loads((folder/"full"/"summary.json").read_text())
    cfg, winner = info["config"], info["winner"]
    data = Traces(dataset, cfg["seed"], cfg["fraction"]).to(device)
    if data.sha != info["manifest"]:
        raise ValueError("Manifest changed")
    path = folder/"diagnostica"
    path.mkdir(exist_ok=False)
    experiments = {"solo_mtp": dict(history=False), "mtp_con_frequenze": dict(pool=False),
                   "solo_storia": dict(draft=False)}
    scores = {"completa": json.loads((folder/"pilot"/winner["name"]/"metrics.json").read_text())["best"]}
    for key, changes in experiments.items():
        candidate = {**winner, "name": key, **changes}
        scores[key] = train(data, "pilot", cfg, candidate, path/key)["best"]
    model = restore(folder/"full"/winner["name"]/"best.pt", device)
    stats = dict(pilot_validation=scores, bootstrap=paired(model, data, cfg["eval_batch"]))
    if device == "cuda":
        stats["latency"] = latency(model, data)
    write_json(path/"summary.json", stats)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(8)
    diagnose(args.name, args.dataset, args.device)
