"""Causal offline ranking for the recent-frequency policy with recency ties."""
import argparse
from pathlib import Path
import json

import torch

from allenamento import sampled_horizons, write_json


def classic_top16(routes, counts):
    """Inputs contain one sequence only. No prefill, profile or cache state."""
    n = len(counts)
    at = torch.arange(1, n+1, device=counts.device, dtype=torch.int32)[:, None, None]
    last = torch.zeros_like(counts, dtype=torch.int32)
    last.scatter_(-1, routes[:n].long(), at.expand(n, 40, 8))
    latest = torch.cummax(last, dim=0).values
    # Prefer greater frequency, then latest use, then smallest ID.
    score = (counts.int() * (n+1) + latest) * 256 - torch.arange(
        256, device=counts.device, dtype=torch.int32)
    return score.topk(16).indices


@torch.inference_mode()
def classic(data, phase, split):
    device = data.g.device
    sums = torch.zeros((2,40), device=device, dtype=torch.long)
    sizes = torch.zeros(40, device=device, dtype=torch.long)
    for key in data.splits[phase][split]:
        lo, hi = data.ranges[key]
        idx = torch.arange(lo, hi, device=device)
        anchor = data.anchors[idx]
        ids = data.route[anchor]
        top = classic_top16(ids, data.counts[idx])
        h = (sampled_horizons(idx, False) if split == "val" else
             torch.arange(1,41,device=device).expand(len(idx),-1))
        actual = data.route[anchor[:, None]+h].long()
        ranks = torch.full((len(idx),40,256), 17, device=device, dtype=torch.uint8)
        ranks.scatter_(-1, top, torch.arange(1,17,device=device,dtype=torch.uint8).expand_as(top))
        retrieved = ranks[:,None].expand(-1,h.shape[1],-1,-1).gather(-1, actual)
        sizes.scatter_add_(0, h.flatten()-1, torch.full_like(h.flatten(),320))
        for i,k in enumerate((8,16)):
            hits = (retrieved <= k).sum((-1,-2))
            sums[i].scatter_add_(0, h.flatten()-1, hits.flatten())
    if not torch.all(sizes):
        raise ValueError("Missing validation or test horizons")
    result = {}
    for k, x in zip((8,16), sums.double()/sizes):
        result[f"classic@{k}"] = dict(per_horizon=x.tolist(), r1_4=x[:4].mean().item(),
                                      r20_30=x[19:30].mean().item(), r1_40=x.mean().item(),
                                      score=(x[19:30].mean()+x.mean()).item()/2)
    return result


def compare(data, phase, folder):
    report = {split:classic(data, phase, split) for split in ("val","test")}
    write_json(folder/"classic.json", report)
    print(phase, "classic R@8 +20…30", report["test"]["classic@8"]["r20_30"])


if __name__ == "__main__":
    from dati.tracce import Traces
    from esegui import DEFAULT, ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(6)
    out = ROOT/"risultati"/args.name
    meta = json.loads((out/"run.json").read_text())
    cfg = meta["config"]
    data = Traces(args.dataset, cfg["seed"], cfg["fraction"])
    if data.sha != meta["manifest"]:
        raise ValueError("Wrong manifest")
    for phase in ("pilot","full"):
        if (out/phase/"summary.json").exists():
            compare(data, phase, out/phase)
