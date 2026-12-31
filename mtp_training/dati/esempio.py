"""Inspect a single example using CPU, without loading the complete dataset."""
import json
from pathlib import Path

import numpy as np
import torch

from .tracce import lfu, records, paired_mtp4


@torch.inference_mode()
def example(model, dataset, horizon=25, layer=15, anchor=64):
    if not (1 <= horizon <= 40 and 0 <= layer < 40 and anchor >= 0):
        raise ValueError("Check horizon (1-40), layer (0-39) and anchor")
    root = Path(dataset)
    for sh in json.loads((root/"manifest.json").read_text())["shards"]:
        pairs = paired_mtp4(records(root/sh["file"]), root/sh["mtp4_file"])
        for meta, ((_, ids, _, _), (_, cycles)) in zip(sh["sequences"], pairs, strict=True):
            if meta["split"] != "test" or anchor >= len(cycles):
                continue
            g = torch.from_numpy(cycles["hidden"][anchor].astype(np.float32))[None]
            depth = torch.tensor([int(cycles["steps"][anchor])])
            counts = torch.from_numpy(lfu(ids, anchor+1)[-1:]).float()
            prob = model.probabilities(g, depth, counts, torch.tensor([horizon]))
            predicted = prob[0, 0, layer].topk(8).indices.tolist()
            truth = ids[anchor+horizon, layer].tolist()
            return dict(domain=meta["domain"], anchor=anchor, horizon=horizon, layer=layer,
                        predicted=predicted, actual=truth, hits=sorted(set(predicted) & set(truth)))
    raise ValueError("No matching test sequence")
