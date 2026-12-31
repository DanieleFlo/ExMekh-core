import argparse
import json
import os
from pathlib import Path

import torch

from allenamento import run_phase, write_json
from dati.tracce import Traces
from classico import compare

ROOT = Path(__file__).resolve().parent
DEFAULT = Path(os.environ.get("MTP_DATA", "/home/daniele/ds4/.test-tmp/qwen4-mep-20261208/dataset-mtp4"))


def execute(phase, name, device, cfg, dataset=DEFAULT):
    out = ROOT/"risultati"/name
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Choose a simple experiment name")
    if phase not in ("pilot", "full", "both"):
        raise ValueError(phase)
    phases = ("pilot", "full") if phase == "both" else (phase,)
    if any((out/p).exists() for p in phases):
        raise FileExistsError("Choose another experiment name to protect existing checkpoints")
    names = [c["name"] for c in cfg["candidates"]]
    if not names or len(set(names)) != len(names) or any(not n.isidentifier() for n in names):
        raise ValueError("Unique candidate identifiers required")
    if not 1 <= cfg["epochs"] <= 100 or cfg["patience"] < 1:
        raise ValueError("Invalid epochs or patience")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    print("Checking SHA-256 and sequence alignment...", flush=True)
    traces = Traces(dataset, cfg["seed"], cfg["fraction"])
    print(traces.stats, flush=True)
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        required = sum(x.nbytes for x in vars(traces).values() if torch.is_tensor(x))
        if free < required + 3*1024**3:
            raise RuntimeError("Insufficient free CUDA memory for resident data and activations")
    traces.to(device)
    out.mkdir(exist_ok=True, parents=True)
    meta = dict(manifest=traces.sha, stats=traces.stats, config=cfg, torch=str(torch.__version__),
                device=torch.cuda.get_device_name() if device=="cuda" else "cpu")
    if phase == "full":
        previous = json.loads((out/"run.json").read_text())
        if any(previous[k]!=meta[k] for k in ("manifest","config","stats")):
            raise ValueError("Experiment changed since pilot")
    else:
        write_json(out/"run.json", meta)
        write_json(out/"split.json", traces.splits)
    reports = []
    for p in phases:
        reports.append(run_phase(traces, p, cfg, out))
        compare(traces, p, out/p)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["pilot", "full", "both"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT)
    parser.add_argument("--config", type=Path, default=ROOT/"config"/"base.json")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    execute(args.phase, args.name, args.device, json.loads(args.config.read_text()), args.dataset)
