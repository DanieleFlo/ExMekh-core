"""Rank on validation only, then retrain the top N and report held-out recall."""
import argparse
import json
from pathlib import Path
import time
import hashlib

import torch

from allenamento import amp, hits, restore, train, write_json
from dati.tracce import Traces
from esegui import DEFAULT, ROOT
from classico import compare


@torch.inference_mode()
def exhaustive(model, data, idx, batch):
    h = torch.arange(1,41,device=idx.device)
    totals = torch.zeros(2,40,device=idx.device,dtype=torch.long)
    for part in idx.split(batch):
        g,depth,counts,y = data.batch(part,h)
        with amp(idx.device):
            scores = model(g,depth,counts,h)
        top = scores.topk(16).indices
        # Avoid materializing all 16 x 8 pairwise comparisons.
        rank = torch.full_like(scores,17,dtype=torch.uint8)
        rank.scatter_(-1,top,torch.arange(1,17,device=idx.device,dtype=torch.uint8).expand_as(top))
        correct = rank.gather(-1,y)
        for i,k in enumerate((8,16)):
            totals[i] += (correct<=k).sum((0,2,3))
    recall = totals.double()/(len(idx)*320)
    return {f"model@{k}":dict(per_horizon=x.tolist(),r1_4=x[:4].mean().item(),
                              r20_30=x[19:30].mean().item(),r1_40=x.mean().item(),
                              score=(x[19:30].mean()+x.mean()).item()/2)
            for x,k in zip(recall,(8,16))}


def read(path):
    return json.loads(path.read_text())


def phase_run(data, phase, cfg, out, candidates):
    root = out/phase
    root.mkdir(exist_ok=True)
    rows = []
    for i,c in enumerate(candidates,1):
        key = c["name"]
        dest = root/key
        print(f"START {phase} {i}/{len(candidates)} {key}",flush=True)
        if not (dest/"validation.json").exists():
            if (dest/"metrics.json").exists() and (dest/"best.pt").exists():
                result = read(dest/"metrics.json")
            else:
                result = train(data,phase,cfg,c,dest)
            model = restore(dest/"best.pt",data.g.device)
            metrics = exhaustive(model,data,data.indices(phase,"val"),cfg["eval_batch"])
            write_json(dest/"validation.json",metrics)
            del model
        result = read(dest/"metrics.json")
        validation = read(dest/"validation.json")["model@8"]
        row = dict(candidate=c, parameters=result["parameters"], best_epoch=result["epoch"],
                   epochs=len(result["history"]), seconds=sum(e["seconds"] for e in result["history"]),
                   sha256=hashlib.sha256((dest/"best.pt").read_bytes()).hexdigest(),
                   **{k:v for k,v in validation.items() if k != "per_horizon"})
        rows.append(row)
        rows.sort(key=lambda x:(-x["score"],x["parameters"]))
        write_json(root/"ranking.json",rows)
        print(f"DONE {phase} {key} {row['score']:.6f} best {rows[0]['candidate']['name']}",flush=True)
    # Freeze ranking before reading any test labels for scoring.
    selected = rows[:cfg["top"]]
    write_json(root/"selected.json",selected)
    if not (root/"classic.json").exists():
        compare(data,phase,root)
    for r in (selected[:1] if phase=="pilot" else selected):
        dest = root/r["candidate"]["name"]
        if not (dest/"test.json").exists():
            model = restore(dest/"best.pt",data.g.device)
            test = exhaustive(model,data,data.indices(phase,"test"),cfg["eval_batch"])
            write_json(dest/"test.json",test)
            print("TEST",phase,dest.name,test["model@8"]["r20_30"],flush=True)
            del model
    return [r["candidate"] for r in selected]


def run(args):
    torch.set_num_threads(6)
    torch.backends.mha.set_fastpath_enabled(False)
    cfg = read(args.config)
    names = [c["name"] for c in cfg["candidates"]]
    if (not args.name.isidentifier() or not all(n.isidentifier() for n in names)
            or len(set(names)) != len(names) or not 1<=cfg["top"]<=len(names)):
        raise ValueError("Invalid run name, candidates or finalist count")
    out = ROOT/"risultati"/args.name
    out.mkdir(exist_ok=True,parents=True)
    data = Traces(args.dataset,cfg["seed"],cfg["fraction"])
    if args.device=="cuda" and torch.cuda.mem_get_info()[0]<sum(
            v.nbytes for v in vars(data).values() if torch.is_tensor(v))+3*1024**3:
        raise RuntimeError("Insufficient free CUDA memory")
    meta = dict(manifest=data.sha, config=cfg, stats=data.stats, torch=str(torch.__version__),
                device=torch.cuda.get_device_name() if args.device=="cuda" else "cpu")
    if (out/"run.json").exists():
        if read(out/"run.json")!=meta or not args.resume:
            raise ValueError("Use a new name or resume with identical config and data")
    else:
        write_json(out/"run.json",meta)
        write_json(out/"split.json",data.splits)
    data.to(args.device)
    if args.phase!="full":
        chosen = phase_run(data,"pilot",cfg,out,cfg["candidates"])
    else:
        chosen = [r["candidate"] for r in read(out/"pilot"/"selected.json")]
    if args.phase!="pilot":
        phase_run(data,"full",cfg,out,chosen)
    print("COMPLETE",args.name,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=ROOT/"config"/"ricerca.json")
    p.add_argument("--dataset",type=Path,default=DEFAULT)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--phase",choices=["pilot","full","both"],default="both")
    p.add_argument("--name",required=True)
    p.add_argument("--resume",action="store_true")
    run(p.parse_args())
