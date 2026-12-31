"""Post-selection tests only. Never used to reorder finalists."""
import argparse
from pathlib import Path
import numpy as np
import torch

from allenamento import amp, restore, write_json
from classico import classic_top16
from dati.tracce import Traces
from esegui import DEFAULT, ROOT
from ricerca import read


@torch.inference_mode()
def measure(model, data):
    idx = data.indices("pilot","val")[:1]
    result = {}
    for length in (4,40):
        h = torch.arange(1,length+1,device=idx.device)
        g,d,c,_ = data.batch(idx,h)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(201)]
        with amp(idx.device):
            for _ in range(30):
                model(g,d,c,h).topk(8)
            events[0].record()
            for e in events[1:]:
                model(g,d,c,h).topk(8)
                e.record()
        torch.cuda.synchronize()
        ms = [a.elapsed_time(b) for a,b in zip(events,events[1:])]
        result[str(length)] = dict(median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)))
    return result


@torch.inference_mode()
def paired(data, models):
    """Same test ordering and batch shapes as exhaustive evaluation."""
    idx = data.indices("full","test")
    h = torch.arange(1,41,device=idx.device)
    splits = [data.ranges[key] for key in data.splits["full"]["test"]]
    sizes = [hi-lo for lo,hi in splits]
    classic = torch.cat([classic_top16(data.route[data.anchors[lo:hi]],data.counts[lo:hi])[:,:,:8]
                         for lo,hi in splits])
    totals = []
    by_layer = torch.zeros(3,40,40,device=idx.device,dtype=torch.long)
    offset = 0
    for part in idx.split(64):
        g,d,c,y = data.batch(part,h)
        row = []
        def collect(ids):
            good = (ids.unsqueeze(-1)==y.unsqueeze(-2)).any(-2).sum(-1)
            by_layer[len(row)] += good.sum(0)
            row.append(good[:,19:30].sum((1,2)))

        for net in models:
            with amp(idx.device):
                logits = net(g,d,c,h)
            collect(logits.topk(16).indices[..., :8])
        collect(classic[offset:offset+len(part),None])
        totals.append(torch.stack(row,dim=-1))
        offset += len(part)
    counts = torch.cat(totals)
    sequences = torch.stack([x.sum(0) for x in counts.split(sizes)]).cpu().numpy()
    weights = np.array(sizes)*11*320
    sample = np.random.default_rng(35).integers(len(sizes),size=(5000,len(sizes)))
    recall = sequences[sample].sum(1) / weights[sample].sum(1)[:,None]
    point = sequences.sum(0)/weights.sum()
    report = dict(recall=point.tolist(),n_sequences=len(sizes))
    for j,key in enumerate(("gate32","classic"),start=1):
        diff = recall[:,0]-recall[:,j]
        report[key] = dict(delta=float(point[0]-point[j]),ci95=np.quantile(diff,[.025,.975]).tolist())
    domains = np.array([data.domains[key] for key in data.splits["full"]["test"]])
    report["domains"] = {key: (sequences[domains==key].sum(0)/weights[domains==key].sum()).tolist()
                         for key in sorted(set(domains.tolist()))}
    report["by_layer"] = (by_layer.double()/(len(idx)*8)).tolist()
    return report


def run(args):
    torch.set_num_threads(6)
    torch.backends.mha.set_fastpath_enabled(False)
    folder = ROOT/"risultati"/args.name
    full = folder/"full"
    ranking = read(full/"selected.json")
    meta = read(folder/"run.json")
    cfg = meta["config"]
    if len(ranking)!=cfg["top"] or not all((full/r["candidate"]["name"]/"test.json").exists()
                                           for r in ranking):
        raise ValueError("Missing finalists")
    data = Traces(args.dataset,cfg["seed"],cfg["fraction"])
    previous = ROOT/"risultati"/"q6_01"
    if data.sha!=meta["manifest"] or data.sha!=read(previous/"run.json")["manifest"]:
        raise ValueError("Dataset changed")
    data.to("cuda")
    paths = {r["candidate"]["name"]:full/r["candidate"]["name"]/"best.pt" for r in ranking}
    paths["gate32"] = previous/"full"/"gate32"/"best.pt"
    models = {k:restore(p,"cuda") for k,p in paths.items()}
    latencies = {k:measure(model,data) for k,model in models.items()}
    stats = paired(data,[next(iter(models.values())),models["gate32"]])
    print("Paired R@8 +20..30",{k:v for k,v in stats.items() if k!="by_layer"},flush=True)
    write_json(full/"diagnostics.json",dict(latency=latencies,paired=stats))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,default=DEFAULT)
    p.add_argument("--name",required=True)
    run(p.parse_args())
