"""Short training run on an immutable Q8 snapshot, excluding test."""
import fcntl
import json
import time

import torch

import scala5m as lab
from raccolta5m import ROOT,DATA,digest,gpu_idle,write
from allenamento import restore


def main():
    with (ROOT/"pipeline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gpu_idle()
        if (ROOT/"error.json").exists():
            (ROOT/"error.json").replace(ROOT/f"error-{time.time_ns()}.json")
        torch.set_num_threads(6)
        torch.backends.mha.set_fastpath_enabled(False)
        source=DATA/"manifest.json"
        manifest=lab.read(source)
        dest=ROOT/"prove"/str(manifest["origins"])
        dest.mkdir(exist_ok=True,parents=True)
        lab.ROOT=dest
        data=lab.Stream(DATA,manifest,"cuda")
        sha=digest(source)
        cfg=dict(lab.read(lab.CONFIG)["large"],epochs=3,cycle_epochs=3)
        best=lab.read(lab.OLD/"full"/"selected.json")[0]
        c=best["candidate"]
        previous=lab.OLD/"full"/c["name"]/"best.pt"
        assert digest(previous)==best["sha256"]
        meta=dict(config=cfg,candidate=c,split=data.size,manifest=sha,torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(),previous=best["sha256"])
        if (dest/"run.json").exists() and lab.read(dest/"run.json")!=meta:
            raise ValueError("Snapshot changed")
        write(dest/"run.json",meta)
        (dest/"manifest.json").write_bytes(source.read_bytes())
        print(meta,flush=True)
        if not (dest/"validation.json").exists():
            lab.fit_large(data,data.prior(),c,cfg,dest,sha)
        for label in ("classic","previous"):
            if not (dest/f"{label}.json").exists():
                print("Validation",label,flush=True)
                model=restore(previous,"cuda") if label=="previous" else None
                scores=lab.measure(model,data,"val",cfg["eval_batch"],True)
                write(dest/f"{label}.json",scores)
        summary={k:{m:{key:v for key,v in row.items() if key!="per_horizon"}
                   for m,row in lab.read(dest/f"{k}.json").items()} for k in ("validation","classic","previous")}
        summary["sha256"]=digest(dest/"best.pt")
        summary["best_epoch"]=lab.read(dest/"metrics.json")["epoch"]
        write(dest/"summary.json",summary)
        print(summary,flush=True)


if __name__=="__main__":
    main()
