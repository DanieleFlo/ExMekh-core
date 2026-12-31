"""MTP120 coordinator entry point and historical 40-turn functions."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import torch

from allenamento import (amp, network, restore, sampled_horizons, save_best,
                         sparse_ce, train, write_json)
from dati.tracce import Traces
from classico import classic_top16
from dati.stream5m import Stream
from esegui import DEFAULT
from raccolta5m import ROOT,DATA,GOAL,digest,write
from ricerca import exhaustive, read

HERE=Path(__file__).resolve().parent
OLD=HERE/"risultati"/"q6_02"
OUT=ROOT/"risultati"
CONFIG=HERE/"config"/"scala5m.json"


def status(stage,**fields):
    info=dict(stage=stage,updated=time.time(),**fields)
    write(ROOT/"progress.json",info)
    print(info,flush=True)


def candidates(base,grid):
    for lr,drop,schedule in itertools.product(grid["lr"],grid["dropout"],grid["schedule"]):
        name=f"{base['mixer']}_{base['head']}_{schedule}_{round(lr*1e6)}_{round(drop*100)}"
        yield dict(base,name=name,lr=lr,dropout=drop,schedule=schedule)


def grid_search(data,bases,cfg,out):
    winners=[]
    for base in bases:
        folder=out/base["name"]
        folder.mkdir(parents=True,exist_ok=True)
        scores=[]
        for c in candidates(base,cfg["grid"]):
            trial=folder/c["name"]
            status("grid",architecture=base["name"],candidate=c["name"],completed=len(scores))
            if not (trial/"validation.json").exists():
                result=train(data,"full",cfg["small"],c,trial)
                model=restore(trial/"best.pt",data.g.device)
                val=exhaustive(model,data,data.indices("full","val"),cfg["eval_batch"])
                write_json(trial/"validation.json",val)
                del model
            else:
                result=read(trial/"metrics.json")
                val=read(trial/"validation.json")
            scores.append(dict(candidate=c,score=val["model@8"]["score"],best_epoch=result["epoch"],
                               validation=val["model@8"]["r20_30"],sha256=digest(trial/"best.pt")))
            scores.sort(key=lambda r:-r["score"])
            write_json(folder/"ranking.json",scores)
        winners.append(scores[0])
        write_json(folder/"winner.json",scores[0])
    write_json(out/"winners.json",winners)
    return winners


def schedule_for(optimizer,c,steps,epochs):
    total=epochs*steps
    if c["schedule"]=="onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,max_lr=c["lr"],total_steps=total,pct_start=.12,
            div_factor=10.,final_div_factor=2.,cycle_momentum=False)
    if c["schedule"]!="cosine":
        raise ValueError(c["schedule"])
    def scale(step):
        if step<steps:
            return .1+.9*step/steps
        return .1+.45*(1+math.cos(math.pi*min(1.,(step-steps)/(total-steps))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer,scale)


@torch.inference_mode()
def measure(model,data,split,batch,all_horizons):
    device=torch.device(data.device)
    if model is not None:
        model.eval()
    previous=None
    total=torch.zeros(2,40,dtype=torch.long,device=device)
    sizes=torch.zeros(40,dtype=torch.long,device=device)
    seen=0
    for block,part in data.batches(split,batch):
        h=(torch.arange(1,41,device=device).expand(len(part),-1) if all_horizons
           else sampled_horizons(torch.arange(seen,seen+len(part),device=device),False))
        g,d,counts,y=block.batch(part,h)
        if model is None:
            if block is not previous:
                routes=block.route[block.anchors].split(block.lengths)
                freqs=block.counts.split(block.lengths)
                ordered=torch.cat([classic_top16(r,f) for r,f in zip(routes,freqs)])
                previous=block
            top=ordered[part,None]
        else:
            with amp(device):
                z=model(g,d,counts,h)
            top=z.topk(16).indices
            del z
        rank=torch.full((*top.shape[:-1],256),17,device=device,dtype=torch.uint8)
        rank.scatter_(-1,top,torch.arange(1,17,device=device,dtype=torch.uint8).expand_as(top))
        correct=rank.expand(-1,h.shape[1],-1,-1).gather(-1,y)
        sizes.scatter_add_(0,h.flatten()-1,torch.full_like(h.flatten(),320))
        for i,k in enumerate((8,16)):
            good=(correct<=k).sum((-1,-2))
            total[i].scatter_add_(0,h.flatten()-1,good.flatten())
        seen+=len(part)
        del rank
    if seen!=data.size[split] or sizes.min().item()==0:
        raise ValueError("Incomplete evaluation")
    return {f"model@{k}":dict(per_horizon=x.tolist(),r1_4=x[:4].mean().item(),
                              r20_30=x[19:30].mean().item(),r1_40=x.mean().item(),
                              score=(x[19:30].mean()+x.mean()).item()/2)
            for x,k in zip(total.double()/sizes,(8,16))}


def fit_large(data,prior,c,cfg,folder,sha):
    folder.mkdir(exist_ok=True,parents=True)
    device=torch.device(data.device)
    torch.manual_seed(cfg["seed"])
    model=network(c).to(device)
    model.base.copy_(prior)
    optimizer=torch.optim.AdamW(model.parameters(),lr=c["lr"],weight_decay=c["wd"],
                                fused=device.type=="cuda")
    steps=data.steps(cfg["batch"])
    scheduler=schedule_for(optimizer,c,steps,cfg["cycle_epochs"])
    hist=[]
    best=-1.
    best_epoch=0
    last=folder/"last.pt"
    if last.exists():
        checkpoint=torch.load(last,map_location="cpu",weights_only=True)
        if checkpoint["candidate"]!=c or checkpoint["manifest"]!=sha:
            raise ValueError("Resume config changed")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        hist,best,best_epoch=checkpoint["history"],checkpoint["best"],checkpoint["best_epoch"]
        del checkpoint
    for epoch in range(len(hist)+1,cfg["epochs"]+1):
        if len(hist)-best_epoch>=cfg["patience"]:
            break
        model.train()
        seed=cfg["seed"]+epoch
        torch.manual_seed(seed)
        start=time.monotonic()
        loss_sum=torch.zeros((),device=device)
        seen=0
        status("full",candidate=c["name"],epoch=epoch,steps=steps)
        for step,(block,idx) in enumerate(data.batches("train",cfg["batch"],seed),1):
            h=sampled_horizons(idx,True)
            which=torch.randint(0,4,(len(idx),1),device=device)
            h=h.gather(1,torch.cat([which,(which+2)%4],dim=1))
            g,d,counts,y=block.batch(idx,h)
            optimizer.zero_grad(set_to_none=True)
            with amp(device):
                logits=model(g,d,counts,h)
                loss=sparse_ce(logits,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            if scheduler.last_epoch<cfg["cycle_epochs"]*steps-1:
                scheduler.step()
            loss_sum+=loss.detach()*len(idx)
            seen+=len(idx)
            if step%500==0:
                status("full",candidate=c["name"],epoch=epoch,step=step,steps=steps)
        if seen!=data.size["train"] or step!=steps:
            raise ValueError("Incomplete training epoch")
        val=measure(model,data,"val",cfg["val_batch"],False)["model@8"]
        row=dict(epoch=epoch,loss=(loss_sum/seen).item(),lr=optimizer.param_groups[0]["lr"],
                 seconds=time.monotonic()-start,**val)
        if not math.isfinite(row["loss"]):
            raise FloatingPointError("Non-finite training loss")
        hist.append(row)
        if val["score"]>best:
            best=val["score"]
            best_epoch=epoch
            save_best(dict(model=model.state_dict(),candidate=c,epoch=epoch,manifest=sha,
                           metrics=val,phase="q8_full"),folder)
        tmp=folder/"last.tmp"
        torch.save(dict(model=model.state_dict(),candidate=c,manifest=sha,optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),history=hist,best=best,best_epoch=best_epoch),tmp)
        tmp.replace(last)
        write_json(folder/"metrics.json",dict(candidate=c,best=best,epoch=best_epoch,history=hist))
        print(c["name"],epoch,row["loss"],row["score"],best_epoch,flush=True)
    model=restore(folder/"best.pt",device)
    val=measure(model,data,"val",cfg["eval_batch"],True)
    write_json(folder/"validation.json",val)
    last.unlink(missing_ok=True)
    return val


def train_large(data,winners,cfg,folder,sha):
    prior=data.prior()
    ranking=[]
    for win in winners:
        c=win["candidate"]
        dest=folder/c["name"]
        if not (dest/"validation.json").exists():
            fit_large(data,prior,c,cfg,dest,sha)
        val=read(dest/"validation.json")["model@8"]
        ranking.append(dict(candidate=c,score=val["score"],sha256=digest(dest/"best.pt"),
                            epoch=read(dest/"metrics.json")["epoch"]))
    ranking.sort(key=lambda x:-x["score"])
    write_json(folder/"ranking.json",ranking)
    for result in ranking:
        dest=folder/result["candidate"]["name"]
        if not (dest/"test.json").exists():
            status("test",candidate=dest.name)
            model=restore(dest/"best.pt",data.device)
            write_json(dest/"test.json",measure(model,data,"test",cfg["eval_batch"],True))
            del model
    if not (folder/"classic.json").exists():
        classic=measure(None,data,"test",cfg["eval_batch"],True)
        write_json(folder/"classic.json",{k.replace("model","classic"):v for k,v in classic.items()})
    return ranking


def legacy40(phase):
    torch.set_num_threads(6)
    torch.backends.mha.set_fastpath_enabled(False)
    cfg=read(CONFIG)
    manifest=read(DATA/"manifest.json")
    if manifest["origins"]!=GOAL or "Q8_0" not in manifest["meta"]["model"]:
        raise ValueError("Incomplete Q8 corpus")
    bases=[r["candidate"] for r in read(OLD/"full"/"selected.json")[:3]]
    sha=digest(DATA/"manifest.json")
    identity=dict(config=cfg,bases=bases,q8=sha,q6=digest(DEFAULT/"manifest.json"))
    OUT.mkdir(exist_ok=True)
    if (OUT/"experiment.json").exists() and read(OUT/"experiment.json")!=identity:
        raise ValueError("Experiment identity changed")
    write_json(OUT/"experiment.json",identity)
    if phase=="grid":
        small=Traces(DEFAULT,cfg["small"]["seed"],.10).to("cuda")
        if small.sha!=read(OLD/"run.json")["manifest"]:
            raise ValueError("Wrong Q6 corpus")
        grid_search(small,bases,cfg,OUT/"grid")
    elif phase=="full":
        large=Stream(DATA,manifest,"cuda")
        if large.size!={"train":4_000_000,"val":500_000,"test":500_000}:
            raise ValueError(large.size)
        winners=read(OUT/"grid"/"winners.json")
        if len(winners)!=3:
            raise ValueError("Three independent grid winners required")
        train_large(large,winners,cfg["large"],OUT/"full",sha)


def main(phase):
    # pipeline5m already owns the exclusive lock. Its subprocess names
    # remain unchanged so a live collector can switch over at 5M.
    from routing120.run import main as routing120
    return routing120(phase)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["grid","full"])
    main(p.parse_args().phase)
