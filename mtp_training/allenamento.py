"""Training, validation-only selection and exhaustive evaluation."""
import json
import math
from pathlib import Path
import time

import torch

from modelli import Predictor


def write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def network(candidate):
    if "head" in candidate:
        from modelli.varianti import Variant
        return Variant(**{k:candidate[k] for k in ("mixer","width","rank","dropout","head","prior")})
    return Predictor(**{k: v for k, v in candidate.items() if k not in ("lr", "name")})


def sparse_ce(logits, targets):
    return -logits.float().log_softmax(-1).gather(-1, targets).mean()


def sampled_horizons(index, training):
    # One per decade for every origin. Stable rotating panel in validation.
    base = torch.arange(4, device=index.device) * 10 + 1
    if training:
        return base + torch.randint(10, (len(index), 4), device=index.device)
    return base + index[:, None] % 10


def hits(top, target):
    return (top.unsqueeze(-1) == target.unsqueeze(-2)).any(-2).sum((-1, -2))


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                          and torch.cuda.is_bf16_supported())


@torch.inference_mode()
def validate(model, data, indices, batch):
    model.eval()
    score = torch.zeros(40, device=indices.device)
    count = torch.zeros_like(score)
    for idx in indices.split(batch):
        h = sampled_horizons(idx, False)
        g, depth, counts, y = data.batch(idx, h)
        with amp(idx.device):
            pred = model(g, depth, counts, h)
        good = hits(pred.topk(8, sorted=False).indices, y)
        score.scatter_add_(0, h.flatten()-1, good.float().flatten())
        count.scatter_add_(0, h.flatten()-1, torch.full_like(good, 320.).float().flatten())
    recall = score / count.clamp_min(1)
    if count.min().item() == 0:
        raise ValueError("Validation panel has missing horizons")
    near, far, overall = recall[:4].mean(), recall[19:30].mean(), recall.mean()
    return dict(zip(("r1_4", "r20_30", "r1_40", "score"),
                    torch.stack([near, far, overall, (far+overall)/2]).tolist()))


@torch.inference_mode()
def evaluate(model, data, indices, batch):
    """Test the selected checkpoint only. Same targets for model and LFU."""
    model.eval()
    h = torch.arange(1, 41, device=indices.device)
    totals = torch.zeros(2, 2, 40, device=indices.device, dtype=torch.long)
    for idx in indices.split(batch):
        g, depth, counts, y = data.batch(idx, h)
        with amp(idx.device):
            pred = model(g, depth, counts, h)
        for i, logits in enumerate((pred, counts[:, None])):
            top = logits.topk(16).indices
            totals[i, 0] += hits(top[..., :8], y).sum(0)
            totals[i, 1] += hits(top, y).sum(0)
    recall = totals.double() / (len(indices)*320)
    return {f"{name}@{k}": {"per_horizon": x.tolist(), "r1_4": x[:4].mean().item(),
                             "r20_30": x[19:30].mean().item(), "r1_40": x.mean().item()}
            for name, pair in zip(("model", "lfu128"), recall)
            for k, x in zip((8, 16), pair)}


def train(data, phase, cfg, candidate, directory):
    directory.mkdir(exist_ok=True, parents=True)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    tr, val = [data.indices(phase, split) for split in ("train", "val")]
    model = network(candidate).to(tr.device)
    if hasattr(model, "base"):
        # Unique anchor rows in this phase's train partition only.
        ids = data.route[data.anchors[tr]]
        freq = torch.zeros(40,256,device=tr.device)
        for block in ids.split(8192):
            flat = block.permute(1,0,2).reshape(40,-1).long()
            freq.scatter_add_(1,flat,torch.ones_like(flat,dtype=torch.float))
        model.base.copy_((freq+1)/(len(tr)+32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=candidate["lr"],
                                  weight_decay=candidate.get("wd", cfg["weight_decay"]), fused=tr.is_cuda)
    schedule = candidate.get("schedule","fixed")
    steps = math.ceil(len(tr)/cfg["batch"])
    cycles = cfg.get("cycle_epochs",20)*steps
    if schedule == "cosine":
        def lr_ratio(step):
            if step < steps:
                return .1+.9*step/steps
            t = min(1., (step-steps)/(cycles-steps))
            return .1+.45*(1+math.cos(math.pi*t))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_ratio)
    elif schedule == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=candidate["lr"], total_steps=cycles, pct_start=.12,
            div_factor=10.,final_div_factor=2.,cycle_momentum=False)
    elif schedule != "fixed":
        raise ValueError(schedule)
    if "head" in candidate:
        torch.manual_seed(seed)
    result = dict(candidate=candidate, parameters=sum(p.numel() for p in model.parameters()),
                  best=-1., epoch=0, history=[])
    patience = 0
    for epoch in range(1, cfg["epochs"]+1):
        start = time.perf_counter()
        model.train()
        loss_sum = torch.zeros((), device=tr.device)
        order = tr[torch.randperm(len(tr), device=tr.device)]
        for idx in order.split(cfg["batch"]):
            h = sampled_horizons(idx, True)
            if cfg.get("train_horizons",4) == 2:
                # Two uniformly selected decades without replacement.
                which = torch.randint(0,4,(len(idx),1),device=tr.device)
                h = h.gather(1,torch.cat([which,(which+2)%4],dim=1))
            g, depth, counts, target = data.batch(idx, h)
            optimizer.zero_grad(set_to_none=True)
            with amp(tr.device):
                logits = model(g, depth, counts, h)
                loss = sparse_ce(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if schedule != "fixed" and scheduler.last_epoch < cycles-1:
                scheduler.step()
            loss_sum += loss.detach() * len(idx)
        metrics = validate(model, data, val, cfg["batch"])
        loss_value = (loss_sum / len(tr)).item()
        if not math.isfinite(loss_value):
            raise FloatingPointError("Non-finite training loss")
        row = dict(epoch=epoch, loss=loss_value, seconds=time.perf_counter()-start, **metrics)
        row["lr"] = optimizer.param_groups[0]["lr"]
        result["history"].append(row)
        if row["score"] > result["best"]:
            patience = 0
            result.update(best=row["score"], epoch=epoch)
            checkpoint = dict(model={k:v.detach().clone() for k,v in model.state_dict().items()},
                              candidate=candidate, epoch=epoch, manifest=data.sha,
                              metrics=metrics, phase=phase)
            if not cfg.get("defer_metrics"):
                save_best(checkpoint, directory)
        else:
            patience += 1
        if not cfg.get("defer_metrics"):
            write_json(directory / "metrics.json", result)
        print(f"{phase} {candidate['name']} {epoch:3d} loss={loss_value:.4f} "
              f"R8[20:30]={row['r20_30']:.4f} val={row['score']:.5f} "
              f"best={result['epoch']} {row['seconds']:.2f}s", flush=True)
        if patience >= cfg["patience"]:
            break
    if cfg.get("defer_metrics"):
        save_best(checkpoint, directory)
    write_json(directory / "metrics.json", result)
    return result


def save_best(checkpoint, directory):
    temp = directory / "best.tmp"
    torch.save(checkpoint, temp)
    temp.replace(directory / "best.pt")


def restore(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = network(ckpt["candidate"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def run_phase(data, phase, cfg, out):
    folder = Path(out) / phase
    folder.mkdir(exist_ok=True, parents=True)
    if phase == "pilot":
        candidates = cfg["candidates"]
    else:
        selected = json.loads((Path(out)/"pilot"/"summary.json").read_text())
        if selected["manifest"] != data.sha or selected["config"] != cfg:
            raise ValueError("Pilot manifest or config changed")
        candidates = [selected["winner"]]
    results = [train(data, phase, cfg, c, folder/c["name"]) for c in candidates]
    best = max(results, key=lambda x: (x["best"], -x["parameters"]))
    winner = best["candidate"]
    model = restore(folder/winner["name"]/"best.pt", data.g.device)
    test = evaluate(model, data, data.indices(phase, "test"), cfg["eval_batch"])
    summary = dict(manifest=data.sha, config=cfg, winner=winner, epoch=best["epoch"],
                   validation=best["best"], test=test)
    write_json(folder/"summary.json", summary)
    print(phase, winner, "test R@8 20-30", test["model@8"]["r20_30"], flush=True)
    return summary
