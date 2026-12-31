"""An epoch is committed atomically. Promotions resume last, selections use best."""

import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch

from .metrics import PANEL_KS, autocast, evaluate
from .models import AR, Forecaster
from .sampling import TILE, HorizonSampler


def read(p):
    return json.loads(Path(p).read_text())


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as file:
        if path.suffix == ".pt":
            torch.save(obj, file)
        else:
            file.write(json.dumps(obj, allow_nan=False, ensure_ascii=False).encode())
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)


def status(root, stage, **fields):
    value = dict(stage=stage, updated=time.time(), **fields)
    atomic(root / "progress.json", value)
    print(value, flush=True)


def schedule(opt, c, steps):
    total = c["epochs"] * steps
    warm = min(5, max(1, c["epochs"] // 10)) * steps

    def multiplier(i):
        if i < warm:
            u = i / warm
            return 0.1 + 0.9 * (u if c["schedule"] == "cosine" else (1 - math.cos(u * math.pi)) / 2)
        return 0.05 + 0.475 * (
            1 + math.cos(math.pi * min(1.0, (i - warm) / max(1, total - warm - 1)))
        )

    if c["schedule"] == "onecycle" and total > 2 and warm > 1:
        return torch.optim.lr_scheduler.OneCycleLR(
            opt,
            c["lr"],
            total_steps=total,
            pct_start=warm / total,
            div_factor=10.0,
            final_div_factor=2.0,
            cycle_momentum=False,
        )
    return torch.optim.lr_scheduler.LambdaLR(opt, multiplier)


def microbatch(data, c, maximum, full=False):
    if data.device.type != "cuda":
        return min(maximum, 4 if full else 16)
    free, total = torch.cuda.mem_get_info()
    budget = (
        min(free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated(), total * 0.7) * 0.4
    )
    rollout = math.ceil(120 / c["block"]) if c["arch"] in AR else 1
    per = (
        (120 if full else 6) * 40 * 256 * 24
        + rollout * 40 * 256 * 16
        + c["shape"][0] * c["shape"][2] * 26 * 160
        + 5_000_000
    )
    return min(maximum, 2 ** int(math.log2(max(1, budget / per))))


def train_epoch(model, data, c, opt, scheduler, epoch, micro, notify):
    device = data.device
    seed = c["seed"] + epoch
    torch.manual_seed(seed)
    sampler = HorizonSampler(seed, epoch, c["epochs"], device)
    model.train()
    loss_total = torch.zeros((), device=device)
    seen = pending = 0
    batch = c["batch"]
    opt.zero_grad(set_to_none=True)
    for slab, start, n in data.batches("train", micro, seed):
        # Split the last partial span exactly at the optimizer boundary.
        while n:
            size = min(n, batch - pending, TILE - seen % TILE)
            args, anchor, extent, _, _ = slab.inputs(start, size, True, weighted=c["weighted"])
            h, end = sampler.draw(extent)
            y = slab.routes[anchor[:, None] + h].long()
            with autocast(device):
                z = model(args, h, end)
                loss = -z.float().log_softmax(-1).gather(-1, y).mean()
            (loss * (size / min(batch, data.size["train"] - seen + pending))).backward()
            loss_total += loss.detach() * size
            pending += size
            seen += size
            start += size
            n -= size
            del z, loss
            if pending == batch or seen == data.size["train"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
                opt.step()
                opt.zero_grad(set_to_none=True)
                scheduler.step()
                pending = 0
                if seen % (batch * 100) == 0:
                    notify(seen)
    counts = sampler.counts.tolist()
    if seen != data.size["train"] or pending or sum(counts) != seen * 4:
        raise ValueError("Incomplete training epoch")
    value = loss_total.item() / seen
    if not math.isfinite(value):
        raise FloatingPointError("Non-finite training loss")
    return value, counts


def restore(folder, device, expected_epoch=None, expected_config=None):
    ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if expected_epoch is not None and ck["epoch"] != expected_epoch:
        raise ValueError("Incorrect best epoch")
    if expected_config is not None and ck["config"] != expected_config:
        raise ValueError("Incorrect checkpoint configuration")
    model = Forecaster(ck["config"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def fit(data, c, target, folder, root, identity, maximum, pruner=None):
    from .plots import save_loss

    if not 1 <= target <= c["epochs"]:
        raise ValueError(target)
    folder.mkdir(exist_ok=True, parents=True)
    last, best = folder / "last.pt", folder / "best.pt"
    meta = {"config": c, "identity": identity, "size": data.size}
    if (folder / "run.json").exists() and read(folder / "run.json") != meta:
        raise ValueError(f"Incompatible run {folder}")
    atomic(folder / "run.json", meta)
    torch.manual_seed(c["seed"])
    model = Forecaster(c).to(data.device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=c["lr"], weight_decay=c["wd"], fused=data.device.type == "cuda"
    )
    steps = math.ceil(data.size["train"] / c["batch"])
    scheduler = schedule(opt, c, steps)
    hist = []
    top = -1.0
    top_epoch = 0
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["meta"] != meta:
            raise ValueError("Wrong checkpoint")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        hist, top, top_epoch = ck["history"], ck["best"], ck["best_epoch"]
        torch.set_rng_state(ck["rng"])
        if data.device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        del ck
    else:
        model.prior.copy_(data.prior())
    params = sum(p.numel() for p in model.parameters())

    def result():
        return {
            "config": c,
            "best": top,
            "best_epoch": top_epoch,
            "parameters": params,
            "history": hist,
            "origins": data.size["train"],
            "folder": str(folder),
        }

    if hist:
        # A power failure can occur between committing last and promoting best.
        if top_epoch == len(hist) and (
            not best.exists()
            or torch.load(best, map_location="cpu", weights_only=True)["epoch"] != top_epoch
        ):
            atomic(
                best,
                {
                    "config": c,
                    "model": model.state_dict(),
                    "epoch": top_epoch,
                    "identity": identity,
                },
            )
        atomic(folder / "metrics.json", result())
        save_loss(result())
    micro = microbatch(data, c, maximum)
    for epoch in range(len(hist) + 1, target + 1):

        def notify(seen, epoch=epoch):
            status(
                root,
                c["phase"],
                name=folder.name,
                epoch=epoch,
                target=target,
                seen=seen,
                origins=data.size["train"],
                micro=micro,
            )

        notify(0)
        start = time.monotonic()
        loss, horizon_counts = train_epoch(model, data, c, opt, scheduler, epoch, micro, notify)
        val = evaluate(model, data, "val", PANEL_KS, micro, weighted=c["weighted"])
        loss_val, classic_loss_val = (val[k]["loss"] for k in ("net", "classic"))
        if not math.isfinite(loss_val) or not math.isfinite(classic_loss_val):
            raise FloatingPointError("Non-finite validation loss")
        score = val["net"]["score"]
        if score > top:
            top, top_epoch = score, epoch
        hist.append(
            {
                "epoch": epoch,
                "horizon_counts": horizon_counts,
                "loss": loss,
                "loss_val": loss_val,
                "classic_loss_val": classic_loss_val,
                "score": score,
                "seconds": time.monotonic() - start,
                "lr": opt.param_groups[0]["lr"],
                "micro": micro,
                "panel": {
                    label: {
                        k: {"avg": row[k]["avg"], "bands": row[k]["bands"]}
                        for k in map(str, PANEL_KS)
                    }
                    | {"score": row["score"]}
                    for label, row in val.items()
                },
            }
        )
        atomic(
            last,
            {
                "meta": meta,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": hist,
                "best": top,
                "best_epoch": top_epoch,
                "epoch": epoch,
                "rng": torch.get_rng_state(),
                "next_seed": c["seed"] + epoch + 1,
                "cuda_rng": torch.cuda.get_rng_state() if data.device.type == "cuda" else None,
            },
        )
        if top_epoch == epoch:
            atomic(
                best,
                {"config": c, "model": model.state_dict(), "epoch": epoch, "identity": identity},
            )
        atomic(folder / "metrics.json", result())
        save_loss(result())
        print(
            folder.name,
            epoch,
            "loss",
            loss,
            "loss_val",
            loss_val,
            "score",
            score,
            "best",
            top_epoch,
            flush=True,
        )
        if pruner is not None and pruner(epoch, score):
            break
    return result()
