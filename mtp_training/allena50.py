"""Resume the selected configs with the original 200-epoch LR horizon and a stop at 50."""

import csv
import gc
import shutil
from pathlib import Path

import cold_plots
import torch
from breve120 import setup
from fase3_cold import Diagnostics
from raccolta5m import DATA, ROOT
from routing120 import run as r
from routing120.plots import compare
from routing120.train import atomic, digest, read, status

from pausa50 import LIMIT, NAMES, STORE, validate


def archive(data, c, identity, folder, diag, store, limit):
    # Verify both checkpoints on CPU before allowing the queue to move on.
    cold = diag.root / folder.name
    result = read(folder / "metrics.json")
    ck = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
    best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    meta = {"size": data.size, "identity": identity, "config": c}
    row = r.summary(result)
    if not (
        ck["meta"] == meta == read(folder / "run.json")
        and ck["epoch"] == len(ck["history"]) == limit
        and ck["history"] == result["history"]
        and ck["best_epoch"] == best["epoch"] == row["best_epoch"]
        and best["config"] == c
        and best["identity"] == identity
        and ck["next_seed"] == c["seed"] + limit + 1
        and ck["optimizer"]["state"]
        and ck["scheduler"]
        and ck["rng"] is not None
        and (data.device.type != "cuda" or ck["cuda_rng"] is not None)
    ):
        raise ValueError(f"Checkpoint verification failed {folder}")
    del ck, best
    if read(cold / f"epoch-{limit:03d}.json")["meta"]["sha256"] != digest(folder / "last.pt"):
        raise ValueError("Cold-start validation and checkpoint differ")
    with (cold / "epoche.csv").open() as f:
        rows = list(csv.DictReader(f))
    if [int(v["epoch"]) for v in rows] != list(range(1, limit + 1)):
        raise ValueError("Incomplete cold-start series")
    paths = [
        folder / n
        for n in ("last.pt", "best.pt", "run.json", "metrics.json", "grafici/loss.png", "loss.csv")
    ]
    paths.extend(cold / f"epoch-{i:03d}.json" for i in range(1, limit + 1))
    paths.extend(
        [
            cold / "epoche.csv",
            cold / "epoche.png",
            diag.root / "protocol.json",
            diag.root / "val-cohort.json",
        ]
    )
    hashes = replicate(paths, folder.parent, store / "final")
    report = {
        "epochs": limit,
        "best_epoch": row["best_epoch"],
        "best_score": row["score"],
        "sha256": hashes,
    }
    atomic(store / (folder.name + ".json"), report)
    return row, rows


def replicate(paths, source, target):
    hashes = {}
    for path in paths:
        name = path.relative_to(source)
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        value = digest(path)
        if not dest.exists() or digest(dest) != value:
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            shutil.copyfile(path, tmp)
            if digest(tmp) != value:
                raise OSError(dest)
            tmp.replace(dest)
        hashes[str(name)] = value
    return hashes


def train_until(data, c, folder, diag, root, identity, maximum, limit):
    def observe(epoch, score):
        return diag.record(folder, c, epoch)

    while True:
        try:
            diag.record(folder, c)
            result = r.fit(data, c, limit, folder, root, identity, maximum, observe)
            if len(result["history"]) != limit:
                raise ValueError("Wrong history length")
            return
        except torch.cuda.OutOfMemoryError:
            if maximum <= 1:
                raise
            maximum //= 2
        gc.collect()
        torch.cuda.empty_cache()


def run_queue(data, selected, plan, root, final, identity, store, limit):
    diag = Diagnostics(data, final, identity)
    runs = []
    series = []
    epochs = {}
    for winner in selected:
        # Keep config.epochs fixed. Only fit's separate target changes.
        c = dict(winner["config"], phase="final", epochs=plan["final"]["epochs"])
        folder = final / (c["arch"] + "-" + c["size"])
        status(root, "prepare", phase="final", name=folder.name, target=limit)
        train_until(data, c, folder, diag, root, identity, plan["micro"], limit)
        status(root, "archive", phase="final", name=folder.name, epoch=limit)
        row, records = archive(data, c, identity, folder, diag, store, limit)
        runs.append(row)
        epochs[folder.name] = limit
        series.append((row, [{k: float(v) for k, v in entry.items()} for entry in records]))
        atomic(store / "avanzamento.json", {"epochs": epochs, "runs": runs})
        print("PAUSA", folder.name, limit, "best", row["best_epoch"], flush=True)
    graphs = final / f"confronto{limit}"
    compare(runs, graphs, "Fase 3 · validazione intermedia", limit)
    cold_plots.chart(
        graphs / "cold-start.png",
        "Cold start · validazione intermedia",
        "Pannello di 5–20 turni · stessi prefissi per rete e classico · orizzonti +1…120",
        series,
        "epoch",
        "Epoca",
        [("loss", "Loss di validazione")] + [(f"r{k}_1_120", f"Recall@{k}") for k in (32, 64, 90)],
    )
    charts = replicate([p for p in graphs.rglob("*") if p.is_file()], final, store / "final")
    receipts = {name: digest(store / (name + ".json")) for name in epochs}
    atomic(
        store / "verifica.json",
        {
            "epochs": epochs,
            "runs": runs,
            "reports": receipts,
            "charts": charts,
            "identity": identity,
            "assessment": "validation panels only",
            "next_epoch": limit + 1,
        },
    )


def main():
    torch.set_num_threads(6)
    torch.backends.mha.set_fastpath_enabled(False)
    selected = validate()
    out = r.OUTPUT
    if not Path("/mnt/d").is_mount() or shutil.disk_usage(out).free < 12 * 1024**3:
        raise OSError("Check D storage")
    plan, manifest, _, _, _, b = setup(out, DATA / "manifest.json")
    identity = dict(b, selection=digest(out / "comparison/selected.json"))
    if plan["final"]["epochs"] != 200 or not torch.cuda.is_available():
        raise ValueError("Check GPU and plan")
    data = r.Corpus(DATA, manifest, None, plan["seed"], "cuda", plan["panel"])
    run_queue(data, selected, plan, ROOT, out / "final", identity, STORE, LIMIT)
    if read(STORE / "verifica.json")["epochs"] != dict.fromkeys(NAMES, LIMIT):
        raise ValueError("Incomplete queue")


if __name__ == "__main__":
    main()
