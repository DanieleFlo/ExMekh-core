"""Independently recompute the primary validation score and export tidy study tables."""

import csv
import hashlib
import json
import math
from pathlib import Path

from provenienza import check, load


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def panel(x, bands):
    out = {}
    for method in ("net", "classic", "lfu128"):
        scores = x["panel"][method]
        total = sum(sum(scores[str(k)]["bands"]) for k in (8, 16, 32)) / 18
        check(math.isclose(scores["score"], total, abs_tol=1e-10, rel_tol=0), method)
        out[method + "_score"] = scores["score"]
        for k in ("8", "16", "32", "64", "90"):
            key = method + "_R" + k
            out[key] = scores[k]["avg"]
            for (a, b), v in zip(bands, scores[k]["bands"], strict=True):
                out[f"{key}_{a}_{b}"] = v
    check(all(0 <= v <= 1 for v in out.values()) and x["score"] == out["net_score"], "panel")
    out["delta_pp"] = 100 * (x["score"] - out["classic_score"])
    return out


def export(raw, dest):
    design = load(raw / "design.json")
    ex = load(raw / "experiment.json")
    audit = load(raw / "audit.json")
    phases = design["phases"]
    sizes = {
        name: {k: sum(r[2] for r in grp) for k, grp in data["groups"].items()}
        for name, data in phases.items()
    }
    manifest = load(dest.parent / "base/dati/manifest.json")
    splits = []
    for phase, data in phases.items():
        for split, group in data["groups"].items():
            for i, j, n in group:
                seq = manifest["shards"][i]["sequences"][j]
                check(manifest["shards"][i]["split"] == split and n <= seq["used"], split)
                splits.append(
                    {
                        "phase": phase,
                        "split": split,
                        "shard": i,
                        "index": j,
                        "domain": seq["domain"],
                        "source": seq["source"],
                        "prompt_sha256": seq["hash"],
                        "answer_sha256": seq["answer_hash"],
                        "origins": n,
                    }
                )
    table(dest / "split.csv", splits)
    table(
        dest / "pannello.csv",
        [
            {"phase": phase, "shard": i, "index": j, "position": p}
            for phase, data in phases.items()
            for i, j, points in data["panel"]
            for p in points
        ],
    )
    rows = []
    runs = []
    promotions = []
    histograms = []
    by_run = {}
    seen = set()
    for path in sorted(raw.rglob("metrics.json")):
        name = path.parent.relative_to(raw).as_posix()
        stage = name.split("/")[0]
        r = load(path)
        c = r["config"]
        meta = load(path.parent / "run.json")
        key = "search" if stage == "search_b" else stage
        check(
            c == meta["config"]
            and c["phase"] == key
            and meta["size"] == sizes[key]
            and r["origins"] == sizes[key]["train"],
            name,
        )
        ident = ex
        if stage in ("search_b", "final"):
            ident = load(raw / "dual.json")["identity"]
            if stage == "final":
                ident = dict(
                    ident,
                    selection=hashlib.sha256(
                        (raw / "comparison/selected.json").read_bytes()
                    ).hexdigest(),
                )
        check(meta["identity"] == ident, name + " lineage")
        hist = r["history"]
        top = max(hist, key=lambda x: x["score"])
        check(top["epoch"] == r["best_epoch"] and top["score"] == r["best"], name)
        params = {
            k: c[k]
            for k in (
                "arch",
                "size",
                "seed",
                "batch",
                "dropout",
                "wd",
                "clip",
                "block",
                "schedule",
                "weighted",
            )
        }
        base = dict(
            run=name,
            stage=stage,
            **params,
            shape="x".join(map(str, c["shape"])),
            parameters=r["parameters"],
            epochs_schedule=c["epochs"],
            lr_max=c["lr"],
            origins=r["origins"],
        )
        series = []
        for e, x in enumerate(hist, 1):
            check(
                e == x["epoch"]
                and len(x["horizon_counts"]) == 120
                and sum(x["horizon_counts"]) == r["origins"] * 4,
                name,
            )
            result = panel(x, design["bands"])
            row = dict(
                **base,
                epoch=e,
                **{
                    k: x[k]
                    for k in ("lr", "seconds", "loss", "loss_val", "classic_loss_val", "micro")
                },
                **result,
                epoch_sha256=digest([meta, x]),
            )
            rows.append(row)
            series.append(row)
            histograms.append(
                dict(
                    run=name, epoch=e, **{f"h{i}": v for i, v in enumerate(x["horizon_counts"], 1)}
                )
            )
        trial = path.parent / "trial.json"
        stopped = trial.exists() and load(trial)["pruned"]
        complete = stage == "screen" or len(hist) == c["epochs"]
        status = "pruned" if stopped else "complete" if complete else "partial"
        best = series[top["epoch"] - 1]
        runs.append(
            dict(
                **best,
                state=status,
                completed=len(hist),
                total_seconds=sum(x["seconds"] for x in hist),
                min_val_epoch=min(hist, key=lambda x: x["loss_val"])["epoch"],
            )
        )
        by_run[name] = series
        seen.add(name)
    for n, expected in [(10, 30), (20, 15), (60, 6)]:
        ranking = load(raw / f"screen/round-{n}.json")
        check(len(ranking) == expected, n)
        for pos, item in enumerate(ranking, 1):
            name = "screen/" + Path(item["folder"]).name
            check(len(by_run[name]) >= n, name)
            best = max(by_run[name][:n], key=lambda row: row["net_score"])
            check(best["net_score"] == item["score"] and best["epoch"] == item["best_epoch"], name)
            promotions.append(dict(threshold=n, rank=pos, **best))
    check(sum(len(s) for k, s in by_run.items() if k.startswith("screen/")) == 690, "screen epochs")
    ledger = dest / "epoche.csv"
    if ledger.exists():
        current = {(r["run"], str(r["epoch"])): r["epoch_sha256"] for r in rows}
        with ledger.open(encoding="utf-8-sig") as f:
            for old in csv.DictReader(f):
                check(
                    current.get((old["run"], old["epoch"])) == old["epoch_sha256"],
                    "Changed epoch " + old["run"] + " " + old["epoch"],
                )
    table(ledger, rows)
    table(dest / "orizzonti.csv", histograms)
    table(dest / "prove.csv", runs)
    table(dest / "promozioni.csv", promotions)
    table(
        dest / "costi.csv",
        [
            {
                "stage": s,
                "runs": len(group),
                "epochs": sum(r["completed"] for r in group),
                "seconds": sum(r["total_seconds"] for r in group),
                "pruned": sum(r["state"] == "pruned" for r in group),
            }
            for s in ("screen", "search", "search_b", "final")
            if (group := [r for r in runs if r["stage"] == s])
        ],
    )
    controls = []
    for name in sorted(seen):
        if not name.startswith("search_b/") or not name.endswith("/B-trial-00"):
            continue
        family = name.rsplit("/", 1)[0]
        names = [f"{family}/B-trial-{j:02}" for j in range(4)]
        if any(len(by_run.get(k, [])) != 40 for k in names):
            continue
        for n in (20, 40):
            for k in names:
                b = max(by_run[k][:n], key=lambda x: x["net_score"])
                ref = max(by_run[name][:n], key=lambda x: x["net_score"])
                controls.append(
                    dict(
                        limit=n, delta_vs_control_pp=100 * (b["net_score"] - ref["net_score"]), **b
                    )
                )
    table(dest / "controlli_B.csv", controls)
    return {
        "runs": len(runs),
        "epochs": len(rows),
        "seconds": sum(r["seconds"] for r in rows),
        "origins": {k: v["origins"] for k, v in audit["splits"].items()},
        "splits": sizes,
        "leaders": [
            {k: r[k] for k in ("run", "epoch", "net_score", "classic_score", "delta_pp")}
            for r in promotions
            if r["threshold"] == 60
        ],
    }
