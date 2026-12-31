"""Entry point for the two subprocesses started by the live 5M collector."""

import platform
import shutil
import statistics
import time
from pathlib import Path

import numpy as np
import optuna
import torch

from . import dual
from .audit import audit
from .data import Corpus
from .decision import freeze, report
from .evidence import export
from .metrics import PANEL_KS, PROBES, evaluate
from .models import AR, NAMES
from .reference import NAME
from .study import source_hashes, validate
from .train import atomic, digest, fit, microbatch, read, restore, status

PLAN = Path(__file__).with_name("plan.json")
OUTPUT = Path("/mnt/d/ExMekh-MTP5M/risultati120")


def config(plan, arch, size):
    settings = {k: plan[k] for k in ("seed", "lr", "dropout", "wd", "clip", "block", "schedule")}
    shape = plan["sizes"][size]
    if arch == "linear" and shape[0] >= 128:
        # The linear control has no stack. Scale its two projections instead.
        shape = {"S": [256, 32, 1, 1], "M": [512, 64, 1, 1], "L": [1024, 128, 1, 1]}[size]
    if arch == "seq2seq" and shape[0] == 512:
        shape = [512, 64, 2, 8]
    return dict(
        **settings,
        arch=arch,
        size=size,
        shape=shape,
        phase="screen",
        weighted=False,
        batch=plan["screen"]["batch"],
        epochs=plan["screen"]["rounds"][-1][0],
    )


def summary(result, epoch=None):
    rows = result["history"][:epoch]
    top = max(rows, key=lambda r: r["score"])
    return {
        "config": result["config"],
        "folder": result["folder"],
        "score": top["score"],
        "best_epoch": top["epoch"],
        "done": len(rows),
        "parameters": result["parameters"],
        "origins": result["origins"],
        "classic": top["panel"]["classic"]["score"],
        "seconds": sum(r["seconds"] for r in rows),
    }


def sort_runs(rows):
    return sorted(rows, key=lambda x: (-x["score"], x["parameters"], x["folder"]))


def screening(data, plan, out, run):
    active = [config(plan, a, s) for a in NAMES for s in plan["sizes"]]
    for target, keep in plan["screen"]["rounds"]:
        table = out / f"round-{target}.json"
        if not table.exists():
            scores = []
            for c in active:
                dest = out / (c["arch"] + "-" + c["size"])
                scores.append(summary(run(data, c, target, dest), target))
                atomic(out / "current.json", sort_runs(scores))
            atomic(table, sort_runs(scores))
        ranked = read(table)
        if len(ranked) != len(active) or any(row["done"] != target for row in ranked):
            raise ValueError("Invalid promotion table")
        active = [r["config"] for r in ranked[:keep]]
        from .plots import compare

        compare(ranked, out / "grafici" / str(target), f"Fase 1 · soglia {target} epoche", target)
    return active


def suggest(trial, c, s):
    options = {
        "lr": [0.0001, 0.0003, 0.0008, 0.001],
        "dropout": [0.1, 0.2, 0.3],
        "wd": [0.001, 0.01, 0.02],
        "batch": [256, 512, 1024],
        "clip": [0.5, 1.0],
        "schedule": ["cosine", "onecycle"],
        "weighted": [False, True],
    }
    options.update(s.get("space", {}))
    if c["arch"] in AR:
        options["block"] = [1, 4, 8, 16]
    tunings = {k: trial.suggest_categorical(k, values) for k, values in options.items()}
    return dict(c, phase="search", epochs=s["epochs"], seed=s["seeds"][0], **tunings)


def search(data, plan, out, active, run):
    s = plan["search"]
    repeat = "space" in s
    prefix = "B-" if repeat else ""
    caption = "Fase 2B" if repeat else "Fase 2A"
    winners = []
    for c in active:
        family = out / (c["arch"] + "-" + c["size"])
        if (family / "winner.json").exists():
            winners.append(read(family / "winner.json"))
            continue
        # Replay persisted suggestions deterministically, including pruned trials.
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=c["seed"], n_startup_trials=4),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=s["warmup"]),
        )
        # Queue deterministic anchor combinations before adaptive proposals.
        # Avoid injecting block length into non-autoregressive trials.
        for fixed in s.get("fixed", []) + s.get("cover", []):
            params = {k: v for k, v in fixed.items() if k != "block" or c["arch"] in AR}
            study.enqueue_trial(params)
        scores = []
        for j in range(s["trials"]):
            trial = study.ask()
            candidate = suggest(trial, c, s)
            folder = family / f"{prefix}trial-{j:02d}"
            pruned = False

            protected_trial = j < len(s.get("fixed", []))

            def prune(epoch, score, trial=trial, protected=protected_trial):
                nonlocal pruned
                trial.report(score, epoch)
                pruned = not protected and epoch < s["epochs"] and bool(trial.should_prune())
                return pruned

            previous = folder / "metrics.json"
            if previous.exists():
                for row in read(previous)["history"]:
                    if prune(row["epoch"], row["score"]):
                        break
            if pruned:
                result = read(previous)
            else:
                result = run(data, candidate, s["epochs"], folder, prune)
            if result["config"] != candidate:
                raise ValueError("Optuna replay mismatch")
            if pruned:
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            else:
                study.tell(trial, result["best"])
                scores.append(summary(result))
            atomic(folder / "trial.json", {"number": j, "pruned": pruned, "params": trial.params})
            atomic(family / "ranking.json", sort_runs(scores))
        best = sort_runs(scores)[0]
        # Selection must compare the exact batch used by the final training.
        replicas = []
        for seed in s["seeds"]:
            batch = best["config"]["batch"] if repeat else plan["final"]["batch"]
            variant = dict(best["config"], seed=seed, batch=batch)
            if variant == best["config"]:
                replicas.append(best)
            else:
                replicas.append(
                    summary(run(data, variant, s["epochs"], family / f"{prefix}seed-{seed}"))
                )
        winner = dict(
            replicas[0],
            mean=statistics.mean(r["score"] for r in replicas),
            search_best=best,
            replicas=replicas,
        )
        atomic(family / "winner.json", winner)
        winners.append(winner)
        from .plots import compare

        compare(scores, family / "grafici", caption + " · prove complete")
    distinct = {}
    for w in sorted(winners, key=lambda w: -w["mean"]):
        distinct.setdefault(w["config"]["arch"], w)
    selected = list(distinct.values())[: plan["final"]["count"]]
    if len(selected) != plan["final"]["count"]:
        raise ValueError("Insufficient independent architectures")
    atomic(out / "selected.json", selected)
    from .plots import compare

    compare(
        [r for w in winners for r in w["replicas"]],
        out / "grafici",
        caption + " · conferma per seed",
    )


def final(data, plan, out, selected, run, root):
    final_cfg = plan["final"]

    def assess(row, split):
        dest = Path(row["folder"])
        model = restore(dest, data.device, row["best_epoch"], row["config"])
        micro = microbatch(data, row["config"], plan["micro"], True)
        path = dest / (split + ".json")
        if not path.exists():
            status(root, "evaluate", name=dest.name, split=split)
            values = evaluate(
                model, data, split, plan["ks"], micro, False, weighted=row["config"]["weighted"]
            )
            values.update(checkpoint_sha256=row["sha256"], split=split)
            atomic(path, values)
        values = read(path)
        if values["checkpoint_sha256"] != row["sha256"] or values["split"] != split:
            raise ValueError("Stale evaluation or incorrect split")
        if split == "val" and not (dest / "probes.json").exists():
            status(root, "probes", name=dest.name)
            probe_batch = microbatch(data, row["config"], plan["micro"])
            probes = {
                p: evaluate(
                    model,
                    data,
                    split,
                    PANEL_KS,
                    probe_batch,
                    probe=p,
                    weighted=row["config"]["weighted"],
                )
                for p in PROBES
                if p != "senza storico"
            }
            # The history=0 probe already has exactly this intervention.
            probes["senza storico"] = probes["storico 0"]
            atomic(dest / "probes.json", probes)
        if split == "val" and not (dest / "latency.json").exists():
            from .latency import latency

            atomic(dest / "latency.json", latency(model, data, row["config"]["weighted"]))
        return values["net"]["score"]

    table = out / "ranking.json"
    if (out / "decision.json").exists() and not table.exists():
        raise ValueError("Missing validation ranking")
    if not (out / "decision.json").exists() and any(out.glob("*/test.json")):
        raise ValueError("Test exists without a frozen decision")
    if not table.exists():
        scores = []
        for winner in selected:
            c = dict(
                winner["config"],
                phase="final",
                epochs=final_cfg["epochs"],
                # Preserve the batch actually confirmed on the two seeds.
                batch=winner["config"]["batch"],
            )
            dest = out / (c["arch"] + "-" + c["size"])
            result = run(data, c, c["epochs"], dest)
            row = summary(result)
            row["search_source"] = winner.get("source", "A")
            row["sha256"] = digest(dest / "best.pt")
            row["panel_score"] = row["score"]
            row["score"] = assess(row, "val")
            row["val_sha256"] = digest(dest / "val.json")
            row["panel_classic"] = row["classic"]
            row["classic"] = read(dest / "val.json")["classic"]["score"]
            scores.append(row)
            atomic(out / "current.json", sort_runs(scores))
        atomic(table, sort_runs(scores))
    ranked = read(table)
    if (
        len(ranked) != final_cfg["count"]
        or ranked != sort_runs(ranked)
        or len({r["config"]["arch"] for r in ranked}) != len(ranked)
    ):
        raise ValueError("Invalid final ranking")
    freeze(out, ranked, plan["seed"])
    from .plots import compare, detailed

    compare(ranked, out / "grafici" / "epoche", "Fase 3 · validazione per epoca")
    detailed(ranked, out / "grafici" / "val", "val")
    for row in ranked:
        if digest(Path(row["folder"]) / "best.pt") != row["sha256"]:
            raise ValueError("Checkpoint changed after validation")
        assess(row, "test")
    test_summary = report(out, ranked, "test", plan["seed"])
    test_summary["test_sha256"] = {
        Path(r["folder"]).name: digest(Path(r["folder"]) / "test.json") for r in ranked
    }
    test_report = out / "test-report.json"
    if test_report.exists() and read(test_report) != test_summary:
        raise ValueError("Changed test results")
    if not test_report.exists():
        atomic(test_report, test_summary)
    export(out.parent)
    detailed(ranked, out / "grafici" / "test", "test")
    atomic(out / "finished.json", {"completed": time.time(), "ranking": ranked})


def experiment(phase, plan, manifest, path, out, root, device, identity, second=None):
    def corpus(target):
        return Corpus(path, manifest, target, plan["seed"], device, plan["panel"])

    def run(data, c, target, folder, pruner=None):
        maximum = plan["micro"]
        while True:
            try:
                return fit(data, c, target, folder, root, identity, maximum, pruner)
            except torch.cuda.OutOfMemoryError:
                if maximum <= 1:
                    raise
                maximum //= 2
            torch.cuda.empty_cache()

    if phase == "grid":
        if not (out / "search" / "selected.json").exists():
            status(root, "prepare", phase="screen")
            small = corpus(plan["screen"]["origins"])
            active = screening(small, plan, out / "screen", run)
            del small
            if len({c["arch"] for c in active}) < plan["final"]["count"]:
                # Preserve all six winners. Only if they span two families,
                # add the next distinct architecture from the 20-epoch table.
                reserve = read(out / "screen" / f"round-{plan['screen']['rounds'][-2][0]}.json")
                active.append(
                    next(
                        x["config"]
                        for x in reserve
                        if x["config"]["arch"] not in {c["arch"] for c in active}
                    )
                )
                atomic(out / "search" / "reserve.json", active[-1])
            status(root, "prepare", phase="search")
            search(corpus(plan["search"]["origins"]), plan, out / "search", active, run)
    elif phase == "full":
        if second is None:
            selected = read(out / "search" / "selected.json")
        else:
            active = dual.entrants(out, plan)
            joined = out / "comparison"
            # A is complete by construction: the active coordinator calls full
            # only after the grid subprocess exits successfully.
            first = dual.fingerprint(out / "search", active)
            dual.freeze(joined / "A.json", first)
            if not (out / "search_b" / "selected.json").exists():
                status(root, "prepare", phase="search_b")
                search(
                    corpus(second["origins"]),
                    dict(plan, search=second),
                    out / "search_b",
                    active,
                    run,
                )
            dual.freeze(joined / "B.json", dual.fingerprint(out / "search_b", active))
            # Recompute the decision from both full sets, including architectures
            # outside their respective top threes. Do not rank using test data.
            if not (joined / "selected.json").exists():
                status(root, "prepare", phase="comparison")
            selected = dual.compare_rounds(out, plan, second, active)
            identity = dict(identity, selection=digest(joined / "selected.json"))
        final(corpus(None), plan, out / "final", selected, run, root)
    else:
        raise ValueError(phase)


def main(phase):
    from raccolta5m import DATA, GOAL, ROOT

    torch.set_num_threads(6)
    torch.backends.mha.set_fastpath_enabled(False)
    manifest = read(DATA / "manifest.json")
    if manifest["origins"] != GOAL or "Q8_0" not in manifest["meta"]["model"]:
        raise ValueError("Incomplete Q8 collection")
    counts = [
        sum(sh["origins"] for sh in manifest["shards"] if sh["split"] == k)
        for k in ("train", "val", "test")
    ]
    if counts != [4_000_000, 500_000, 500_000]:
        raise ValueError(counts)
    if not Path("/mnt/d").is_mount() or shutil.disk_usage("/mnt/d").free < 12 * 1024**3:
        raise OSError("Check D storage for checkpoints")
    plan = read(PLAN)
    validate(plan, manifest)
    ident = {
        "classic": NAME,
        "manifest": digest(DATA / "manifest.json"),
        "plan": digest(PLAN),
        "code": source_hashes(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "optuna": optuna.__version__,
    }
    check = OUTPUT / "audit.json"
    if not check.exists():
        status(ROOT, "audit")
        atomic(
            check,
            dict(manifest=ident["manifest"], **audit(manifest, ROOT / "sources", plan["seed"])),
        )
    if read(check)["manifest"] != ident["manifest"]:
        raise ValueError("Wrong audit snapshot")
    original, extended, second = dual.register(OUTPUT, plan, manifest, ident)
    experiment(
        phase,
        plan,
        manifest,
        DATA,
        OUTPUT,
        ROOT,
        "cuda",
        original if phase == "grid" else extended,
        second=second,
    )
