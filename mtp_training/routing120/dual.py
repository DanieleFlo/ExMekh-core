"""Protocol amendment: second Optuna search followed by a paired validation decision."""

import csv
import math
import statistics
from pathlib import Path

from .study import persist
from .train import atomic, digest, read

B_PLAN = Path(__file__).with_name("search_b.json")
LOCK = Path(__file__).with_name("search_b.lock.json")


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Changed protocol or selection: {path}")
    else:
        atomic(path, value)


def register(out, plan, manifest, current, lock_path=LOCK):
    """Preserve the live A lineage. Only this recorded extension may follow it."""
    lock = read(lock_path)
    additions = read(B_PLAN)
    if digest(B_PLAN) != lock["settings_sha256"]:
        raise ValueError("Changed B plan")
    current = dict(current, audit=digest(out / "audit.json"))
    saved = out / "experiment.json"
    if saved.exists():
        current["design"] = digest(out / "design.json")
        original = read(saved)
        if current != original:
            if digest(saved) != lock["parent_sha256"]:
                raise ValueError("Unknown parent experiment")
            expected = dict(original, code={**original["code"], **lock["changes"]})
            if current != expected:
                raise ValueError("Unapproved change to dataset, environment or source")
    else:
        original = current.copy()
    # persist also recomputes the original assignment and checks the panel.
    persist(out, plan, manifest, original)
    current["design"] = original["design"]
    second = {**plan["search"], **additions}
    if second["epochs"] < plan["search"]["epochs"] or second["warmup"] >= second["epochs"]:
        raise ValueError("Invalid B calendar")
    if second["seeds"] != plan["search"]["seeds"] or second["origins"] != plan["search"]["origins"]:
        raise ValueError("Unpaired comparison")
    identity = dict(current, parent=digest(saved), search_b=digest(B_PLAN))
    freeze(
        out / "dual.json",
        {
            "identity": identity,
            "second": second,
            "selection": "mean of per-seed best panel Recall composites, ties to A",
            "final_batch": "confirmed per configuration",
        },
    )
    return original, identity, second


def family_name(c):
    return c["arch"] + "-" + c["size"]


def entrants(out, plan):
    screen = out / "screen"
    rows = read(screen / f"round-{plan['screen']['rounds'][-1][0]}.json")
    active = [r["config"] for r in rows[: plan["screen"]["rounds"][-1][1]]]
    if (out / "search" / "reserve.json").exists():
        active.append(read(out / "search" / "reserve.json"))
    if len(set(map(family_name, active))) != len(active):
        raise ValueError("Duplicate entrant")
    return active


def fingerprint(search, active):
    """Bind the final run to both sets of winners, not only the top three of A."""
    files = [search / "selected.json", *(search / family_name(c) / "winner.json" for c in active)]
    return {p.relative_to(search).as_posix(): digest(p) for p in files}


def confirmed(folder, base, settings, round_name, common):
    winner = read(folder / "winner.json")
    reps = winner["replicas"]
    if len(reps) != len(settings["seeds"]):
        raise ValueError("Missing confirmation")
    early = []
    keys = []
    for seed, rep in zip(settings["seeds"], reps, strict=True):
        cfg = rep["config"]
        if (
            cfg != dict(winner["config"], seed=seed)
            or family_name(cfg) != family_name(base)
            or cfg["shape"] != base["shape"]
            or cfg["epochs"] != settings["epochs"]
        ):
            raise ValueError("Unmatched candidate or seed")
        path = Path(rep["folder"])
        if path.parent != folder:
            raise ValueError("Unexpected checkpoint location")
        history = read(path / "metrics.json")
        rows = history["history"]
        if (
            history["config"] != cfg
            or len(rows) != settings["epochs"]
            or rep["done"] != len(rows)
            or not math.isfinite(rep["score"])
            or max(x["score"] for x in rows) != rep["score"]
        ):
            raise ValueError("Incomplete or stale confirmation")
        keys.append((rep["origins"], rep["classic"]))
        early.append(max(x["score"] for x in rows[:common]))
    if winner["mean"] != statistics.mean(r["score"] for r in reps):
        raise ValueError("Inconsistent two-seed mean")
    return dict(winner, source=round_name, common_mean=statistics.mean(early)), keys


def choose(pairs, count):
    # First choose A/B within each size. Then keep a single size per architecture.
    decisions = []
    for a, b in pairs:
        decisions.append(b if b["mean"] > a["mean"] else a)
    decisions.sort(key=lambda w: (-w["mean"], w["parameters"], family_name(w["config"])))
    distinct = {}
    for winner in decisions:
        distinct.setdefault(winner["config"]["arch"], winner)
    if len(distinct) < count:
        raise ValueError("Too few distinct families")
    return decisions, list(distinct.values())[:count]


def compare_rounds(out, plan, second, active):
    from .plots import compare

    dest = out / "comparison"
    dest.mkdir(parents=True, exist_ok=True)
    pairs = []
    for c in active:
        name = family_name(c)
        common = plan["search"]["epochs"]
        a, ka = confirmed(out / "search" / name, c, plan["search"], "A", common)
        b, kb = confirmed(out / "search_b" / name, c, second, "B", common)
        if any(
            n != ka[0][0] or not math.isclose(score, ka[0][1], abs_tol=1e-6) for n, score in ka + kb
        ):
            raise ValueError("Inconsistent population or classic score")
        pairs.append((a, b))
    decisions, selected = choose(pairs, plan["final"]["count"])
    freeze(dest / "ranking.json", decisions)
    columns = [
        "configuration",
        "search",
        "winner",
        "finalist",
        "best_mean",
        "common_epoch_limit",
        "best_mean_within_limit",
        "classic",
        "delta_pp",
        "B_minus_A_pp",
        "lr",
        "batch",
        "dropout",
        "wd",
        "clip",
        "schedule",
        "weighted",
        "block",
        "epochs",
        *[f"score_seed_{seed}" for seed in second["seeds"]],
    ]
    tmp = dest / "comparison.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for a, b in pairs:
            for w in (a, b):
                c = w["config"]
                writer.writerow(
                    [
                        family_name(c),
                        w["source"],
                        w in decisions,
                        w in selected,
                        w["mean"],
                        common,
                        w["common_mean"],
                        w["classic"],
                        100 * (w["mean"] - w["classic"]),
                        100 * (b["mean"] - a["mean"]),
                        *[c[k] for k in columns[10:19]],
                        *[r["score"] for r in w["replicas"]],
                    ]
                )
    tmp.replace(dest / "comparison.csv")
    for a, b in pairs:
        name = family_name(a["config"])
        compare(
            b["replicas"] + a["replicas"],
            dest / "grafici" / name,
            f"Fase 2 · {name} · B {second['epochs']} epoche e A {common} epoche",
        )
    freeze(dest / "selected.json", selected)
    return selected
