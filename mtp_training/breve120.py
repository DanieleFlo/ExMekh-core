"""Short paired validation search. Training, data, scoring and holdout code stay frozen."""

import gc
import platform
import shutil
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

from routing120 import dual
from routing120 import run as r
from routing120.train import digest, read, status

HERE = Path(__file__).resolve().parent
SPEC = HERE / "breve120.json"
LOCK = HERE / "breve120.lock.json"


def active_configs(out, plan, spec):
    kept = {}
    for c in dual.entrants(out, plan):
        kept.setdefault(c["arch"], c)
    active = list(kept.values())[: plan["final"]["count"]]
    if [dual.family_name(c) for c in active] != spec["families"] or len(active) != plan["final"][
        "count"
    ]:
        raise ValueError("Unexpected phase 1 ranking")
    return active


def setup(out, manifest_path):
    plan = read(r.PLAN)
    manifest = read(manifest_path)
    spec = read(SPEC)
    r.validate(plan, manifest)
    if (
        spec["epochs"] != plan["search"]["epochs"]
        or spec["seeds"] != plan["search"]["seeds"]
        or manifest["origins"] != 5000000
        or "Q8_0" not in manifest["meta"]["model"]
    ):
        raise ValueError("Incompatible plan")
    counts = [
        sum(s["origins"] for s in manifest["shards"] if s["split"] == k)
        for k in ("train", "val", "test")
    ]
    if counts != [4000000, 500000, 500000] or read(out / "audit.json")["manifest"] != digest(
        manifest_path
    ):
        raise ValueError("Wrong split or audit")
    ident = {
        "classic": r.NAME,
        "manifest": digest(manifest_path),
        "plan": digest(r.PLAN),
        "code": r.source_hashes(),
        "python": platform.python_version(),
        "numpy": r.np.__version__,
        "torch": str(r.torch.__version__),
        "optuna": r.optuna.__version__,
    }
    a, b, _ = dual.register(out, plan, manifest, ident)
    active = active_configs(out, plan, spec)
    if not (out / "breve.json").exists() and any(
        (out / p).exists() for p in ["search/selected.json", "search_b", "comparison", "final"]
    ):
        raise ValueError("Refusing to overwrite an existing decision")
    # Bind the reduction separately to both immutable parent run identities.
    info = {
        "protocol": spec,
        "code": read(LOCK),
        "dual": digest(out / "dual.json"),
        "phase1": digest(out / "screen/round-60.json"),
        "original_trials": {
            str(p.relative_to(out)): digest(p)
            for p in sorted((out / "search/seq2seq-L").glob("trial-*/metrics.json"))
        },
    }
    dual.freeze(out / "breve.json", info)
    return plan, manifest, spec, active, a, b


def candidate(c, spec, variant, seed):
    return dict(
        c,
        **spec["shared"],
        lr=variant["lr"],
        batch=variant["batch"],
        phase="search",
        seed=seed,
        epochs=spec["epochs"],
    )


def search(out, active, spec, plan, fit, clock=time.time):
    dest = out / "comparison"
    cutoff = datetime.fromisoformat(spec["deadline"]).timestamp()
    seeds = spec["seeds"]
    first, second = seeds
    variants = spec["variants"]
    chosen = {}
    ab = {}
    brief = dest / "budget.json"

    def evaluate(c, variant, seed):
        name = dual.family_name(c)
        source = variant["name"][0]
        parent = out / ("search" if source == "A" else "search_b") / name
        cfg = candidate(c, spec, variant, seed)
        reuse = source == "A" and seed == first and name == spec["reuse"].split("/")[0]
        folder = out / "search" / spec["reuse"] if reuse else parent / f"{variant['name']}-{seed}"
        metrics = folder / "metrics.json"
        prev = read(metrics) if metrics.exists() else None
        if prev and prev["config"] != cfg:
            raise ValueError(f"Incompatible {folder}")
        if prev and len(prev["history"]) == spec["epochs"]:
            result = prev
        else:
            if reuse:
                raise ValueError("Missing reference")
            if clock() >= cutoff or brief.exists():
                return None
            result = fit(cfg, folder, source, lambda epoch, score: clock() >= cutoff)
        if result["config"] != cfg:
            raise ValueError(folder)
        if len(result["history"]) != spec["epochs"]:
            return None
        return r.summary(result)

    # Complete each comparison across the three architectures before another variant.
    for variant in variants:
        for c in active:
            name = dual.family_name(c)
            row = evaluate(c, variant, first)
            if row:
                chosen[name, variant["name"]] = row
    for c in active:
        name = dual.family_name(c)
        options = [v for v in variants[1:] if (name, v["name"]) in chosen]
        if options and (name, variants[0]["name"]) in chosen:
            b = max(options, key=lambda v: chosen[name, v["name"]]["score"])
            ab[name] = [[chosen[name, v["name"]]] for v in [variants[0], b]]
            confirmations = [evaluate(c, v, second) for v in [variants[0], b]]
            if all(confirmations):
                for reps, row in zip(ab[name], confirmations, strict=True):
                    reps.append(row)
    paired = len(ab) == len(active)
    n = min((len(a) for a, b in ab.values()), default=0) if paired else 0
    dual.freeze(
        brief,
        {
            "protocol": digest(out / "breve.json"),
            "matched_seeds": seeds[:n],
            "complete_controls": sorted([f"{k[0]}/{k[1]}" for k in chosen]),
            "fallback": not paired,
        },
    )
    from routing120.plots import compare

    if not paired:
        # Never compare raw scores on different panels. Keep the same three families.
        selected = []
        screen = read(out / "screen" / f"round-{plan['screen']['rounds'][-1][0]}.json")
        for c in active:
            name = dual.family_name(c)
            row = chosen.get((name, variants[0]["name"]))
            if not row:
                row = next(x for x in screen if x["config"] == c)
            selected.append(
                dict(
                    row,
                    mean=row["score"],
                    source="A" if row["config"]["phase"] == "search" else "screen",
                    replicas=[row],
                )
            )
        dual.freeze(dest / "selected.json", selected)
        return selected
    for i, stage in enumerate(("search", "search_b")):
        winners = []
        for c in active:
            name = dual.family_name(c)
            reps = ab[name][i][:n]
            w = dict(
                reps[0],
                mean=statistics.mean(x["score"] for x in reps),
                search_best=reps[0],
                replicas=reps,
            )
            dual.freeze(out / stage / name / "winner.json", w)
            winners.append(w)
            if i:
                rows = [chosen[name, v["name"]] for v in variants if (name, v["name"]) in chosen]
                dual.freeze(out / stage / name / "ranking.json", r.sort_runs(rows[1:]))
                compare(
                    rows, out / stage / name / "grafici", f"Fase 2 breve · {name} · seed {first}"
                )
        dual.freeze(out / stage / "selected.json", sorted(winners, key=lambda w: -w["mean"]))
        dual.freeze(dest / ("B.json" if i else "A.json"), dual.fingerprint(out / stage, active))
    common = dict(plan["search"], seeds=seeds[:n])
    return dual.compare_rounds(out, dict(plan, search=common), common, active)


def main(phase):
    from raccolta5m import DATA, ROOT

    r.torch.set_num_threads(6)
    r.torch.backends.mha.set_fastpath_enabled(False)
    out = r.OUTPUT
    if not Path("/mnt/d").is_mount() or shutil.disk_usage(out).free < 12 * 1024**3:
        raise OSError("Check D storage")
    plan, manifest, spec, active, a, b = setup(out, DATA / "manifest.json")
    decision = out / "comparison/selected.json"

    def train(data, c, target, folder, identity, callback=None):
        maximum = plan["micro"]
        while True:
            try:
                return r.fit(data, c, target, folder, ROOT, identity, maximum, callback)
            except r.torch.cuda.OutOfMemoryError:
                if maximum <= 1:
                    raise
                maximum //= 2
            gc.collect()
            r.torch.cuda.empty_cache()

    if phase == "search":
        if decision.exists():
            return
        status(ROOT, "prepare", phase="ricerca_breve")
        cutoff = datetime.fromisoformat(spec["deadline"]).timestamp()
        data = None

        def search_fit(c, folder, source, callback):
            nonlocal data
            if data is None:
                data = r.Corpus(
                    DATA, manifest, plan["search"]["origins"], plan["seed"], "cuda", plan["panel"]
                )
            print("BREVE", folder, c, flush=True)
            return train(data, c, spec["epochs"], folder, a if source == "A" else b, callback)

        if time.time() >= cutoff:
            print("Budget exhausted, selecting complete runs", flush=True)
        search(out, active, spec, plan, search_fit)
    elif phase == "final":
        selected = read(decision)
        if len(selected) != 3 or {dual.family_name(w["config"]) for w in selected} != set(
            spec["families"]
        ):
            raise ValueError("Unexpected finalists")
        identity = dict(b, selection=digest(decision))
        status(ROOT, "prepare", phase="final")
        data = r.Corpus(DATA, manifest, None, plan["seed"], "cuda", plan["panel"])

        def final_fit(data, c, target, folder):
            return train(data, c, target, folder, identity)

        r.final(data, plan, out / "final", selected, final_fit, ROOT)
    else:
        raise ValueError(phase)


if __name__ == "__main__":
    main(sys.argv[1])
