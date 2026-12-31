"""One-off phase 2 closeout, never launches training. Run on CPU in WSL."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import argparse
import csv
import fcntl
import math
import select
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

LAB = Path("/mnt/c/Users/danie/.codex/worktrees/qwen4-mtp-expert-prediction/ds4/mtp_training")
ARC = Path("/mnt/d/ExMekh-MTP5M/archivio120/articolo-20261215")
ROOT = Path("/home/daniele/ds4/.test-tmp/mtp5m-20261213")
OUT = ARC.parents[1] / "risultati120"
ACTIVE = OUT / "search_b/ssd_attn-L/B-lr-35"
MAX_EPOCH = 15
LAST_START = datetime.fromisoformat("2026-12-15T22:32:00+01:00").timestamp()
TAG = "20261215-sera"
WORK = ARC / "sera"
READY = ARC / "FASE_2_SALVATA.md"
sys.path[:0] = [str(LAB), str(ARC / "breve"), str(ARC / "strumenti")]
from provenienza import check, load, sha, verify
from registro_breve import LIVE, data, snapshot, write


def live_fd(pid, args, cwd, log):
    proc = Path("/proc") / str(pid)
    fd = os.pidfd_open(pid)
    check((proc / "cwd").resolve() == cwd and (proc / "fd/1").resolve() == log, "Wrong owner")
    check(
        (proc / "cmdline").read_bytes().decode().strip("\x00").split("\x00")
        == [sys.executable, *args],
        pid,
    )
    return fd


def exited(fd, ms=0):
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    return bool(poll.poll(ms))


def monitor():
    parent = live_fd(67568, ["-u", "pipeline_breve.py", "--attendi"], LAB, ROOT / "pipeline.log")
    child = live_fd(70564, ["-u", str(LAB / "breve120.py"), "search"], LAB, ROOT / "pipeline.log")
    check("PPid:\t67568\n" in Path("/proc/70564/status").read_text(), "Parent changed")
    check((ACTIVE / "run.json").is_file() and not (OUT / "final").exists(), "Wrong phase")
    print("Watching PID 70564 at", time.ctime(), flush=True)
    data(
        WORK / "attesa.json",
        {
            "pid": os.getpid(),
            "training": 70564,
            "coordinator": 67568,
            "target": MAX_EPOCH,
            "deadline": LAST_START,
            "updated": time.time(),
            "next": "pause_before_final",
        },
    )
    previous = None
    while True:
        check(not exited(child) and not exited(parent), "Training exited separately")
        state = load(ROOT / "progress.json")
        check(state["stage"] == "search" and state["name"] == "B-lr-35", "Different job")
        ep = state["epoch"]
        if previous != ep:
            print("Observed", ep, state["seen"], time.ctime(), flush=True)
            previous = ep
        # The next epoch is announced strictly after last, best, metrics and loss are durable.
        if (ep > MAX_EPOCH or time.time() >= LAST_START) and state["seen"] == 0:
            metrics = load(ACTIVE / "metrics.json")
            check(len(metrics["history"]) == ep - 1 and ep > 1, "Incomplete epoch")
            check(
                all((ACTIVE / f).stat().st_size > 10000 for f in ("last.pt", "best.pt")),
                "Missing checkpoint",
            )
            check(
                not (OUT / "final").exists() and not (ROOT / "done.json").exists(),
                "Final already launched",
            )
            for fd in (parent, child):
                if not exited(fd):
                    signal.pidfd_send_signal(fd, signal.SIGTERM)
                    check(exited(fd, 30000), "Could not stop worker")
            data(
                WORK / "arresto.json",
                {
                    "at": time.time(),
                    "completed": ep - 1,
                    "observed": state,
                    "hashes": {p.name: sha(p) for p in ACTIVE.iterdir() if p.is_file()},
                },
            )
            print("Stopped at committed epoch", ep - 1, flush=True)
            return
        time.sleep(1)


def stop_recorder():
    if not Path("/proc/71259").exists():
        return
    fd = live_fd(
        71259, ["-B", "-u", "breve/registro_breve.py", "--watch"], ARC, ARC / "registro.log"
    )
    marker = ARC / "STOP"
    token = f"pause phase 2 {os.getpid()}"
    with marker.open("x") as f:
        f.write(token)
    try:
        check(exited(fd, 120000), "Recorder did not stop")
    finally:
        if marker.is_file() and marker.read_text() == token:
            marker.unlink()


def decide(source, dest, limit, plot=True):
    import breve120 as m
    from routing120 import dual
    from routing120 import run as r
    from routing120.plots import compare

    spec = load(LAB / "breve120.json")
    plan = load(r.PLAN)
    base = load(source / "experiment.json")
    extended = load(source / "dual.json")["identity"]
    check(load(source / "breve.json")["protocol"] == spec, "Protocol mismatch")
    check(
        sha(source / "design.json") == base["design"]
        and sha(source / "audit.json") == base["audit"],
        "Split or panel changed",
    )
    check(1 <= limit <= MAX_EPOCH, limit)
    active = m.active_configs(source, plan, spec)
    existing = dest / "comparison/budget.json"
    if existing.exists():
        prev = load(existing)
        check(
            prev.get("amendment") == TAG and prev.get("selection_limit") == limit,
            "Existing selection changed",
        )
        for key, value in prev["metrics_sha256"].items():
            check(sha(source / key / "metrics.json") == value, key)
    groups = [[], []]
    records = []
    controls = []
    classic = None
    hashes = {}
    for c in active:
        name = dual.family_name(c)
        rows = []
        for i, (stage, identity) in enumerate((("search", base), ("search_b", extended))):
            variant = spec["variants"][i]
            key = f"{stage}/{name}/{variant['name']}-35"
            if i == 0 and name == "seq2seq-L":
                key = "search/" + spec["reuse"]
            run = source / key
            meta = load(run / "run.json")
            result = load(run / "metrics.json")
            cfg = m.candidate(c, spec, variant, 35)
            check(meta["identity"] == identity and result["config"] == meta["config"] == cfg, key)
            check(
                result["origins"] == meta["size"]["train"] == 800170
                and Path(result["folder"]) == run,
                key,
            )
            hist = result["history"]
            check(len(hist) >= limit and len(hist) <= cfg["epochs"], key)
            for e, x in enumerate(hist[:limit], 1):
                check(x["epoch"] == e and x["score"] == x["panel"]["net"]["score"], key)
                if classic is None:
                    classic = x["panel"]["classic"]["score"]
                check(
                    math.isclose(classic, x["panel"]["classic"]["score"], abs_tol=1e-6),
                    "Different panel",
                )
            summary = r.summary(result, limit)
            w = dict(
                summary,
                mean=summary["score"],
                common_mean=summary["score"],
                source="AB"[i],
                search_best=summary,
                replicas=[summary],
                observed_epochs=len(hist),
                selection_limit=limit,
            )
            groups[i].append(w)
            rows.append(summary)
            controls.append(key)
            hashes[key] = sha(run / "metrics.json")
            best = hist[summary["best_epoch"] - 1]
            record = {
                "configuration": name,
                "search": w["source"],
                "seed": 35,
                "observed_epochs": len(hist),
                "selection_limit": limit,
                "best_epoch": w["best_epoch"],
                "lr": cfg["lr"],
                "batch": cfg["batch"],
                "loss": best["loss"],
                "loss_val": best["loss_val"],
                "score": w["score"],
                "classic": classic,
                "delta_pp": 100 * (w["score"] - classic),
            }
            for k in ("8", "16", "32", "64", "90"):
                for method in ("net", "classic", "lfu128"):
                    record[method + "_R" + k] = best["panel"][method][k]["avg"]
            records.append(record)
        if plot:
            compare(
                rows,
                dest / "comparison/grafici" / name,
                f"Fase 2 · {name} · seed 35 · prime {limit} epoche",
                target=limit,
            )
    ranking, sel = dual.choose(list(zip(*groups, strict=True)), 3)
    check(len(sel) == 3 and len({w["config"]["arch"] for w in sel}) == 3, "Unexpected families")
    for record in records:
        a, b = [r for r in records if r["configuration"] == record["configuration"]]
        record["B_minus_A_pp"] = 100 * (b["score"] - a["score"])
        record["winner"] = record["search"] == ("B" if b["score"] > a["score"] else "A")
    comp = dest / "comparison"
    comp.mkdir(exist_ok=True, parents=True)
    tmp = comp / "comparison.csv.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(comp / "comparison.csv")
    dual.freeze(
        comp / "budget.json",
        {
            "matched_seeds": [35],
            "fallback": False,
            "protocol": sha(source / "breve.json"),
            "amendment": TAG,
            "complete_controls": controls,
            "selection_limit": limit,
            "original_schedule": 20,
            "omitted": ["B-batch", "seed-137"],
            "metrics_sha256": hashes,
            "selection": "maximum composite within common prefix, tie A",
        },
    )
    for i, stage in enumerate(("search", "search_b")):
        for w in groups[i]:
            dual.freeze(dest / stage / dual.family_name(w["config"]) / "winner.json", w)
        dual.freeze(dest / stage / "selected.json", sorted(groups[i], key=lambda w: -w["score"]))
        dual.freeze(comp / ("AB"[i] + ".json"), dual.fingerprint(dest / stage, active))
    dual.freeze(comp / "ranking.json", ranking)
    dual.freeze(comp / "selected.json", sel)
    return sel


def close():
    check(not (OUT / "final").exists() and not (ROOT / "done.json").exists(), "Unexpected final")
    stop_recorder()
    with (ARC / "registro.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        limit = min(MAX_EPOCH, len(load(ACTIVE / "metrics.json")["history"]))
        check(limit >= 7, "Too few observations")
        data(
            ROOT / "progress.json",
            {"stage": "prepare", "phase": "archivio_fase_2", "updated": time.time()},
        )
        for n, v in load(LAB / "breve120.lock.json").items():
            check(sha(LAB / n) == v, n)
        check(
            load(OUT / "experiment.json")["manifest"] == sha(ROOT / "dataset-q8/manifest.json"),
            "Manifest changed",
        )
        sel = decide(OUT, OUT, limit)
        print(
            "Selection frozen",
            [(w["config"]["arch"], w["source"], w["score"]) for w in sel],
            flush=True,
        )
        status = {
            "stage": "paused",
            "phase": "phase2_closed",
            "next": "phase3",
            "updated": time.time(),
            "epoch": limit,
            "selection_sha256": sha(OUT / "comparison/selected.json"),
            "budget_sha256": sha(OUT / "comparison/budget.json"),
            "seed": 35,
            "models": [w["config"] for w in sel],
        }
        data(ROOT / f"pause-{TAG}.json", status)
        data(ROOT / "progress.json", status)
        # One writer for the complete final epoch, the paired tables and the two ZIP files.
        snapshot(True)
        check(
            sha(LIVE / "risultati120/comparison/selected.json") == status["selection_sha256"],
            "Copy mismatch",
        )
        check(
            sha(LIVE / "risultati120/comparison/comparison.csv")
            == sha(OUT / "comparison/comparison.csv"),
            "CSV mismatch",
        )
        for p in (ARC / "pesi").rglob("*.json"):
            entry = load(p)
            check(sha(ARC / entry["file"]) == entry["sha256"], p)
        for label in ("02_ricerca_A", "03_confronto_AB"):
            z = ARC / "fotografie" / (label + ".zip")
            check(sha(z) == z.with_suffix(".sha256").read_text().split()[0], z)
        verify(LIVE)
        verify(ARC / "base")
        for src in OUT.rglob("metrics.json"):
            rel = src.parent.relative_to(OUT)
            r = load(src)
            for tag, epoch in (("last", len(r["history"])), ("best", r["best_epoch"])):
                entry = load(ARC / "pesi" / rel / f"{tag}-{epoch:03d}.json")
                check(entry["epoch"] == epoch and entry["run"] == rel.as_posix(), src)
                check(sha(src.parent / (tag + ".pt")) == entry["sha256"], src)
        check(
            sha(LIVE / "risultati120" / ACTIVE.relative_to(OUT) / "metrics.json")
            == sha(ACTIVE / "metrics.json"),
            "Last trial missing",
        )

        check(not (OUT / "final").exists(), "Final not permitted")
        check(not Path("/tmp/ds4-gpu-ready.flag").exists(), "Unexpected GPU release")
        info = load(LIVE / "stato.json")
        details = dict(
            status,
            verified=time.time(),
            epochs=info["epochs"],
            checkpoints=info["checkpoints"],
            zip_sha256=sha(ARC / "fotografie/03_confronto_AB.zip"),
            archive_sha256=sha(LIVE / "SHA256SUMS"),
        )
        data(WORK / "verificato.json", details)
        os.sync()
        write(
            READY,
            "# Fase 2 salvata · "
            + time.strftime("%d/%m/%Y %H.%M %Z")
            + "\n\n"
            + "Training e registratore arrestati. Archivio verificato. Il PC può essere spento. La fase 3 è in attesa di avvio manuale.\n\n"
            + f"Confronto sulle prime {limit} epoche, seed 35. Archiviate {info['epochs']} epoche e {info['checkpoints']} checkpoint.\n\n"
            + "[Selezione](registro/risultati120/comparison/comparison.csv) · [Verifica](sera/verificato.json)\n",
        )
        os.sync()
        print("ARCHIVE VERIFIED, PAUSED BEFORE PHASE 3", details, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--close-stopped", action="store_true")
    args = parser.parse_args()
    check(args.watch != args.close_stopped, "Choose exactly one mode")
    with (WORK / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if READY.exists():
            return
        if args.watch:
            monitor()
        with (ROOT / "pipeline.lock").open("a") as lock2:
            fcntl.flock(lock2, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check(not Path("/proc/70564").exists(), "Worker still running")
            for attempt in range(3):
                try:
                    close()
                    return
                except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
                    traceback.print_exc()
                    if attempt == 2:
                        raise
                    time.sleep(10)


if __name__ == "__main__":
    main()
