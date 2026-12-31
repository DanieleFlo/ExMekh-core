"""Bound the current phase to 50 durable epochs per finalist, with no test pass."""

import argparse
import fcntl
import os
import select
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from raccolta5m import gpu_idle, write
from riprendi_fase3 import ARC, HERE, OUT, ROOT, check, load, locked, require, sha

LIMIT = 50
NAMES = ["seq2seq-L", "ssd-L", "ssd_attn-L"]
FINAL = OUT / "final"
STORE = ARC / "pausa50"
FLAG = Path("/tmp/ds4-gpu-ready.flag")
STATE = ROOT / "coda50.json"
LOCK = HERE / "pausa50.lock.json"


def event(stage, **fields):
    state = {"stage": stage, "updated": time.time(), "limit": LIMIT, **fields}
    write(STATE, state)
    print(state, flush=True)


def validate():
    require(not FLAG.exists() and not (ROOT / "done.json").exists(), "Closed or released")
    require(not (ARC / "STOP").exists(), "Archive on hold")
    for lock in ("breve120.lock.json", "cold_start.lock.json", "pausa50.lock.json"):
        hashes = load(HERE / lock)
        require(bool(hashes), lock)
        for name, value in hashes.items():
            require(sha(HERE / name) == value, name)
    winners = check(OUT, ARC)
    require(
        [w["config"]["arch"] + "-" + w["config"]["size"] for w in winners] == NAMES, "Selection"
    )
    require(
        not any(
            (FINAL / name).exists()
            for name in ("ranking.json", "decision.json", "finished.json", "test-report.json")
        ),
        "Already assessed",
    )
    require(not list(FINAL.glob("*/test.json")), "Unexpected test")
    for name in NAMES:
        metrics = FINAL / name / "metrics.json"
        if metrics.exists():
            require(len(load(metrics)["history"]) <= LIMIT, "Past limit")
    return winners


def process(pid, owner):
    folder = Path("/proc") / str(pid)

    def args(n):
        return (Path("/proc") / str(n) / "cmdline").read_bytes().decode().strip("\0").split("\0")

    require((folder / "cwd").resolve() == HERE, "Training directory")
    require(int((folder / "stat").read_text().split()[3]) == owner, "Parent process mismatch")
    require(
        args(pid) == [sys.executable, "-u", str(HERE / "fase3_cold.py")],
        "Training process mismatch",
    )
    require(args(owner) == [sys.executable, "-u", "pipeline_fase3.py"], "Owner mismatch")
    require(locked(ROOT / "pipeline.lock"), "Missing pipeline lock")


def ready(folder, cold):
    # The trainer writes last, best, metrics, and finally the cold JSON by atomic rename.
    if not cold.is_file():
        return False
    m = load(folder / "metrics.json")
    meta = load(cold)["meta"]
    require(
        len(m["history"]) == LIMIT
        and m["history"][-1]["epoch"] == LIMIT
        and meta["epoch"] == LIMIT,
        "Epoch mismatch",
    )
    require((folder / "best.pt").is_file() and (folder / "last.pt").is_file(), "Missing weights")
    return True


def handover(pid, owner):
    # Bind the interrupt to the original trainer, even if a PID is later recycled.
    trainer = os.pidfd_open(pid)
    parent = os.pidfd_open(owner)
    try:
        process(pid, owner)
        folder = FINAL / NAMES[0]
        cold = FINAL / "cold_start" / folder.name / f"epoch-{LIMIT:03d}.json"
        last = None
        while not ready(folder, cold):
            p = load(ROOT / "progress.json")
            require(
                p["stage"] == "final" and p["name"] == folder.name and p["epoch"] <= LIMIT + 1,
                "Unexpected progress",
            )
            if p != last:
                event("waiting", pid=pid, owner=owner, progress=p)
                last = p
            delay = 0.05 if p["epoch"] == LIMIT and p["seen"] >= 3800000 else 2
            require(not select.select([trainer, parent], [], [], delay)[0], "Trainer exited early")
        process(pid, owner)
        # Rebuild the derivative CSV and figure from the committed JSON on restart.
        signal.pidfd_send_signal(trainer, signal.SIGINT)
        event("handover", epoch=LIMIT, pid=pid, owner=owner)
        for fd in (trainer, parent):
            require(bool(select.select([fd], [], [], 180)[0]), "Process still active")
    finally:
        os.close(trainer)
        os.close(parent)


def recorder():
    if locked(ARC / "registro.lock"):
        return
    with (ARC / "registro.log").open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, "-B", "-u", "breve/registro_breve.py", "--watch"],
            cwd=ARC,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1"),
        )
    for _ in range(100):
        if locked(ARC / "registro.lock"):
            return
        require(proc.poll() is None, "Archive failed")
        time.sleep(0.2)
    raise RuntimeError("No archive lock")


def run(args):
    with (ROOT / "coda50.lock").open("a") as queue:
        fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            validate()
            if args.follow:
                handover(*args.follow)
            with (ROOT / "pipeline.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                validate()
                error = ROOT / "error.json"
                if error.exists():
                    trace = load(error)["error"]
                    require(
                        not args.follow
                        or ("fase3_cold.py" in trace and "CalledProcessError" in trace),
                        trace,
                    )
                    error.replace(ROOT / f"error-transition50-{time.time_ns()}.json")
                recorder()
                for attempt in range(90):
                    try:
                        gpu_idle()
                        break
                    except RuntimeError:
                        if attempt == 89:
                            raise
                        time.sleep(2)
                event("training", order=NAMES)
                with (ROOT / "pipeline.log").open("ab") as log:
                    subprocess.run(
                        [sys.executable, "-B", "-u", str(HERE / "allena50.py")],
                        check=True,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=HERE,
                    )
                receipt = STORE / "verifica.json"
                require(
                    load(receipt)["epochs"] == dict.fromkeys(NAMES, LIMIT), "Incomplete receipt"
                )
                pause = {
                    "stage": "paused",
                    "phase": "final",
                    "name": "pausa50",
                    "epoch": LIMIT,
                    "next_epoch": LIMIT + 1,
                    "schedule": 200,
                    "updated": time.time(),
                    "receipt": str(receipt),
                    "sha256": sha(receipt),
                }
                write(ROOT / "pause-20261216-50.json", pause)
                write(ROOT / "progress.json", pause)
                event("paused", receipt=str(receipt), epochs=load(receipt)["epochs"])
        except Exception:
            event("failed", reason=traceback.format_exc())
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--follow", nargs=2, type=int, metavar=("TRAINER", "OWNER"))
    group.add_argument("--resume", action="store_true")
    group.add_argument("--check", nargs=2, type=int, metavar=("TRAINER", "OWNER"))
    args = parser.parse_args()
    if args.check:
        validate()
        process(*args.check)
        print("Verified current owner, trainer, schedule and selection")
    else:
        run(args)
