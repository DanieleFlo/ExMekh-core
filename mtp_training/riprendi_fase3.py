"""Manual restart of the already selected 5M final training. No timer or login task."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARC = Path("/mnt/d/ExMekh-MTP5M/archivio120/articolo-20261215")
ROOT = Path("/home/daniele/ds4/.test-tmp/mtp5m-20261213")
OUT = ARC.parents[1] / "risultati120"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check(out, archive):
    proof = load(archive / "sera/verificato.json")
    require(proof["next"] == "phase3" and proof["phase"] == "phase2_closed", "Phase 2 still open")
    selected = out / "comparison/selected.json"
    require(sha(selected) == proof["selection_sha256"], "Changed final selection")
    budget = out / "comparison/budget.json"
    require(sha(budget) == proof["budget_sha256"], "Changed budget")
    controls = load(budget)
    require(
        controls["matched_seeds"] == [35] and controls["selection_limit"] == proof["epoch"],
        "Unexpected search budget",
    )
    for key, h in controls["metrics_sha256"].items():
        require(sha(out / key / "metrics.json") == h, "Changed comparison " + key)
    winners = load(selected)
    require(
        len(winners) == 3
        and {w["config"]["arch"] for w in winners} == {"seq2seq", "ssd", "ssd_attn"},
        "Wrong finalists",
    )
    require([w["config"] for w in winners] == proof["models"], "Configuration changed")
    return winners


def locked(name):
    with name.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Only validate saved files")
    parser.add_argument("--start", action="store_true", help="Manually launch phase 3")
    args = parser.parse_args()
    require(args.start != args.check, "Choose --start or --check")
    for name, value in load(HERE / "breve120.lock.json").items():
        require(sha(HERE / name) == value, name)
    winners = check(OUT, ARC)
    print(
        "Selection verified",
        [(w["config"]["arch"], w["config"]["lr"], w["config"]["batch"]) for w in winners],
        flush=True,
    )
    if args.check:
        return
    require(
        not (ROOT / "done.json").exists() and not Path("/tmp/ds4-gpu-ready.flag").exists(),
        "Training done or GPU released",
    )
    require(not locked(ROOT / "pipeline.lock"), "Coordinator already running")
    require(not (ARC / "STOP").exists(), "Archive on hold")
    if not locked(ARC / "registro.lock"):
        with (ARC / "registro.log").open("ab") as log:
            child = subprocess.Popen(
                [sys.executable, "-B", "-u", "breve/registro_breve.py", "--watch"],
                cwd=ARC,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1"),
            )
        for _ in range(50):
            if locked(ARC / "registro.lock"):
                break
            if child.poll() is not None:
                break
            time.sleep(0.2)
        require(locked(ARC / "registro.lock"), "Archive writer did not start")
    ready = ARC / "FASE_2_SALVATA.md"
    if ready.is_file():
        ready.replace(ARC / "sera/FASE_2_SALVATA.md")
    os.chdir(HERE)
    os.execv(sys.executable, [sys.executable, "-u", "pipeline_fase3.py"])


if __name__ == "__main__":
    main()
