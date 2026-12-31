"""One GPU owner for phase 3 with diagnostic cold-start evaluation."""

import fcntl
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

from raccolta5m import ROOT, collect, digest, gpu_idle, write

HERE = Path(__file__).resolve().parent


def pipeline():
    if (ROOT / "done.json").exists():
        print("Already completed")
        return
    with (ROOT / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        flag = Path("/tmp/ds4-gpu-ready.flag")
        if flag.exists():
            raise RuntimeError("GPU handoff already signalled")
        gpu_idle()
        error = ROOT / "error.json"
        if error.exists():
            error.replace(ROOT / f"error-{time.time_ns()}.json")
        try:
            print("FASE 3 · Q8 integrity check", time.ctime(), flush=True)
            write(
                ROOT / "progress.json",
                {"stage": "prepare", "phase": "verifica_Q8_fase3", "updated": time.time()},
            )
            collect()
            ready = HERE / "cold_start.lock.json"
            until = time.monotonic() + 3600
            while not ready.is_file() and time.monotonic() < until:
                time.sleep(3)
            for meta in (HERE / "breve120.lock.json", ready):
                for path, sha in json.loads(meta.read_bytes()).items():
                    if digest(HERE / path) != sha:
                        raise ValueError(f"Protocollo modificato {path}")
            gpu_idle()
            print("START fase 3", time.ctime(), flush=True)
            subprocess.run([sys.executable, "-u", str(HERE / "fase3_cold.py")], check=True, cwd=HERE)
            while True:
                available = int(
                    subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                        text=True,
                    ).splitlines()[0]
                )
                try:
                    gpu_idle()
                    if available >= 18432:
                        break
                except RuntimeError:
                    pass
                time.sleep(30)
            with flag.open("x") as f:
                f.write("done\n")
            status = {"stage": "done", "free_mib": available, "updated": time.time()}
            write(ROOT / "done.json", status)
            write(ROOT / "progress.json", status)
        except Exception:
            write(error, {"error": traceback.format_exc(), "updated": time.time()})
            raise


if __name__ == "__main__":
    pipeline()
