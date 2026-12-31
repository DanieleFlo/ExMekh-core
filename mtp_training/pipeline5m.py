"""One foreground owner of the GPU, from collection through final testing."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

from raccolta5m import ROOT, collect, gpu_idle, write


def pipeline():
    if (ROOT/"done.json").is_file():
        print("Already completed")
        return
    with (ROOT/"pipeline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        flag=Path("/tmp/ds4-gpu-ready.flag")
        if flag.exists():
            raise RuntimeError("GPU handoff already signalled")
        gpu_idle()
        error=ROOT/"error.json"
        if error.exists():
            error.replace(ROOT/f"error-{time.time_ns()}.json")
        try:
            print("Q8 COLLECTION",time.ctime(),flush=True)
            collect()
            gpu_idle()
            for phase in ("grid","full"):
                print("START",phase,time.ctime(),flush=True)
                subprocess.run([sys.executable,"-u","scala5m.py",phase],check=True)
            while True:
                available=int(subprocess.check_output(
                    ["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                    text=True).splitlines()[0])
                try:
                    gpu_idle()
                    if available>=18432:
                        break
                except RuntimeError:
                    pass
                time.sleep(30)
            with flag.open("x") as f:
                f.write("done\n")
            status=dict(stage="done",free_mib=available,updated=time.time())
            write(ROOT/"done.json",status)
            write(ROOT/"progress.json",status)
        except Exception:
            write(ROOT/"error.json",dict(error=traceback.format_exc(),updated=time.time()))
            raise


if __name__=="__main__":
    pipeline()
