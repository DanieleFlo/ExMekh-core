"""Freeze the local sources and input provenance without opening the test labels."""

import csv
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

LAB = Path("/mnt/c/Users/danie/.codex/worktrees/qwen4-mtp-expert-prediction/ds4/mtp_training")
ROOT = Path("/home/daniele/ds4/.test-tmp/mtp5m-20261213")
OUT = Path("/mnt/d/ExMekh-MTP5M/archivio120/articolo-20261215")
RUN = OUT.parents[1] / "risultati120"
PREV = ROOT.parent / "dual120-20261215"
BASE = OUT / "base"


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def sha(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def load(f):
    return json.loads(f.read_bytes())


def git(*args):
    return subprocess.check_output(["git", "-C", str(LAB.parent), *args])


def sums(folder, paths):
    return "".join(f"{sha(p)}  {p.relative_to(folder).as_posix()}\n" for p in sorted(paths))


def verify(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        h, n = line.split("  ", 1)
        check(sha(folder / n) == h, n)


def save(p, content):
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, Path):
        content = content.read_bytes()
    if isinstance(content, str):
        content = content.encode()
    if p.exists():
        check(p.read_bytes() == content, p)
    else:
        t = p.with_suffix(p.suffix + ".tmp")
        t.write_bytes(content)
        t.replace(p)


def main():
    if (BASE / "SHA256SUMS").exists():
        verify(BASE)
        return
    check(shutil.disk_usage("/mnt/d").free > 32 * 1024**3, "free space")
    ex = load(RUN / "experiment.json")
    env = load(RUN / "environment.json")
    meta = env["collection"]
    manifest = ROOT / "dataset-q8/manifest.json"
    check(sha(manifest) == ex["manifest"] and load(manifest)["meta"] == meta, manifest)
    check(git("rev-parse", "HEAD").decode().strip() == env["runtime"]["git_head"], "head")
    save(BASE / "git/revisione.txt", git("rev-parse", "HEAD"))
    save(BASE / "git/ramo.txt", git("branch", "--show-current"))
    save(
        BASE / "git/estrattore.patch",
        git("diff", "--binary", "HEAD", "--", "ds4.c", "Makefile"),
    )
    for n in (
        "ds4.c",
        "Makefile",
        "ds4_qwen4_bulk.inc",
        "config/qwen4-35b-cuda-standard.env",
        "tools/qwen4_collect_mep.py",
        "tools/qwen4_mep4_format.py",
        "tools/qwen4_replay_mep.py",
    ):
        save(BASE / "codice" / n, LAB.parent / n)
    check(
        sha(BASE / "codice/config/qwen4-35b-cuda-standard.env") == meta["profile"],
        "profile",
    )
    save(BASE / "binario/ds4", ROOT / "build/ds4")
    check(sha(BASE / "binario/ds4") == meta["binary"], "binary")
    for mask in [
        "*.py",
        "*.md",
        "*.ipynb",
        "requirements.txt",
        "config/*.json",
        "modelli/*.py",
        "dati/*.py",
        "test/*.py",
        "benchmark_classici/*.py",
        "benchmark_classici/*.cpp",
        "routing120/*.py",
        "routing120/*.csv",
        "routing120/*.json",
    ]:
        for p in LAB.glob(mask):
            save(BASE / "codice/mtp_training" / p.relative_to(LAB), p)
    code = BASE / "codice/mtp_training"
    lock = load(code / "routing120/search_b.lock.json")
    check(sha(RUN / "experiment.json") == lock["parent_sha256"], "lineage")
    check(sha(code / "routing120/search_b.json") == lock["settings_sha256"], "settings")
    check(sha(code / "routing120/plan.json") == ex["plan"], "plan")
    for k, v in {**ex["code"], **lock["changes"]}.items():
        check(sha(code / k) == v, k)
    save(BASE / "protocollo_A.zip", ROOT.parent / "scienza120-20261214/mtp120-source.zip")
    with zipfile.ZipFile(BASE / "protocollo_A.zip") as z:
        for k, v in ex["code"].items():
            check(hashlib.sha256(z.read("mtp_training/" + k)).hexdigest() == v, k)
    for project in (
        "scienza120-20261214",
        "classico120-20261214",
        "audit120-20261214",
        "loss120-20261214",
        "archivio120-20261214",
        "dual120-20261215",
    ):
        folder = ROOT.parent / project
        for n in (
            "VERIFICA.md",
            "published.json",
            "suite.log",
            "dual.log",
            "dual2.log",
            "nb3.log",
            "pruning_recovery_v2.py",
            "initial.json",
            "selection-0.json",
            "confirmation.json",
            "stats.log",
            "confirm.log",
            "eq.log",
            "snapshot.log",
            "preflight.py",
            "check_prune.py",
        ):
            if (folder / n).is_file():
                save(BASE / "verifiche" / project / n, folder / n)
    for p in ROOT.glob("*.log"):
        if p.name != "pipeline.log":
            save(BASE / "estrazione" / p.name, p)
    save(BASE / "estrazione/proposta-120.md", ROOT / "proposta-120.md")
    save(BASE / "dati/manifest.json", manifest)
    save(BASE / "dati/provenance.json", ROOT / "sources/provenance.json")
    save(
        BASE / "dati/deduplicazione/manifest.json",
        ROOT.parent / "qwen4-mep-20261208/dataset-mtp4/manifest.json",
    )
    for p in sorted((ROOT / "sources").glob("*.jsonl")):
        check(sha(p) == meta["source"][p.name], p)
        save(BASE / "dati/input_privati" / p.name, p)
        check(sha(BASE / "dati/input_privati" / p.name) == meta["source"][p.name], p)
    check(len(list((BASE / "dati/input_privati").glob("*.jsonl"))) == 9, "input count")
    for k, v in meta["source"]["sha256"].items():
        check(sha(ROOT / f"sources/tulu{k}.parquet") == v, k)
    with (BASE / "dati/tracce.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "split", "origins", "bytes", "manifest_sha256", "location"])
        for shard in load(manifest)["shards"]:
            p = manifest.parent / shard["file"]
            check(p.stat().st_size == shard["bytes"], p)
            writer.writerow(
                [shard[k] for k in ("file", "split", "origins", "bytes", "sha256")] + [p.resolve()]
            )
    packs = sorted(
        {d.metadata["Name"] + "==" + d.version for d in importlib.metadata.distributions()}
    )
    save(BASE / "ambiente/pacchetti.txt", "\n".join(packs) + "\n")
    save(BASE / "ambiente/python.txt", sys.executable + "\n" + sys.version + "\n")
    save(
        BASE / "ambiente/gpu.csv",
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv",
            ]
        ),
    )
    for p in (ROOT / "prove").rglob("*"):
        if p.is_file():
            save(BASE / "piloti/Q8_40" / p.relative_to(ROOT / "prove"), p)
    for p in LAB.glob("Laboratorio-q6_*.zip"):
        save(BASE / "piloti" / p.name, p)
    for sub in ("risultati", "grafici"):
        for p in (LAB / sub).rglob("*"):
            if p.is_file() and p.suffix in (".csv", ".json", ".png", ".md", ".log"):
                save(BASE / "piloti" / p.relative_to(LAB), p)
    files = [f for f in BASE.rglob("*") if f.is_file() and f.suffix != ".tmp"]
    save(BASE / "SHA256SUMS", sums(BASE, files))
    verify(BASE)
    print(
        "verified",
        len(files),
        sum(p.stat().st_size for p in files),
        sha(BASE / "SHA256SUMS"),
    )


if __name__ == "__main__":
    main()
