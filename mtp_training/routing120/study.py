"""Protocol invariants and metadata captured before the first optimization step."""

import platform
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch

from .data import DOMAINS, SPLITS, panel_indices, partition
from .metrics import BANDS, PANEL_KS
from .train import atomic, digest, read

LAB = Path(__file__).resolve().parents[1]


def validate(plan, manifest):
    """Fail on unsupported options rather than silently ignoring them."""
    if (plan["history"], plan["mtp"], plan["horizon"]) != (200, 50, 120):
        raise ValueError("This implementation requires history=200, mtp=50 and horizon=120")
    if (
        not set(PANEL_KS).issubset(plan["ks"])
        or plan["ks"] != sorted(set(plan["ks"]))
        or not 1 <= min(plan["ks"]) <= max(plan["ks"]) < 255
    ):
        raise ValueError("Invalid evaluation budgets")
    seeds = plan["search"]["seeds"]
    if len(set(seeds)) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Independent confirmation seeds required")
    meta = manifest["meta"]
    if (meta["format"], meta["steps"], meta["horizon"], meta["mode"]) != (
        "DS4BULK1",
        4,
        40,
        "teacher-forced",
    ):
        raise ValueError("Incompatible frozen feature format")
    counts = Counter()
    seen = set()
    for shard in manifest["shards"]:
        if shard["file"] in seen:
            raise ValueError("Repeated shard")
        seen.add(shard["file"])
        for seq in shard["sequences"]:
            if seq["domain"] not in DOMAINS:
                raise ValueError("Unknown corpus stratum")
            counts[shard["split"], seq["domain"]] += seq["used"]
    for s, weight in zip(SPLITS, (80, 10, 10), strict=True):
        for d, p in zip(DOMAINS, (45, 35, 20), strict=True):
            if counts[s, d] != manifest["origins"] * weight * p // 10000:
                raise ValueError(f"Incorrect final quota for {s}/{d}")


def design(plan, manifest):
    """Compact reproducible assignment by shard/sequence indices. No text or routes."""
    phases = {}
    for phase in ("screen", "search", "final"):
        parts = partition(manifest, plan[phase].get("origins"), plan["seed"])
        panel = panel_indices(parts["val"], plan["panel"], plan["seed"])
        phases[phase] = {
            "groups": {
                s: [[i, j, shards[i][j]] for i in sorted(shards) for j in sorted(shards[i])]
                for s, shards in parts.items()
            },
            "panel": [
                [i, j, points] for i, seqs in panel.items() for j, points in seqs.items() if points
            ],
        }
    return {
        "schema": 1,
        "bands": [list(pair) for pair in BANDS],
        "selection_k": [8, 16, 32],
        "phases": phases,
    }


def source_hashes():
    sources = [*sorted((LAB / "routing120").glob("*.py"))]
    sources.extend(
        LAB / name
        for name in (
            "dati/bulk.py",
            "dati/prepara5m.py",
            "raccolta5m.py",
            "scala5m.py",
            "pipeline5m.py",
        )
    )
    return {str(p.relative_to(LAB)): digest(p) for p in sources}


def runtime():
    try:
        head = subprocess.check_output(
            ["git", "-C", str(LAB), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    device = None
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        device = {
            "name": prop.name,
            "memory_bytes": prop.total_memory,
            "capability": [prop.major, prop.minor],
            "bf16": torch.cuda.is_bf16_supported(),
        }
    return {
        "git_head": head,
        "python": sys.version,
        "os": platform.system(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "gpu": device,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "packages": {p: version(p) for p in ("torch", "numpy", "optuna", "matplotlib")},
    }


def persist(out, plan, manifest, ident):
    assignment = design(plan, manifest)
    path = out / "design.json"
    if path.exists() and read(path) != assignment:
        raise ValueError("Split or validation panel changed")
    if not path.exists():
        atomic(path, assignment)
    ident.update(design=digest(path), audit=digest(out / "audit.json"))
    saved = out / "experiment.json"
    if saved.exists() and read(saved) != ident:
        raise ValueError("Training snapshot changed")
    for name, value in (("plan.json", plan), ("experiment.json", ident)):
        dest = out / name
        if dest.exists() and read(dest) != value:
            raise ValueError(f"Changed {name}")
        if not dest.exists():
            atomic(dest, value)
    environment = runtime()
    dest = out / "environment.json"
    if not dest.exists():
        atomic(dest, {"runtime": environment, "collection": manifest["meta"]})
    elif read(dest)["runtime"] != environment:
        record = read(dest)
        if environment not in record.setdefault("subsequent_environments", []):
            record["subsequent_environments"].append(environment)
            atomic(dest, record)
