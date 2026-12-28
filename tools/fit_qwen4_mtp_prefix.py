#!/usr/bin/env python3
"""Fit Q4FIT1 from matched, greedy HTTP sessions produced with Mamba SSD.

Input layout: A, collect0, collect1, collect2 subdirectories, each holding
server.log and record.json. Calibration request numbers are zero based. Keep
the final HTTP test completely out of this directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def parse_log(path, target=False):
    request = -1
    marker = "MTP target " if target else "MTP prefix "
    rows = {}
    for line in path.read_text(errors="replace").splitlines():
        if " prompt start" in line:
            request += 1
        if marker not in line:
            continue
        r = {}
        for key, value in re.findall(r"(\w+)=([^\s]+)", line.split(marker, 1)[1]):
            r[key] = list(map(float, value.split(","))) if "," in value else float(value)
        key = request, int(r["pos"]), int(r["token"])
        if request < 0 or key in rows or not np.isfinite(r["ms"]) or r["ms"] <= 0:
            raise ValueError(f"Bad trace for {key} in {path}")
        rows[key] = r
    if not rows:
        raise ValueError(f"No {marker}rows in {path}")
    return rows


def acceptance(r, i):
    # i=1 uses first-draft signals too. Its own logits do not yet exist.
    return [1, r["prob"], min(10, r["gap"])/10, r["tool"], r["age"]/32,
            r["overlap"][i+1]/320, r["copy"][i+1]/1e9, r["file"][i+1]/1e9, r["recent"][i]]


def latency(r, k):
    return [1, r["tool"], sum(r["copy"][:k+1])/1e9, sum(r["file"][:k+1])/1e9,
            r["overlap"][k]/320, r["age"]/32, r["prob"]]


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z, -12, 12)))


def fit(x, y, binary, penalty):
    """Standardize on train, regularize slopes only, then export raw coefficients."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(y) < 10 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Insufficient or non-finite examples")
    mean = x.mean(axis=0)
    mean[0] = 0
    scale = x.std(axis=0)
    scale[scale < 1e-5] = 1
    x = (x - mean)/scale
    reg = np.eye(x.shape[1])*penalty
    reg[0, 0] = 0
    if binary:
        if np.unique(y).size != 2:
            raise ValueError("Both classes required")
        w = np.zeros(x.shape[1])
        for _ in range(40):
            p = sigmoid(x @ w)
            hessian = (x.T * (p*(1-p))) @ x + reg
            delta = np.linalg.solve(hessian, x.T @ (p-y) + reg @ w)
            w -= delta
            if np.linalg.norm(delta) < 1e-8:
                break
    else:
        w = np.linalg.solve(x.T @ x + reg, x.T @ y)
    w /= scale
    w[0] -= mean @ w
    if not np.isfinite(w).all() or abs(w).max() > 1e6:
        raise ValueError("Unstable profile")
    return w


def decide(r, models, margin):
    """CPU mirror of q4_prefix_fitted. Equal expected cost always stops."""
    times = [latency(r, k) @ models[2+k] for k in range(int(r["cap"])+1)]
    reference = latency(r, 0) @ models[5]
    prev = min(reference, times[0])
    survival = n = 1.
    for i, t in enumerate(times[1:]):
        if min(prev, t) <= 0:
            return i
        q = sigmoid(acceptance(r, i) @ models[i])
        if q <= ((1+margin)*t-prev)*n/(prev*survival):
            return i
        survival *= q
        n += survival
        prev = t
    return len(times)-1


def examples(arms, target, calibration):
    """Yield one training label per distinct observed decision for each head."""
    heads = [[] for _ in range(6)]
    for key in sorted(target):
        rows = [arm.get(key) for arm in arms]
        # collect1 supplies the canonical state if available. Avoid counting
        # the same target or first draft twice across independent processes.
        state = rows[1] or rows[2] or rows[0]
        if state is None:
            continue
        split = key[0] in calibration
        heads[5].append((split, latency(state, 0), target[key]["ms"]))
        for k, r in enumerate(rows):
            if r is None or r["k"] != k:
                continue
            if not 1 <= r["confirmed"] <= k+1 or not 0 < r["prob"] <= 1:
                raise ValueError(f"Bad controller row {key}")
            heads[2+k].append((split, latency(r, k), r["ms"]))
        first = rows[1] or rows[2]
        if first:
            heads[0].append((split, acceptance(first, 0), int(first["confirmed"] >= 2)))
        second = rows[2]
        if second and second["k"] == 2 and second["confirmed"] >= 2:
            heads[1].append((split, acceptance(second, 1), int(second["confirmed"] == 3)))
    return heads


def train(heads):
    models, metrics = [], []
    for i, rows in enumerate(heads):
        binary = i < 2
        train_x, train_y = zip(*[(x, y) for split, x, y in rows if not split])
        valid = [(x, y) for split, x, y in rows if split]
        w = fit(train_x, train_y, binary, 4 if binary else 16)
        models.append(w)
        m = dict(train=len(train_y), validation=len(valid), train_mean=np.mean(train_y))
        if valid:
            x, y = map(np.array, zip(*valid))
            m["validation_mean"] = y.mean()
            if binary:
                m["brier"] = np.mean((sigmoid(x @ w)-y)**2)
                m["constant_brier"] = np.mean((m["train_mean"]-y)**2)
                # Same labels, regularization and split, omit forecast features.
                keep = [0, 1, 2, 3, 8]
                reduced = fit(np.array(train_x)[:, keep], train_y, True, 4)
                m["without_forecast_brier"] = np.mean((sigmoid(x[:, keep] @ reduced)-y)**2)
            else:
                m["mae_ms"] = np.mean(abs(x @ w-y))
                m["constant_mae_ms"] = np.mean(abs(m["train_mean"]-y))
        metrics.append(m)
    return models, metrics


def calibrate(arms, target, calibration, models):
    # Require common support, including the same first proposed ID. This is
    # a one-cycle replay, not an estimate of the full adaptive trajectory.
    shared = set(target).intersection(*arms)
    keys = sorted(key for key in shared if key[0] in calibration
                  and arms[2][key]["k"] == 2 and arms[1][key]["cap"] == 2
                  and len({arm[key]["draft"] for arm in arms}) == 1)
    if len(keys) < 10:
        raise ValueError(f"Only {len(keys)} matched calibration decisions")
    results = []
    for margin in (0., .01, .02, .03, .05, .075, .1, .15, .20):
        counts = [0, 0, 0]
        ms = tokens = 0
        for key in keys:
            k = decide(arms[1][key], models, margin)
            r = arms[k][key]
            counts[k] += 1
            ms += r["ms"]
            tokens += int(r["confirmed"])
        results.append(dict(margin=margin, choices=counts, ms_per_token=ms/tokens))
    best = min(results, key=lambda x: (x["ms_per_token"], -x["margin"]))
    return best["margin"], results, np.mean([target[k]["ms"] for k in keys])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--calibration", required=True, type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.directory / name for name in ("A", "collect0", "collect1", "collect2")]
    records = [json.loads((d/"record.json").read_text()) for d in paths]
    if len({r["signature"] for r in records}) != 1 or not all(r["task"]["success"] for r in records):
        raise ValueError("Different generations or incomplete tasks")
    calibration = set(args.calibration)
    target, *arms = [parse_log(d/"server.log", i == 0) for i, d in enumerate(paths)]
    if not calibration <= {key[0] for key in target}:
        raise ValueError("Missing validation request")
    models, metrics = train(examples(arms, target, calibration))
    margin, grid, reference = calibrate(arms, target, calibration, models)
    content = f"Q4FIT1 {margin:.17g}\n" + "".join(
        " ".join(f"{n:.17g}" for n in w)+"\n" for w in models)
    args.output.write_text(content)
    print(json.dumps(dict(profile_sha256=hashlib.sha256(content.encode()).hexdigest(),
                          calibration=sorted(calibration), heads=metrics, margin=margin,
                          target_ms=reference, grid=grid, signature=records[0]["signature"],
                          target_rows=len(target), rows=[len(a) for a in arms],
                          matched=[len(set(a).intersection(target)) for a in arms]), indent=2))


if __name__ == "__main__":
    main()
