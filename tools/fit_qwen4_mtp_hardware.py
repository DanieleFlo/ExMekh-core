#!/usr/bin/env python3
"""Train Q4FIT2 on the same aligned observations used by Q4FIT1."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fit_qwen4_mtp_prefix import acceptance, examples, fit, latency, parse_log, sigmoid


def ordinary(r, k):
    return [1, r["tool"], r["copy"][k]/1e9, r["file"][k]/1e9,
            r["overlap"][k]/320, r["age"]/32, r["prob"]]


def choice(r, weights, margin):
    """Cold decision before online feedback. Compare to the same committed rows."""
    prev = min(latency(r, 0) @ weights[2], ordinary(r, 0) @ weights[5])
    survival = 1.
    for i in range(int(r["cap"])):
        cost = latency(r, i+1) @ weights[3+i]
        saving = ordinary(r, i+1) @ weights[6+i]
        if min(prev, cost, saving) <= 0:
            return i
        p = sigmoid(acceptance(r, i) @ weights[i])
        if survival*p*saving <= (1+margin)*cost-prev:
            return i
        survival *= p
        prev = (1+margin)*cost
    return int(r["cap"])


def train(directory, reserved):
    names = ("A", "collect0", "collect1", "collect2")
    records = [json.loads((directory / n / "record.json").read_text()) for n in names]
    if len({r["signature"] for r in records}) != 1 or not all(r["task"]["success"] for r in records):
        raise ValueError("The four runs must produce the same successful generation")
    target, *arms = [parse_log(directory / n / "server.log", i == 0) for i, n in enumerate(names)]
    by_position = {(q, p): r["ms"] for (q, p, _), r in target.items()}

    heads = examples(arms, target, reserved)
    for k in (1, 2):
        pairs = {}
        for data in arms[k:]:
            for key, r in data.items():
                q, p, _ = key
                if key in target and r["confirmed"] > k and (q, p+k) in by_position:
                    pairs.setdefault(key, (q in reserved, ordinary(r, k), by_position[q, p+k]))
        heads.append(list(pairs.values()))

    weights, metrics = [], []
    for i, head in enumerate(heads):
        x, y = zip(*[(x, y) for held_out, x, y in head if not held_out])
        # Acceptance uses the minimal set that won the prior held-out
        # comparison. Expert forecasts enter the latency models.
        keep = [0, 1, 2, 3, 8] if i < 2 else list(range(7))
        w = np.zeros(9 if i < 2 else 7)
        w[keep] = fit(np.asarray(x)[:, keep], y, i < 2, 4 if i < 2 else 16)
        weights.append(w)
        valid = [(a, b) for held_out, a, b in head if held_out]
        xx, yy = map(np.array, zip(*valid))
        score = np.mean((sigmoid(xx @ w)-yy)**2) if i < 2 else np.mean(abs(xx @ w-yy))
        metrics.append(dict(train=len(y), valid=len(yy), error=float(score)))

    reference = []
    for k, arm in enumerate(arms):
        selected = [r for key, r in arm.items() if key[0] not in reserved and r["k"] == k]
        reference.append([sum(r[kind] for r in selected)/sum(sum(r[feature][:k+1]) for r in selected)
                          for kind, feature in [("h2d", "copy"), ("read", "file")]])

    # Report time gained on the exact accepted spans, independently of width.
    points = [key for key in sorted(set(target).intersection(*arms))
              if key[0] in reserved and arms[1][key]["cap"] == 2 and arms[2][key]["k"] == 2
              and len({arm[key]["draft"] for arm in arms}) == 1
              and all((key[0], key[1]+i) in by_position for i in range(3))]
    if len(points) < 10:
        raise ValueError("Insufficient matched validation steps")
    grid = []
    for margin in (0., .01, .02, .03, .05, .075, .10, .15, .20):
        counts = [0, 0, 0]
        gains = []
        for key in points:
            k = choice(arms[1][key], weights, margin)
            r = arms[k][key]
            counts[k] += 1
            q, p, _ = key
            baseline = sum(by_position[q, p+j] for j in range(int(r["confirmed"])))
            gains.append(baseline-r["ms"])
        grid.append(dict(margin=margin, choices=counts, gain_ms=sum(gains),
                         losses=sum(x < 0 for x in gains)))
    best = max(grid, key=lambda x: (x["gain_ms"], x["margin"]))
    lines = [*weights, *reference]
    profile = f'Q4FIT2 {best["margin"]:.17g}\n' + "".join(
        " ".join(f"{n:.17g}" for n in w)+"\n" for w in lines)
    report = dict(sha256=hashlib.sha256(profile.encode()).hexdigest(), chosen=best,
                  examples=metrics, hardware_reference_ratio=reference, grid=grid,
                  calibration=sorted(reserved))
    return profile, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--calibration", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile, report = train(args.directory, set(args.calibration))
    args.output.write_text(profile)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
