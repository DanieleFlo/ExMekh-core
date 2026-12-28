#!/usr/bin/env python3
"""Summarize causal MTP prefix traces without treating unverified drafts as rejects."""

import argparse
import collections
import json
import math
from pathlib import Path
import statistics


def trials(lines):
    request = -1
    for line in lines:
        if " prompt start" in line:
            request += 1
        if not line.startswith("ds4: MTP prefix "):
            continue
        row = dict(request=request)
        for field in line.split()[3:]:
            name, value = field.split("=")
            if "," in value:
                row[name] = list(map(float, value.split(",")))
            elif value.isdecimal():
                row[name] = int(value)
            else:
                row[name] = float(value)
        if not (0 <= row["k"] <= row["cap"] <= 2 and
                1 <= row["confirmed"] <= row["k"] + 1 and
                0 <= row["age"] <= 32 and row["ms"] > 0):
            raise ValueError(f"invalid trial {row}")
        if row.get("shadow", -1) != -1 and (row["tool"] or row["k"] or row["shadow"] not in (0, 1)):
            raise ValueError("invalid shadow label")
        if row["k"] < 2 and row["chain_ms"]:
            raise ValueError("unnecessary recursive draft")
        if row["tool"] and row["cap"] != 1:
            raise ValueError("constrained callback exceeded one draft")
        yield row


def distribution(values):
    data = sorted(values)
    if not data:
        return None
    return dict(n=len(data), mean=statistics.fmean(data), p50=statistics.median(data),
                p95=data[math.ceil(0.95 * len(data)) - 1])


def reliability(rows, index):
    # Confirmed includes the mandatory root. A second draft is labelled
    # only if the first draft was actually verified and accepted.
    observed = [(t["q"][index], int(t["confirmed"] > index + 1))
                for t in rows if t["k"] > index and t["confirmed"] > index]
    if index == 0:
        observed.extend((t["q"][0], int(t["shadow"])) for t in rows
                        if t["k"] == 0 and t.get("shadow", -1) in (0, 1))
    if not observed:
        return None
    buckets = collections.defaultdict(list)
    for p, label in observed:
        if not 0 <= p <= 1:
            raise ValueError("invalid probability")
        buckets[min(9, int(10 * p))].append((p, label))
    bins = []
    for key, items in sorted(buckets.items()):
        predictions, labels = zip(*items)
        bins.append(dict(lower=key / 10, n=len(items), predicted=statistics.fmean(predictions),
                         accepted=statistics.fmean(labels)))
    return dict(n=len(observed), accepted=sum(y for _, y in observed),
                brier=statistics.fmean((p-y)**2 for p, y in observed), bins=bins)


def choose(row, margin=0.0, global_search=False):
    """Compare prefixes using information logged before verification."""
    cost = row["cost"]
    expected, survival, best = 1.0, 1.0, 0
    best_ms = cost[0]
    for k in range(1, row["cap"] + 1):
        survival *= row["q"][k-1]
        expected += survival
        candidate = cost[k] / expected
        if candidate * (1 + margin) < best_ms:
            best, best_ms = k, candidate
        elif not global_search:
            break
    return best


def replay(rows):
    # Do not impute labels. Restrict every challenger to the same set of
    # fully observed prefixes. This cohort is selected by the logger.
    full = [t for t in rows if t["k"] == t["cap"] and min(t["cost"][:t["cap"]+1]) > 0]
    if not full:
        return None
    result = {}
    for mode in ("global", "0", "0.01", "0.02", "0.03", "0.05", "0.1"):
        choices = [choose(t, 0 if mode == "global" else float(mode), mode == "global")
                   for t in full]
        confirmed = sum(min(t["confirmed"], k+1) for t, k in zip(full, choices))
        predicted_ms = sum(t["cost"][k] for t, k in zip(full, choices))
        result[mode] = dict(widths=dict(collections.Counter(choices)),
                            estimated_ms_per_confirmed=predicted_ms / confirmed)
    return dict(n=len(full), selected_cohort=True, estimated_only=result)


def summarize(rows):
    if not rows:
        raise ValueError("no MTP prefix decisions in input")
    widths = {}
    for k in range(3):
        part = [r for r in rows if r["k"] == k]
        if part:
            widths[k] = dict(n=len(part), confirmed=sum(t["confirmed"] for t in part),
                             predicted_copy=sum(sum(t["copy"][:k+1]) for t in part),
                             predicted_file=sum(sum(t["file"][:k+1]) for t in part),
                             observed_h2d=sum(t["h2d"] for t in part),
                             observed_file=sum(t["read"] for t in part),
                             cycle_ms=distribution(t["ms"] for t in part))
    return dict(cycles=len(rows), probes=sum(r["probe"] for r in rows), widths=widths,
                choice_ms=distribution(r["choice_ms"] for r in rows),
                chain_ms=distribution(r["chain_ms"] for r in rows if r["k"] == 2),
                ms_per_confirmed=sum(r["ms"] for r in rows) / sum(r["confirmed"] for r in rows),
                draft1=reliability(rows, 0), draft2=reliability(rows, 1),
                replay=replay(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    output = {}
    for path in args.logs:
        rows = list(trials(path.read_text(errors="replace").splitlines()))
        by_request = collections.defaultdict(list)
        for t in rows:
            by_request[t["request"]].append(t)
        output[str(path)] = dict(total=summarize(rows),
                                 requests={k: summarize(v) for k, v in by_request.items()})
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
