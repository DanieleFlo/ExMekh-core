#!/usr/bin/env python3
"""Fit nonnegative service costs and compare MTP stopping rules on separate logs.

Times of unchosen widths are never observable here. Replay is descriptive
and restricted to cycles where every candidate prefix has a known outcome.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import statistics

from qwen4_mtp_prefix_report import choose, trials

MARGINS = (0, 0.01, 0.02, 0.03, 0.05, 0.1)


def features(row, k):
    return [1.0, sum(row["copy"][:k+1]) / 1e6, sum(row["file"][:k+1]) / 1e6]


def fit(rows):
    """Nonnegative ridge regression with fixed, small dimensionality.

    The intercept covers work not proportional to weights. The two slopes
    are effective wall milliseconds per predicted MB, not device bandwidth.
    """
    pairs = [(features(t, t["k"]), t["ms"]) for t in rows]
    mean = statistics.fmean(y for x, y in pairs)
    # Weak shrinkage toward the training mean with sparse or collinear inputs.
    center = [statistics.fmean(x[j] for x, _ in pairs) for j in range(3)]
    scale = [sum((x[j] - center[j])**2 for x, _ in pairs) for j in range(3)]
    # Enumerate the faces of the nonnegative orthant. The positive
    # diagonal penalty also makes correlated byte counts well conditioned.
    penalty = [0.0, 0.1 * scale[1], 0.1 * scale[2]]
    best_loss, coef = float("inf"), None
    for mask in range(1, 8):
        active = [j for j in range(3) if mask & (1 << j)]
        matrix = [[sum(x[j]*x[k] for x, _ in pairs) + (penalty[j] if j == k else 0)
                   for k in active] + [sum(x[j]*y for x, y in pairs)] for j in active]
        for j in range(len(active)):
            pivot = max(range(j, len(matrix)), key=lambda k: abs(matrix[k][j]))
            matrix[j], matrix[pivot] = matrix[pivot], matrix[j]
            if abs(matrix[j][j]) < 1e-10:
                break
            matrix[j] = [v / matrix[j][j] for v in matrix[j]]
            for k, row in enumerate(matrix):
                if k != j:
                    matrix[k] = [x - row[j]*y for x, y in zip(row, matrix[j])]
        else:
            candidate = [0.0] * 3
            for j, index in enumerate(active):
                candidate[index] = matrix[j][-1]
            if min(candidate) < 0:
                continue
            loss = sum((sum(a*b for a, b in zip(x, candidate)) - y)**2 for x, y in pairs)
            loss += sum(p*c*c for p, c in zip(penalty, candidate))
            if loss < best_loss:
                best_loss, coef = loss, candidate
    return dict(n=len(pairs), mean=mean, coef=coef)


def model_key(row, k):
    return ("tool" if row["tool"] else "free") + f"-{k}"


def train(rows):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[model_key(row, row["k"])].append(row)
    return {key: fit(group) for key, group in groups.items()}


def evaluate(models, rows):
    prepared = []
    errors = collections.defaultdict(list)
    for row in rows:
        costs = []
        for k in range(row["cap"] + 1):
            model = models.get(model_key(row, k))
            if model is None:
                break
            ms = sum(a*b for a, b in zip(model["coef"], features(row, k)))
            costs.append(ms)
            if k == row["k"]:
                errors[model_key(row, k)].append((abs(ms-row["ms"]), abs(model["mean"]-row["ms"])))
        if len(costs) == row["cap"] + 1 and min(costs) > 0 and row["k"] == row["cap"]:
            prepared.append(dict(row, cost=costs))
    mae = {key: dict(n=len(items), model_ms=statistics.fmean(a for a, b in items),
                     mean_ms=statistics.fmean(b for a, b in items)) for key, items in errors.items()}
    return prepared, mae


def score(rows, margin, *, global_search=False):
    if not rows:
        return None
    ks = [choose(t, margin, global_search) for t in rows]
    ms = sum(t["cost"][k] for t, k in zip(rows, ks))
    n = sum(min(t["confirmed"], k+1) for t, k in zip(rows, ks))
    return dict(n=len(rows), widths=dict(collections.Counter(ks)), estimated_ms_per_token=ms/n)


def calibrate(training, validation):
    models = train(training)
    development, _ = evaluate(models, training)
    heldout, errors = evaluate(models, validation)
    result = dict(models=models, validation_mae=errors, replay={})
    for tool, label in ((0, "free"), (1, "tool")):
        fit_rows = [r for r in development if r["tool"] == tool]
        test_rows = [r for r in heldout if r["tool"] == tool]
        if not fit_rows:
            continue
        sweep = {margin: score(fit_rows, margin) for margin in MARGINS}
        selected = min(sweep, key=lambda x: sweep[x]["estimated_ms_per_token"])
        result["replay"][label] = dict(
            train_sweep=sweep, train_margin=selected,
            validation=score(test_rows, selected), zero_margin=score(test_rows, 0),
            global_prefix=score(test_rows, 0, global_search=True),
            selection_bias=True, measured_speedup=False)
    return result


def load(paths, seen):
    result = []
    for path in paths:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            raise ValueError(f"duplicate trace {path}")
        seen.add(digest)
        rows = list(trials(data.decode(errors="replace").splitlines()))
        if not rows:
            raise ValueError(f"no prefix trials in {path}")
        result.extend(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, type=Path)
    parser.add_argument("--validation", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    seen = set()
    result = calibrate(load(args.train, seen), load(args.validation, seen))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
