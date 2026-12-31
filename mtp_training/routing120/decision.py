"""Prespecified paired comparisons, resampling whole responses rather than tokens."""

from pathlib import Path

import numpy as np

from .metrics import BANDS
from .train import atomic, digest, read


def score(hits, den):
    # Sum over the three K first. The official metric then averages within
    # each horizon band, then across bands, regardless of available counts.
    if np.any(den <= 0):
        raise ValueError("Missing horizon")
    r = hits / (3 * den)
    return np.mean([r[..., a - 1 : b].mean(axis=-1) for a, b in BANDS], axis=0)


def compare_rows(left, right, excluded, seed, draws=2000):
    a, b = (r["by_response"] for r in (left, right))
    den = np.asarray(a["den"], dtype=np.float64)
    if not np.array_equal(den, b["den"]):
        raise ValueError("Unpaired predictions")
    diff = np.asarray(a["hits"], dtype=np.float64) - b["hits"]
    n = len(den)
    delta = score(diff.sum(0), den.sum(0))
    if abs(delta - (left["score"] - right["score"])) > 1e-10:
        raise ValueError("Mismatched paired score")
    keep = np.ones(n, dtype=bool)
    keep[list(excluded)] = False
    clean_den = den[keep].sum(0)
    clean = score(diff[keep].sum(0), clean_den) if clean_den.min() > 0 else None
    ci = None
    if n >= 2:
        rng = np.random.default_rng(seed)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(np.float64)
        totals = weights @ den
        good = totals.min(axis=1) > 0
        if good.all():
            ci = np.quantile(score(weights @ diff, totals), [0.025, 0.975]).tolist()
    return {
        "responses": n,
        "delta": delta,
        "interval95": ci,
        "excluded": int((~keep).sum()),
        "delta_without_near_duplicates": clean,
    }


def report(out, ranked, split, seed):
    audit = out.parent / "audit.json"
    excluded = set()
    if audit.exists():
        for entry in read(audit)["near"].values():
            excluded.update(entry["groups"].get(split, []))
    first, second = ranked[:2]
    winner = read(Path(first["folder"]) / (split + ".json"))
    runner = read(Path(second["folder"]) / (split + ".json"))
    return {
        "split": split,
        "ranking_sha256": digest(out / "ranking.json"),
        "winner": first["folder"],
        "sha256": first["sha256"],
        "runner": second["folder"],
        "draws": 2000,
        "seed": seed,
        "vs_classic": compare_rows(winner["net"], winner["classic"], excluded, seed),
        "vs_runner": compare_rows(winner["net"], runner["net"], excluded, seed),
    }


def freeze(out, ranked, seed):
    """Test may run only after the validation order and all checkpoints are locked."""
    decision = out / "decision.json"
    if (out / "test-report.json").exists() and not decision.exists():
        raise ValueError("Missing validation decision")
    for row in ranked:
        dest = Path(row["folder"])
        if (
            digest(dest / "best.pt") != row["sha256"]
            or digest(dest / "val.json") != row["val_sha256"]
        ):
            raise ValueError("Changed checkpoint or validation")
        if read(dest / "val.json")["net"]["score"] != row["score"]:
            raise ValueError("Wrong validation score")
    if decision.exists():
        if read(decision) != report(out, ranked, "val", seed):
            raise ValueError("Validation decision changed")
    else:
        atomic(decision, report(out, ranked, "val", seed))
