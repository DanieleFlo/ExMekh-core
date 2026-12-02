from __future__ import annotations

import pytest

from benchmarks.history_compaction_report import pair_runs


def test_pairs_match_by_sample_and_preserve_baseline_order():
    first = {"id": "sample", "sample": 1, "input_fingerprint": "first"}
    second = {"id": "sample", "sample": 2, "input_fingerprint": "second"}

    assert pair_runs([first, second], [second, first]) == [
        {"id": "sample", "baseline": first, "candidate": first},
        {"id": "sample", "baseline": second, "candidate": second},
    ]


def test_pairs_reject_mismatched_fingerprints():
    original = {"id": "sample", "sample": 1, "input_fingerprint": "before"}
    updated = {**original, "input_fingerprint": "after"}

    with pytest.raises(ValueError, match="Different input fingerprints"):
        pair_runs([original], [updated])


@pytest.mark.parametrize("side", ["baseline", "candidate"])
def test_pairs_reject_duplicate_samples(side):
    row = {"id": "sample", "sample": 1}
    baseline = [row, row] if side == "baseline" else [row]
    candidate = [row, row] if side == "candidate" else [row]

    with pytest.raises(ValueError, match="duplicate sample"):
        pair_runs(baseline, candidate)
