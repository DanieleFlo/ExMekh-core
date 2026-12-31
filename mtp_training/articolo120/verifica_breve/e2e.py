from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from routing120 import run as r
from routing120.train import atomic, fit, read
from test_routing120 import fixture, tiny

import breve120 as m

torch.set_num_threads(2)
torch.backends.mha.set_fastpath_enabled(False)
with TemporaryDirectory() as d:
    p = Path(d)
    out = p / "out"
    manifest = fixture(p)
    plan = tiny()
    active = [r.config(plan, k, "L") for k in ["seq2seq", "ssd", "ssd_attn"]]
    spec = read(m.SPEC)
    spec["epochs"] = 1
    for v in spec["variants"]:
        v["batch"] //= 16
    data = r.Corpus(p, manifest, 0, 35, "cpu", 96)

    def train(c, folder, source, callback):
        return fit(data, c, 1, folder, p, {}, 16, callback)

    atomic(out / "breve.json", spec)
    ref = m.candidate(active[0], spec, spec["variants"][0], 35)
    train(ref, out / "search" / spec["reuse"], "A", None)
    with patch("routing120.plots.compare"), patch("routing120.plots.detailed"):
        selected = m.search(out, active, spec, plan, train, lambda: 0)
        assert len(selected) == 3 and read(out / "comparison/budget.json")["matched_seeds"] == [
            35,
            137,
        ]

        def final_fit(data, c, target, folder):
            return fit(data, c, target, folder, p, {}, 16)

        r.final(data, plan, out / "final", selected, final_fit, p)
        assert (out / "final/finished.json").exists()
        from routing120.evidence import verify

        verify(out)
        assert len(list(out.rglob("metrics.json"))) == 18
        print("18 CPU runs, phase 3 and evidence OK")
