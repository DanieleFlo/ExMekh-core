import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from raccolta5m import DATA
from routing120 import run as r
from routing120.train import atomic, read

import breve120 as m

out = r.OUTPUT


def test(limit):
    with tempfile.TemporaryDirectory() as d:
        temp = Path(d)
        for mask in [
            "*.json",
            "screen/round-60.json",
            "search/seq2seq-L/trial-*/metrics.json",
            "search/seq2seq-L/trial-00/run.json",
        ]:
            for p in out.glob(mask):
                if p.name == "breve.json":
                    continue
                q = temp / p.relative_to(out)
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, q)
                if p.name == "metrics.json":
                    row = read(q)
                    assert row["folder"] == str(p.parent)
                    atomic(q, dict(row, folder=str(q.parent)))
        plan, _manifest, spec, active, a, b = m.setup(temp, DATA / "manifest.json")
        assert a == read(temp / "search/seq2seq-L/trial-00/run.json")["identity"]
        assert b == read(temp / "dual.json")["identity"]
        ctr = []
        now = datetime.fromisoformat(spec["deadline"]).timestamp()

        def clock():
            return now + 1 if len(ctr) >= limit else now - 1

        def sim(c, folder, source, callback):
            ctr.append(folder.name)
            ref = read(temp / "search/seq2seq-L/trial-00/metrics.json")
            score = 0.518 if c["batch"] == 2048 else 0.501
            for x in ref["history"]:
                x["score"] = score
            ref.update(config=c, best=score, best_epoch=1, folder=str(folder))
            atomic(folder / "metrics.json", ref)
            return ref

        with patch("routing120.plots.compare"):
            sel = m.search(temp, active, spec, plan, sim, clock)
            budget = read(temp / "comparison/budget.json")
            assert len(sel) == 3 and len(ctr) == min(limit, 14), ctr
            assert len(budget["matched_seeds"]) == (2 if limit >= 14 else 1 if limit >= 5 else 0)
            if limit >= 8:
                assert all(w["config"]["batch"] == 2048 for w in sel)
            m.setup(temp, DATA / "manifest.json")
            assert m.search(temp, active, spec, plan, sim, clock) == sel
            assert len(ctr) == min(limit, 14)
            assert not (temp / "final").exists()
            print("ok", limit, ctr, budget["matched_seeds"])


for n in (14, 11, 5, 0):
    test(n)
