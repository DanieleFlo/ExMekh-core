"""Protocol tests with no GPU, real study replay and a miniature final evaluation."""

import csv
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from test_routing120 import fixture, tiny

from routing120 import dual, run
from routing120.data import Corpus
from routing120.train import atomic, digest, fit, read


class DualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "results"
        self.p = tiny()
        self.m = fixture(self.root)
        self.data = Corpus(self.root, self.m, 0, 35, "cpu", 96)
        self.active = [run.config(self.p, arch, "S") for arch in ("linear", "gru", "direct")]

    def test_recipe_per_family_and_tie(self):
        def pair(arch, size, a, b):
            return [
                {
                    "config": {"arch": arch, "size": size},
                    "mean": value,
                    "parameters": 100,
                    "source": name,
                }
                for name, value in (("A", a), ("B", b))
            ]

        rows, chosen = dual.choose(
            [
                pair("gru", "M", 0.5, 0.51),
                pair("gru", "L", 0.6, 0.59),
                pair("ssd", "M", 0.48, 0.55),
                pair("linear", "L", 0.49, 0.49),
            ],
            3,
        )
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            [(x["config"]["arch"], x["source"]) for x in chosen],
            [("gru", "A"), ("ssd", "B"), ("linear", "A")],
        )

    def test_suggestions_and_replay(self):
        settings = {**self.p["search"], **read(dual.B_PLAN)}
        plan = dict(self.p, search=settings)
        self.assertEqual((settings["trials"], settings["epochs"], settings["warmup"]), (12, 40, 16))
        active = [self.active[1]]
        records = []

        def synthetic(data, c, target, folder, pruner=None):
            records.append((folder.name, c))
            hist = []
            j = int(folder.name.rsplit("-", 1)[-1])
            score = 0.6 if j < 4 else 0.4
            for epoch in range(1, target + 1):
                hist.append(
                    {
                        "epoch": epoch,
                        "score": score,
                        "seconds": 0,
                        "panel": {"classic": {"score": 0.3}},
                    }
                )
                if pruner and pruner(epoch, score):
                    break
            result = {
                "config": c,
                "folder": str(folder),
                "history": hist,
                "best": score,
                "origins": 132,
                "parameters": 100,
            }
            atomic(folder / "metrics.json", result)
            return result

        with patch("routing120.plots.compare"):

            def execute():
                with self.assertRaisesRegex(ValueError, "Insufficient independent"):
                    run.search(self.data, plan, self.out, active, synthetic)

            execute()
            trials = [c for name, c in records if "trial" in name]
            self.assertEqual(len(trials), 12)
            self.assertEqual({c["lr"] for c in trials}, set(settings["space"]["lr"]))
            self.assertEqual({c["batch"] for c in trials}, {512, 1024, 2048})
            for trial, anchor in zip(trials[:4], settings["fixed"], strict=True):
                for key, val in anchor.items():
                    self.assertEqual(trial[key], val)
            family = self.out / "gru-S"
            self.assertEqual(len(read(family / "B-trial-04" / "metrics.json")["history"]), 16)
            self.assertTrue(read(family / "B-trial-04" / "trial.json")["pruned"])
            first = read(family / "winner.json")
            (family / "winner.json").unlink()
            records.clear()
            execute()
            self.assertEqual(first, read(family / "winner.json"))
            self.assertEqual([x for x in records if x[0] == "B-trial-04"], [])

    def test_two_pass_resume(self):
        # One real CPU trial per finalist per search, with a different batch for B.
        atomic(self.out / "screen" / "round-3.json", [{"config": c} for c in self.active])

        def train(data, c, target, folder, pruner=None):
            return fit(data, c, target, folder, self.root, {}, 16, pruner)

        second = {
            **self.p["search"],
            "space": {"batch": [128], "lr": [0.00003]},
            "epochs": 2,
            "warmup": 1,
        }

        def full():
            run.experiment(
                "full", self.p, self.m, self.root, self.out, self.root, "cpu", {}, second
            )

        with patch("routing120.plots.compare"), patch("routing120.plots.detailed"):
            with self.assertRaises(FileNotFoundError):
                full()
            self.assertFalse((self.out / "search_b").exists())
            run.search(self.data, self.p, self.out / "search", self.active, train)
            a = dual.fingerprint(self.out / "search", self.active)
            full()
            self.assertEqual(a, dual.fingerprint(self.out / "search", self.active))
            joined = self.out / "comparison"
            selected = read(joined / "selected.json")
            rank = read(self.out / "final" / "ranking.json")
            self.assertEqual(len(rank), 3)
            for row in rank:
                expected = next(r for r in selected if r["config"]["arch"] == row["config"]["arch"])
                self.assertEqual(row["search_source"], expected["source"])
                self.assertEqual(row["config"]["batch"], 128 if expected["source"] == "B" else 64)
                self.assertEqual(
                    expected["mean"], statistics.mean(t["score"] for t in expected["replicas"])
                )
            with (joined / "comparison.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            self.assertEqual(sum(r["winner"] == "True" for r in rows), 3)
            initial = digest(joined / "selected.json")
            with patch.object(run, "fit", side_effect=AssertionError("retrained")):
                full()
            self.assertEqual(initial, digest(joined / "selected.json"))
            atomic(self.out / "search_b" / "selected.json", [])
            with self.assertRaisesRegex(ValueError, "Changed protocol"):
                full()
