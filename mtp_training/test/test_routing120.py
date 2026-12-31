import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from classico import classic_top16
from routing120.data import Corpus, Slab, partition
from routing120.metrics import Totals, evaluate
from routing120.models import NAMES, Forecaster
from routing120.run import PLAN, config, experiment
from routing120.train import digest, fit, read


def fixture(tmp):
    shards = []
    rng = np.random.default_rng(77)
    for i, split in enumerate(("train", "val", "test")):
        path = tmp / f"{split}.m5"
        n = 132
        rows = n + 40
        with path.open("wb") as file:
            file.write(b"DS4BULK1" + struct.pack("<I", rows))
            np.arange(rows, dtype="<i4").tofile(file)
            ((np.arange(8) + rng.integers(0, 248, (rows, 40, 1))) % 256).astype("u1").tofile(file)
            np.full((rows, 40, 8), 1 / 8, "<f2").tofile(file)
            np.ones((n, 4), "<i4").tofile(file)
            rng.normal(size=(n, 4, 2048)).astype("<f2").tofile(file)
        shards.append(
            {
                "file": path.name,
                "split": split,
                "origins": n,
                "sha256": digest(path),
                "sequences": [
                    {
                        "used": n,
                        "rows": rows,
                        "id": i,
                        "hash": str(i),
                        "answer_hash": str(i),
                        "domain": "chat",
                    }
                ],
            }
        )
    return {"shards": shards, "origins": 3 * n}


def tiny():
    plan = read(PLAN)
    plan.update(
        sizes={"S": [32, 8, 1, 2], "M": [40, 8, 1, 2], "L": [48, 8, 1, 2]}, panel=96, micro=16
    )
    plan["screen"].update(rounds=[[1, 15], [2, 6], [3, 6]], batch=64)
    plan["search"].update(trials=1, epochs=1, seeds=[35, 137])
    plan["final"].update(epochs=1, count=3, batch=64)
    return plan


class TestRouting(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = fixture(self.root)
        self.data = Corpus(self.root, self.manifest, 0, 35, "cpu", 96)
        self.p = tiny()

    def test_partition(self):
        self.assertEqual(self.data.size, {"train": 132, "val": 132, "test": 132})
        self.manifest["shards"][2]["sequences"][0]["id"] = 0
        with self.assertRaises(ValueError):
            partition(self.manifest, 100, 35)

    def test_shapes_and_causality(self):
        slab, _, _ = next(self.data.batches("val", 4))
        h = torch.tensor([[1, 10, 120]] * 2)
        args, _, _, _, _ = slab.inputs(1, 2, False, depth=2, weighted=True)
        for arch in NAMES:
            net = Forecaster(config(self.p, arch, "S")).eval()
            x = net(args, h)
            self.assertEqual(x.shape, (2, 3, 40, 256))
            x.mean().backward()
            self.assertTrue(
                all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
            )
            tampered = {k: v.clone() if torch.is_tensor(v) else v for k, v in args.items()}
            tampered["g"][:, 2:] += 100
            tampered["g"][-1] += 100
            tampered["route"][-1] = 0
            torch.testing.assert_close(x[0], net(tampered, h)[0])
            self.assertTrue(torch.isfinite(x).all())
            torch.testing.assert_close(x[:, :1], net(args, h[:, :1], 1), rtol=1e-4, atol=1e-5)

    def test_boundary_and_reference(self):
        seq = self.data.load(0, "train")
        slab = Slab(seq * 2, "cpu")
        inputs, _, extent, age, _ = slab.inputs(131, 2, False)
        self.assertEqual(extent.tolist(), [40, 120])
        self.assertEqual(age.tolist(), [131, 0])
        self.assertEqual(inputs["counts"][1].sum().item(), 320)
        self.assertEqual(inputs["mm"][1].sum().item(), 1)
        empty = slab.inputs(132, 1, False, history=0, early=True)[0]
        self.assertEqual(empty["counts"].sum().item(), 0)
        self.assertFalse(empty["mm"].any())
        old = slab.inputs(0, 132, False, history=127)[0]
        ref = classic_top16(slab.routes[:132], old["counts"])
        torch.testing.assert_close(slab.classic128(32)[:132, :, :16].long(), ref)

    def test_classic_decay(self):
        from routing120.reference import ranking, score

        prior = self.data.prior()
        seq = self.data.load(0, "train")
        slab = Slab(seq * 2, "cpu")
        args = slab.inputs(131, 2, False)[0]

        def compute():
            return score(args["route"], args["index"], args["rm"], prior)

        expected = 16 * prior.clone()
        for i in range(132):
            dt = 131 - i
            expected.scatter_add_(
                1, slab.routes[i].long(), torch.full((40, 8), 2 ** (-dt / 64) + 2 * 2 ** (-dt / 4))
            )
        torch.testing.assert_close(compute()[0], expected)
        # Use the actual FP32 values for tie resolution, independent NumPy ranking.
        oracle = np.argsort(-compute()[0].numpy(), axis=-1, kind="stable")[:, :32]
        np.testing.assert_array_equal(ranking(args, prior, 32)[0].numpy(), oracle)
        before = compute().clone()
        args["route"][-1] = 0
        torch.testing.assert_close(compute()[0], before[0], rtol=0, atol=0)
        args["route"][0] = 1
        args["route"][-1] = slab.routes[172].long()
        torch.testing.assert_close(compute()[1], before[1])
        args["rm"].zero_()
        torch.testing.assert_close(compute()[0], 16 * prior)
        # 201 observations includes the current turn. Every ID contributes once per turn.
        r = torch.arange(8).expand(201, 40, 8)
        m = torch.ones(1, 201, dtype=torch.bool)
        val = score(r, torch.arange(201)[None], m, prior)
        total = sum(2 ** (-d / 64) + 2 * 2 ** (-d / 4) for d in range(201))
        torch.testing.assert_close(val[0, :, :8], 16 * prior[:, :8] + total)

    def test_resume_exact(self):
        # Isolate checkpoint state from parallel CPU reduction order.
        torch.set_num_threads(1)
        c = config(self.p, "hybrid", "S")
        a, b = self.root / "a", self.root / "b"
        fit(self.data, c, 1, a, self.root, {}, 16)
        resumed = fit(self.data, c, 3, a, self.root, {}, 16)
        direct = fit(self.data, c, 3, b, self.root, {}, 16)
        self.assertEqual(resumed["best"], direct["best"])
        self.assertEqual(len(resumed["history"]), 3)
        for key in ("loss", "loss_val", "classic_loss_val"):
            self.assertEqual(
                [x[key] for x in resumed["history"]], [x[key] for x in direct["history"]]
            )
        self.assertEqual(
            resumed["best_epoch"], max(resumed["history"], key=lambda x: x["score"])["epoch"]
        )
        for name in ("best.pt", "last.pt"):
            x, y = [torch.load(k / name, weights_only=True) for k in (a, b)]
            for key in x["model"]:
                torch.testing.assert_close(x["model"][key], y["model"][key], atol=0, rtol=0)
        self.assertEqual(x["scheduler"]["last_epoch"], 9)

    def test_panel_loss(self):
        from routing120.metrics import masked_nll

        # The second horizon has a different target and must be excluded.
        logp = torch.tensor([0.75, 0.25]).log().reshape(1, 1, 1, 2)
        y = torch.tensor([0, 1]).reshape(1, 2, 1, 1)
        self.assertAlmostEqual(
            masked_nll(logp, y, torch.tensor([[True, False]])).item(), -np.log(0.75)
        )

        class Uniform(torch.nn.Module):
            def forward(self, args, h, limit):
                return torch.zeros(*h.shape, 40, 256)

        def panel(micro):
            return evaluate(Uniform(), self.data, "val", [8, 16, 32], micro)

        a, b = panel(7), panel(16)
        for method in ("net", "classic"):
            self.assertAlmostEqual(a[method]["loss"], b[method]["loss"], places=5)
        self.assertAlmostEqual(a["net"]["loss"], np.log(256), places=5)
        self.assertTrue(np.isfinite(a["classic"]["loss"]))

    def test_known_recall(self):
        totals = Totals([8, 16, 32, 64, 90], "cpu")
        top = torch.arange(90).expand(1, 1, 40, 90)
        y = torch.tensor([0, 7, 8, 15, 31, 63, 89, 90]).expand(1, 120, 40, 8)
        h = torch.arange(1, 121)[None]
        extent = torch.tensor([120])
        totals.update(top, y, h, h > 0, torch.tensor([5]), torch.tensor([0]), extent)
        totals.window(top, y, extent, False)
        out = totals.finish()
        self.assertAlmostEqual(out["score"], (0.25 + 0.5 + 0.625) / 3)
        for k, r in zip(
            ("8", "16", "32", "64", "90"), (0.25, 0.5, 0.625, 0.75, 0.875), strict=False
        ):
            self.assertEqual(out[k]["h"], [r] * 120)
            self.assertEqual(out[k]["window"], [r] * 3)

    def test_panel_and_sealed_splits(self):
        from routing120.data import panel_indices

        p = {0: {0: 200, 1: 1000}, 1: {0: 400, 1: 600}}
        selection = panel_indices(p, 220, 35)
        self.assertEqual(selection, panel_indices(p, 220, 35))
        for i, js in p.items():
            for j, n in js.items():
                points = selection[i][j]
                self.assertEqual(len(set(points)), n // 10)
                self.assertTrue(all(0 <= x < n for x in points))

        def panel(micro):
            return [x for slab, idx, n in self.data.batches("val", micro, panel=True) for x in idx]

        self.assertEqual(panel(1), panel(17))
        self.assertEqual(len(set(panel(1))), 96)
        with self.assertRaises(ValueError):
            self.data.load(1, "train")
        self.assertEqual(self.data.checked, {1})
        self.data.prior()
        self.assertEqual(self.data.checked, {0, 1})

    def test_near_and_paired(self):
        from routing120.audit import overlaps
        from routing120.decision import compare_rows

        prompts = [
            {
                "split": s,
                "prompt": "uno due tre quattro cinque sei sette otto nove " + w,
                "group": 0,
            }
            for s, w in (("train", "ten"), ("val", "eleven"), ("test", "ten"))
        ]
        self.assertEqual(overlaps(prompts, "prompt")["groups"], {"test": [0]})

        def row(hits):
            den = np.array([3, 5, 12])[:, None] * np.ones((3, 120))
            nums = np.array(hits)[:, None] * np.ones((3, 120))
            return {"score": nums.sum() / den.sum() / 3, "by_response": {"hits": nums, "den": den}}

        result = compare_rows(row([3, 5, 12]), row([0, 5, 12]), [0], 35)
        self.assertAlmostEqual(result["delta"], 0.05)
        self.assertEqual(result["delta_without_near_duplicates"], 0)
        self.assertEqual(result["interval95"][0], 0)
        self.assertGreater(result["interval95"][1], 0.05)

    def test_tied_symmetric_scores(self):
        from routing120.reference import ordered_experts

        equal = torch.ones(3, 40, 256)
        equal[..., 255] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
        for k in (8, 16, 32, 64, 90, 120):
            self.assertEqual(ordered_experts(equal, k)[1, 12].tolist(), [255, *range(k - 1)])

    def test_validation_contract(self):
        from routing120.study import validate

        manifest = {
            "origins": 10000,
            "meta": {"format": "DS4BULK1", "horizon": 40, "steps": 4, "mode": "teacher-forced"},
            "shards": [],
        }
        for s, w in (("train", 80), ("val", 10), ("test", 10)):
            seqs = [
                {"domain": d, "used": w * p} for d, p in (("chat", 45), ("code", 35), ("math", 20))
            ]
            manifest["shards"].append({"file": s, "split": s, "sequences": seqs})
        validate(self.p, manifest)
        with self.assertRaisesRegex(ValueError, "confirmation seeds"):
            validate(dict(self.p, search={"seeds": [35, 35]}), manifest)
        manifest["shards"][0]["sequences"][0]["used"] -= 1
        with self.assertRaisesRegex(ValueError, "quota"):
            validate(self.p, manifest)

    def test_matched_horizons(self):
        from routing120.sampling import TILE, HorizonSampler

        def draw(micro):
            sampler = HorizonSampler(53, 50, 60, "cpu")
            values = []
            limits = torch.arange(40, 121).repeat(10)
            while sampler.position < len(limits):
                start = sampler.position
                n = min(micro, TILE - start % TILE)
                extent = limits[start : start + n]
                torch.rand(micro + 1)  # Model RNG consumption must not affect targets.
                h, cap = sampler.draw(extent)
                self.assertTrue(((h >= 1) & (h <= extent[:, None].clamp(max=cap))).all())
                self.assertTrue((h.diff(dim=1) > 0).all())
                values.append(h)
            self.assertEqual(int(sampler.counts.sum()), 4 * len(limits))
            return torch.cat(values)

        torch.testing.assert_close(draw(7), draw(128), rtol=0, atol=0)

    def test_mtp_intervention(self):
        from routing120.metrics import PROBES

        slab, _, _ = next(self.data.batches("val", 16))
        args = slab.inputs(50, 1, False, **PROBES["senza MTP"])[0]
        self.assertFalse(args["mm"].any())
        self.assertEqual(int(args["rm"].sum()), 51)
        both = slab.inputs(50, 1, False, **PROBES["senza MTP e storico"])[0]
        self.assertFalse(both["rm"].any() or both["mm"].any())
        for arch in NAMES:
            net = Forecaster(config(self.p, arch, "S")).eval()
            h = torch.tensor([[1, 4, 30]])
            first = net(args, h, 30)
            other = net(dict(args, g=torch.randn_like(args["g"])), h, 30)
            torch.testing.assert_close(first, other, rtol=0, atol=0)

    def test_experiment_identity(self):
        from routing120.study import design, persist
        from routing120.train import atomic

        out = self.root / "record"
        self.manifest["meta"] = {}
        atomic(out / "audit.json", {})
        persist(out, self.p, self.manifest, {"example": True})
        self.assertEqual(read(out / "design.json"), design(self.p, self.manifest))
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            persist(out, self.p, self.manifest, {"example": False})
        atomic(out / "design.json", {})
        with self.assertRaisesRegex(ValueError, "panel changed"):
            persist(out, self.p, self.manifest, {"example": True})

    def test_end_to_end(self):
        out = self.root / "results"
        for phase in ("grid", "full", "grid", "full"):
            experiment(phase, self.p, self.manifest, self.root, out, self.root, "cpu", {})
        self.assertEqual(
            [len(read(out / "screen" / f"round-{i}.json")) for i in (1, 2, 3)], [30, 15, 6]
        )
        rank = read(out / "final" / "ranking.json")
        self.assertEqual(len({r["config"]["arch"] for r in rank}), 3)
        for r in rank:
            row = read(Path(r["folder"]) / "test.json")
            for m in ("net", "classic", "lfu128"):
                self.assertEqual(row[m]["observations"][119], 52 * 320)
                values = [row[m][str(k)]["avg"] for k in (8, 16, 32, 64, 90, 120)]
                self.assertEqual(values, sorted(values))
            for m in ("net", "classic"):
                self.assertIn(
                    "90", read(Path(r["folder"]) / "metrics.json")["history"][0]["panel"][m]
                )
                self.assertIn("64", read(Path(r["folder"]) / "probes.json")["standard"][m])
        import csv

        for phase in ("screen", "search", "final"):
            histories = list((out / phase).rglob("metrics.json"))
            self.assertTrue(histories)
            for path in histories:
                hist = read(path)["history"]
                self.assertTrue((path.parent / "grafici" / "loss.png").is_file())
                with (path.parent / "loss.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), len(hist))
                for row, saved in zip(rows, hist, strict=True):
                    for key in ("loss", "loss_val", "classic_loss_val"):
                        self.assertTrue(np.isfinite(saved[key]))
                        self.assertEqual(float(row[key]), saved[key])
            self.assertTrue(list((out / phase).rglob("loss-01.png")))
        graphs = out / "final" / "grafici"
        for path in ("val/h", "test/vantaggio", "val/prova-MTP", "epoche/media-01"):
            self.assertTrue((graphs / (path + "-top32-64-90.png")).is_file())
        self.assertIn("classic_recall@90", (graphs / "epoche" / "confronto.csv").read_text())
        self.assertGreater(len(list(out.rglob("*.png"))), 80)
        self.assertTrue((graphs / "val" / "prova-ingressi.png").exists())
        from routing120.evidence import verify

        verify(out)
        with (out / "evidence" / "results.csv").open("a") as f:
            f.write("changed")
        with self.assertRaisesRegex(ValueError, "Table mismatch"):
            verify(out)
        for rnd in (1, 2, 3):
            group = read(out / "screen" / f"round-{rnd}.json")
            self.assertEqual(
                len(
                    {
                        tuple(
                            read(Path(row["folder"]) / "metrics.json")["history"][rnd - 1][
                                "horizon_counts"
                            ]
                        )
                        for row in group
                    }
                ),
                1,
            )
        for w in read(out / "search" / "selected.json"):
            self.assertEqual(
                [(r["config"]["seed"], r["config"]["batch"]) for r in w["replicas"]],
                [(35, 64), (137, 64)],
            )
        for f in ("decision.json", "test-report.json"):
            d = read(out / "final" / f)
            self.assertEqual(d["winner"], rank[0]["folder"])
            self.assertEqual(d["ranking_sha256"], digest(out / "final" / "ranking.json"))
        with (Path(rank[-1]["folder"]) / "val.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "Changed checkpoint or validation"):
            experiment("full", self.p, self.manifest, self.root, out, self.root, "cpu", {})
