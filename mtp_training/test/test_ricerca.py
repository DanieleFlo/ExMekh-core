import json
from pathlib import Path
import tempfile
import unittest

import torch

from allenamento import network, sparse_ce, evaluate, train, restore
from ricerca import exhaustive
from misure import paired
from test.test_lab import fixture


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg = json.loads((Path(__file__).resolve().parents[1]/"config"/"ricerca.json").read_text())

    def test_all_encoders(self):
        data = fixture()
        h = torch.tensor([[2, 20], [5, 40]])
        g,d,c,y = data.batch(torch.arange(2),h)
        d[0] = 1
        masked = g.clone()
        masked[0,1:] = torch.nan
        seen = set()
        for candidate in self.cfg["candidates"]:
            key = (candidate["mixer"],candidate["head"],candidate["prior"])
            if key in seen:
                continue
            seen.add(key)
            with self.subTest(key=key):
                model = network(candidate).eval()
                z = model(g,d,c,h)
                self.assertEqual(z.shape,(2,2,40,256))
                self.assertTrue(torch.isfinite(z).all())
                torch.testing.assert_close(z,model(masked,d,c,h))
                sparse_ce(z,y).backward()
                self.assertGreater(model.memory.table.weight.grad.abs().sum().item(),0.)
                with torch.inference_mode():
                    test = model(g,d,c,torch.arange(1,41))
                    self.assertEqual(test.shape,(2,40,40,256))
                    self.assertTrue(torch.isfinite(test).all())
        self.assertEqual(len(seen),16)

    def test_exhaustive_matches_original(self):
        data = fixture()
        model = network(self.cfg["candidates"][0])
        idx = torch.arange(5)
        direct = evaluate(model,data,idx,3)
        new = exhaustive(model,data,idx,3)
        for k in ("model@8","model@16"):
            self.assertEqual(new[k]["per_horizon"], direct[k]["per_horizon"])

    def test_paired(self):
        data = fixture()
        data.splits = {"full":{"test":["seq"]}}
        data.ranges = {"seq":(0,5)}
        data.domains = {"seq":"code"}
        model = network(self.cfg["candidates"][0])
        model.eval()
        report = paired(data,[model,model])
        self.assertEqual(report["gate32"]["delta"],0.)
        direct = exhaustive(model,data,torch.arange(5),64)
        self.assertAlmostEqual(report["recall"][0],direct["model@8"]["r20_30"])
        self.assertEqual(len(report["by_layer"][0]),40)
        self.assertAlmostEqual(torch.tensor(report["by_layer"][0]).mean().item(),
                               direct["model@8"]["r1_40"],places=5)

    def test_schedules_and_prior(self):
        data = fixture()
        data.indices = lambda phase, split: torch.arange(10) if split=="train" else torch.arange(10,20)
        cfg = dict(self.cfg, epochs=3, batch=5, cycle_epochs=3)
        with tempfile.TemporaryDirectory() as tmp:
            for c in (cfg["candidates"][0],cfg["candidates"][2]):
                result = train(data,"pilot",cfg,c,Path(tmp))
                rates = [r["lr"] for r in result["history"]]
                self.assertTrue(all(0<x<=c["lr"]*1.001 for x in rates))
                model = restore(Path(tmp)/"best.pt")
                # Expert 17 first occurs beyond the training anchors.
                self.assertAlmostEqual(model.base[0,17].item(),1/42)
                self.assertAlmostEqual(model.base[0].sum().item(),8.,places=5)
                self.assertTrue(torch.isfinite(model.base).all())
