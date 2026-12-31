import tempfile
import unittest
from pathlib import Path

import torch
from routing120 import run as r
from routing120.models import Forecaster
from routing120.train import read
from test_routing120 import fixture, tiny

from cold_start import Prefixes
from fase3_cold import Diagnostics


class TestCold(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = r.Corpus(self.root, fixture(self.root), 0, 35, "cpu", 96)
        self.c = dict(r.config(tiny(), "seq2seq", "S"), phase="final", epochs=1)

    def test_masks_and_labels(self):
        p = Prefixes(self.data, "val")
        route = torch.from_numpy(self.data.load(1, "val")[0][2].copy()).long()
        for length in range(5, 21):
            a, y, _h, v, *_ = p.inputs(0, 1, length, False, False)
            for mask in ["rm", "mm"]:
                self.assertEqual(a[mask].sum(), length)
            self.assertTrue(v.all())
            self.assertTrue(torch.equal(y[0], route[length : length + 120]))
            self.assertEqual(a["counts"].sum(), length * 320)
        p.sizes[0] = 101
        _, y, _h, v, *_ = p.inputs(0, 1, 5, True, False)
        self.assertEqual(v.sum(), 81)
        self.assertTrue(torch.equal(y[0, :81], route[20:101]))

    def test_causality(self):
        for arch in ["seq2seq", "ssd", "ssd_attn"]:
            p = Prefixes(self.data, "val")
            net = Forecaster(r.config(tiny(), arch, "S")).eval()
            net.prior.copy_(self.data.prior())
            for matched in (True, False):
                a, _, h, *_ = p.inputs(0, 1, 5, matched, False)
                before = net(a, h[:, [0, 19, 119]], 120).detach()
                hidden = slice(0, 15) if matched else slice(5, 20)
                p.slab.g[hidden].zero_()
                p.slab.routes[hidden].zero_()
                b = p.inputs(0, 1, 5, matched, False)[0]
                torch.testing.assert_close(before, net(b, h[:, [0, 19, 119]], 120), rtol=0, atol=0)

    def test_resume_and_holdout(self):
        identity = {"manifest": "test", "plan": "test", "selection": "test"}
        diag = Diagnostics(self.data, self.root, identity)
        with self.assertRaises(ValueError):
            diag.cohort("test")
        folder = self.root / "seq2seq-S"
        result = r.fit(self.data, self.c, 1, folder, self.root, identity, 8)
        state = torch.get_rng_state()
        self.assertFalse(diag.record(folder, self.c, 1))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertFalse(diag.record(folder, self.c))
        diag.best(r.summary(result), "val")
        saved = read(diag.root / folder.name / "best-val.json")
        self.assertEqual(saved["natural"]["20"], saved["matched"]["20"])
        self.assertEqual(len(saved["natural"]), 16)
        self.assertEqual(len(saved["matched"]), 4)
        self.assertEqual(
            len((diag.root / "val-natural-orizzonti.csv").read_text().splitlines()), 1921
        )
        self.assertTrue((diag.root / "val-matched-20-30.png").exists())
        self.assertNotIn(2, self.data.checked)

    def test_batch_and_boundaries(self):
        src = self.data.load(1, "val")[0]
        self.data.groups["val"] = {(1, i): i for i in range(16)}
        self.data.cache[1] = [(i, *src[1:]) for i in range(16)]
        p = Prefixes(self.data, "val")
        self.assertEqual(sorted(p.mixed), list(range(5, 21)))
        a, y, _, _, _, _, _ = p.inputs(0, 16, None, False, False)
        self.assertEqual(a["rm"].sum(1).tolist(), p.mixed)
        self.assertTrue(torch.equal(a["rm"], a["mm"]))
        route = torch.from_numpy(src[2].copy()).long()
        for i, k in enumerate(p.mixed):
            self.assertTrue(torch.equal(y[i], route[k : k + 120]))
            self.assertTrue(torch.equal(a["route"][a["index"][i, -k:]], route[:k]))
        net = Forecaster(self.c)
        net.prior.copy_(self.data.prior())
        results = p.evaluate(net, self.c)
        self.assertEqual(results["net"]["observations"][:120], [320 * 16] * 120)
