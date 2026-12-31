import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from allenamento import hits, network, restore, sampled_horizons, sparse_ce, train
from classico import classic_top16
from dati.tracce import Traces, lfu, partitions

C = dict(name="tiny", mixer="gate", width=16, rank=8, lr=.001, dropout=0., history=True)


def fixture():
    # Sequence positions are encoded in the first expert ID.
    t = Traces.__new__(Traces)
    t.g = torch.randn(50, 4, 2048)
    t.depth = torch.full((50,), 4)
    t.anchors = torch.arange(50)
    t.route = ((torch.arange(90)[:, None, None]+torch.arange(8)) % 256).expand(-1,40,-1).byte()
    t.counts = torch.from_numpy(lfu(t.route.numpy(), 50))
    t.sha = "test"
    return t


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_splits(self):
        rows = [dict(id=str(i), hash=str(i), domain=str(i%3), future40_origins=10,
                     split=("train","val","test")[min(2, i//90)]) for i in range(210)]
        m = dict(shards=[dict(sequences=rows)])
        split = partitions(m, 35, .25)
        self.assertEqual(split, partitions(m, 35, .25))
        for phase in split.values():
            all_ids = sum(phase.values(), [])
            self.assertEqual(len(set(all_ids)), len(all_ids))
        self.assertTrue(set(sum(split["pilot"].values(), [])) <= set(split["full"]["train"]))
        rows[1]["hash"] = "0"
        with self.assertRaises(ValueError):
            partitions(m, 35, .25)

    def test_causality(self):
        routes = np.broadcast_to(np.arange(8, dtype=np.uint8), (170,40,8)).copy()
        routes[0] += 10
        original = lfu(routes, 150)
        self.assertEqual(original[128, 0, 0], 128)
        self.assertEqual(original[128, 0, 10], 0)
        routes[101:] += 12
        self.assertTrue(np.array_equal(original[:101], lfu(routes, 150)[:101]))
        data = fixture()
        _, _, counts, y = data.batch(torch.tensor([0,49]), torch.tensor([1,40]))
        self.assertEqual(y[:, :, 0, 0].tolist(), [[1,40],[50,89]])
        self.assertEqual(counts[0, 0].sum(), 8)
        self.assertEqual(sampled_horizons(torch.arange(10), False).unique().numel(), 40)

    def test_classic(self):
        data = fixture()
        pred = classic_top16(data.route, data.counts)
        # At t=1 experts 1..7 have two uses. Of the tied experts 0 and 8,
        # only 8 was present at t=1, so it has priority.
        self.assertEqual(pred[1, 0, :8].tolist(), list(range(1,9)))
        self.assertEqual(pred[1, 0, 8].item(), 0)

    def test_mask_and_gradients(self):
        data = fixture()
        h = torch.tensor([[1, 21], [4, 40]])
        g, depth, counts, y = data.batch(torch.arange(2), h)
        depth[0] = 1
        for mixer in ("gate", "mean"):
            model = network({**C, "mixer":mixer}).eval()
            score = model(g, depth, counts, h)
            modified = g.clone()
            modified[0,1:] = torch.nan
            self.assertTrue(torch.equal(score, model(modified, depth, counts, h)))
            self.assertEqual(score.shape, (2, 2, 40, 256))
            self.assertTrue(torch.allclose(score.softmax(-1).sum(-1), torch.ones(2,2,40)))
            sparse_ce(score, y).backward()
            self.assertGreater(model.memory.mix.weight.grad.abs().sum(), 0)
            self.assertGreater(model.memory.table.weight.grad.abs().sum(), 0)
            self.assertGreater(model.draft.encode[1].weight.grad.abs().sum(), 0)
            self.assertFalse(torch.equal(score, model(g, depth, counts*0, h)))

    def test_early_stop_and_restore(self):
        data = fixture()
        data.indices = lambda phase, split: torch.arange(10)
        cfg = dict(seed=35, epochs=100, patience=5, batch=10, weight_decay=.01)
        with tempfile.TemporaryDirectory() as tmp, patch("allenamento.validate",
                side_effect=[dict(score=v, r20_30=v) for v in (.3, .4, .39, .38, .37, .36, .35)]):
            result = train(data, "pilot", cfg, C, Path(tmp))
            self.assertEqual((len(result["history"]), result["epoch"]), (7,2))
            ckpt = Path(tmp)/"best.pt"
            self.assertEqual(torch.load(ckpt, weights_only=True)["epoch"], 2)
            self.assertFalse(restore(ckpt).training)
        y = data.route[:1, None].long()
        self.assertEqual(hits(y,y).item(), 320)
        self.assertEqual(hits(y+8,y).item(), 0)
