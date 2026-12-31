import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from fase3_cold import Diagnostics
from routing120 import run as r
from routing120.train import atomic, digest, read
from test_routing120 import fixture, tiny

import pausa50 as gate
from allena50 import run_queue, train_until


class PauseTest(unittest.TestCase):
    def test_queue(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = r.Corpus(root, fixture(root), 0, 35, "cpu", 96)
            plan = tiny()
            plan["final"]["epochs"] = 200
            selected = [{"config": r.config(plan, k, "S")} for k in ["seq2seq", "ssd", "ssd_attn"]]
            identity = {"selection": "s", "manifest": "test", "plan": "test"}
            final = root / "final"
            store = root / "archive"
            diag = Diagnostics(data, final, identity)
            c = dict(selected[0]["config"], phase="final", epochs=200)
            folder = final / "seq2seq-S"
            r.fit(data, c, 1, folder, root, identity, 8)
            cold = diag.root / folder.name / "epoch-001.json"
            with patch.object(gate, "LIMIT", 1):
                self.assertFalse(gate.ready(folder, cold))
                diag.record(folder, c)
                self.assertTrue(gate.ready(folder, cold))
            with patch.object(gate, "LIMIT", 2), self.assertRaises(ValueError):
                gate.ready(folder, cold)
            last = digest(folder / "last.pt")
            # Interrupt-equivalent path: durable JSON, derivative graph missing.
            (cold.parent / "epoche.png").unlink()
            run_queue(data, selected, plan, root, final, identity, store, 1)
            self.assertEqual(last, digest(folder / "last.pt"))
            self.assertTrue((cold.parent / "epoche.png").exists())
            self.assertEqual(
                read(store / "verifica.json")["epochs"],
                dict.fromkeys(["seq2seq-S", "ssd-S", "ssd_attn-S"], 1),
            )
            for name in read(store / "verifica.json")["epochs"]:
                saved = read(store / (name + ".json"))
                for n, h in saved["sha256"].items():
                    self.assertEqual(h, digest(store / "final" / n))
                ck = torch.load(final / name / "last.pt", map_location="cpu", weights_only=True)
                self.assertEqual(ck["epoch"], 1)
                self.assertEqual(ck["meta"]["config"]["epochs"], 200)
            train_until(data, c, folder, diag, root, identity, 8, 2)
            continued = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
            plain = root / "plain"
            r.fit(data, c, 2, plain, root, identity, 8)
            direct = torch.load(plain / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(continued["scheduler"], direct["scheduler"])
            for k, v in continued["model"].items():
                torch.testing.assert_close(v, direct["model"][k], rtol=0, atol=0)
            self.assertEqual(digest(store / "final" / folder.name / "last.pt"), last)
            self.assertEqual(data.checked, {0, 1})
            self.assertFalse((final / "decision.json").exists())
            self.assertFalse((root / "done.json").exists())

    def test_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final = root / "final"
            folder = final / gate.NAMES[0]
            cold = final / "cold_start" / folder.name / "epoch-050.json"
            atomic(folder / "metrics.json", {"history": [{"epoch": i + 1} for i in range(50)]})
            (folder / "best.pt").touch()
            (folder / "last.pt").touch()
            atomic(
                root / "progress.json",
                {"stage": "final", "name": folder.name, "epoch": 50, "seen": 3993600},
            )
            self.assertFalse(gate.ready(folder, cold))

            def respond(fds, _, __, timeout):
                if len(fds) == 2:
                    atomic(cold, {"meta": {"epoch": 50}})
                    return ([], [], [])
                return (fds, [], [])

            with (
                patch.object(gate, "ROOT", root),
                patch.object(gate, "STATE", root / "queue.json"),
                patch.object(gate, "FINAL", final),
                patch.object(gate, "process"),
                patch.object(gate.os, "pidfd_open", side_effect=[1001, 1002]),
                patch.object(gate.os, "close"),
                patch.object(gate.select, "select", side_effect=respond),
                patch.object(gate.signal, "pidfd_send_signal") as send,
            ):
                gate.handover(10, 9)
                send.assert_called_once_with(1001, gate.signal.SIGINT)
                self.assertEqual(read(root / "queue.json")["stage"], "handover")
