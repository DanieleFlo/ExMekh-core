"""Offline checks for Qwen4 prefix calibration and censored labels."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    from qwen4_mtp_prefix_report import choose, replay, summarize, trials
    from qwen4_mtp_prefix_calibrate import calibrate, fit
finally:
    sys.path.pop(0)


LINE = ("ds4: MTP prefix tool=0 pos=3 age=1 cap=2 k=2 probe=0 confirmed=1 "
        "q=0.8,0.9 threshold=0.5,0.75 cost=100,150,200 "
        "copy=200,150,120 file=100,75,60 overlap=50,40,30 "
        "h2d=460 read=227 wait_ms=4.5 choice_ms=0.6 chain_ms=4.0 ms=202")


class PrefixTests(unittest.TestCase):
    def test_labels(self):
        rows = list(trials(["server prompt start", LINE, LINE.replace("confirmed=1", "confirmed=3")]))
        result = summarize(rows)
        self.assertEqual(rows[0]["request"], 0)
        self.assertEqual(result["draft1"]["n"], 2)
        self.assertEqual(result["draft2"]["n"], 1)
        self.assertEqual(result["draft2"]["accepted"], 1)
        self.assertAlmostEqual(result["draft2"]["brier"], 0.01)
        self.assertEqual(result["widths"][2]["predicted_copy"], 940)
        self.assertEqual(result["ms_per_confirmed"], 101)
        self.assertEqual(result["replay"]["n"], 2)

    def test_skipped(self):
        text = LINE.replace("k=2", "k=0").replace("chain_ms=4.0", "chain_ms=0")
        row = next(trials([text]))
        self.assertIsNone(summarize([row])["draft1"])
        self.assertIsNone(replay([row]))
        row = next(trials([text + " shadow=1"]))
        self.assertEqual(summarize([row])["draft1"]["accepted"], 1)
        self.assertEqual(summarize([row])["widths"][0]["confirmed"], 1)

    def test_stop(self):
        row = next(trials([LINE]))
        self.assertEqual(choose(row), 2)
        self.assertEqual(choose(row, margin=0.1), 1)
        row["cost"] = [100, 190, 195]
        self.assertEqual(choose(row), 0)
        self.assertEqual(choose(row, global_search=True), 2)

    def test_calibration(self):
        row = next(trials([LINE]))
        rows = [dict(row, k=k, ms=duration) for k, duration in enumerate((100, 150, 200))]
        self.assertEqual(fit(rows[:1])["coef"], [100, 0, 0])
        result = calibrate(rows, [dict(rows[2], ms=240)])
        self.assertEqual(result["models"]["free-2"]["mean"], 200)
        self.assertEqual(result["validation_mae"]["free-2"]["model_ms"], 40)
        self.assertEqual(result["replay"]["free"]["validation"]["n"], 1)
        self.assertIsNone(calibrate(rows, rows[:1])["replay"]["free"]["validation"])
        anti = [dict(rows[0], copy=[i*1e6], file=[0], ms=100-i) for i in range(10)]
        self.assertAlmostEqual(fit(anti)["coef"][1], 0)
        proportional = [dict(r, ms=200-r["ms"]) for r in anti]
        self.assertGreater(fit(proportional)["coef"][1], 0)

    def test_invalid(self):
        for bad in (LINE.replace("age=1", "age=33"), LINE.replace("k=2", "k=0"), LINE + " shadow=0",
                    LINE.replace("tool=0", "tool=1"), LINE.replace("confirmed=1", "confirmed=4")):
            with self.assertRaises(ValueError):
                list(trials([bad]))


if __name__ == "__main__":
    unittest.main()
