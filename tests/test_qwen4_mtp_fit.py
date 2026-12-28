"""Run with python3 -B tests/test_qwen4_mtp_fit.py (requires NumPy)."""
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fit_qwen4_mtp_prefix as fit
import fit_qwen4_mtp_hardware as hardware


CONTROLLER = r"""
#include "ds4_qwen4_mtp_prefix.h"
#include <assert.h>
int main(int argc, char **argv) {
    q4_prefix_fit f = {0};
    assert(argc == 3 && q4_prefix_read(argv[1], &f) && !q4_prefix_read(argv[2], &f));
    const q4_prefix_feedback feedback[3] = {0};
    q4_prefix_trial t = {0};
    unsigned tool;
    while (scanf("%u %u %u", &tool, &t.age, &t.limit) == 3) {
        assert(scanf("%lf%lf%lf%lf",&t.prob,&t.gap,&t.x[0][1],&t.x[1][1]) == 4);
        for (int j=0; j<3; ++j) assert(scanf("%lf%lf%lf",&t.h2d[j],&t.file[j],&t.overlap[j]) == 3);
        unsigned choice = f.hardware ? q4_prefix_hardware(&f, feedback, tool, &t) :
                                       q4_prefix_fitted(&f, tool, &t);
        printf("%u\n",choice);
    }
}
"""


def trial(k, confirmed):
    return dict(tool=0, cap=2, k=k, confirmed=confirmed, draft=7, ms=100+k*45,
                prob=0.8, gap=4, recent=[0, 0], age=8, copy=[3e8, 2e8, 1e8],
                file=[1e8, 0, 0], overlap=[80, 64, 32])


class PrefixFit(unittest.TestCase):
    def test_censoring_and_separation(self):
        keys = [(i, 42, 33) for i in range(3)]
        target = {key: dict(ms=90) for key in keys}
        arms = [{key: trial(k, min(k+1, 1+i)) for i, key in enumerate(keys)} for k in range(3)]
        heads = fit.examples(arms, target, {2})
        self.assertEqual([[split, y] for split, x, y in heads[0]], [[False, 0], [False, 1], [True, 1]])
        self.assertEqual([[split, y] for split, x, y in heads[1]], [[False, 0], [True, 1]])
        self.assertEqual([len(h) for h in heads[2:]], [3]*4)
        self.assertEqual(fit.latency(arms[2][keys[0]], 2), [1, 0, .6, .1, .1, .25, .8])
        # A forced single proposal on a tool call is never a label for draft 2.
        arms[2][keys[2]].update(cap=1, k=1, confirmed=2, tool=1)
        heads = fit.examples(arms, target, set())
        self.assertEqual([len(h) for h in heads], [3, 1, 3, 3, 2, 3])

    def test_stop(self):
        params = [np.zeros(n) for n in (9, 9, 7, 7, 7, 7)]
        for row, cost in zip(params[2:], [110, 150, 160, 100]):
            row[0] = cost
        r = trial(2, 1)
        self.assertEqual(fit.decide(r, params, 0), 0)
        params[0][1] = 2
        self.assertEqual(fit.decide(r, params, 0), 2)
        r["cap"] = 1
        self.assertEqual(fit.decide(r, params, 0), 1)
        self.assertEqual(fit.decide(r, params, .3), 0)

    def test_fit_and_export(self):
        x = [[1, i/100, 0] for i in range(100)]
        y = [i >= 50 for i in range(100)]
        w = fit.fit(x, y, True, 4)
        p = fit.sigmoid(x @ w)
        self.assertGreater(p[-1], 0.9)
        self.assertLess(p[0], 0.1)
        self.assertEqual(w[2], 0)
        self.assertAlmostEqual(fit.fit(x, [91]*100, False, 16)[0], 91)
        with self.assertRaises(ValueError):
            fit.fit(x, [1]*100, True, 4)

    def assert_controller_parity(self, name, decide):
        # The profile is frozen before the HTTP test. Replay both tool and
        # unconstrained decisions with the same coefficients as the C runtime.
        root = Path(__file__).resolve().parents[1]
        profile = root / "docs/performance/qwen4-35b" / name
        lines = profile.read_text().splitlines()
        margin = float(lines[0].split()[1])
        models = [np.array([float(x) for x in line.split()]) for line in lines[1:]]
        rng = np.random.default_rng(35)
        data, expected = [], []
        for i in range(256):
            r = trial(1, 1)
            r.update(tool=i % 2, cap=2-i % 2, prob=rng.uniform(.1, 1), gap=rng.uniform(0, 15),
                     age=int(rng.integers(33)), recent=rng.uniform(-1, 1, 2),
                     copy=rng.uniform(1e8, 4e8, 3), overlap=rng.uniform(15, 85, 3))
            r["file"] = r["copy"] * rng.random(3)
            fields = [r[k] for k in ("tool", "age", "cap", "prob", "gap")] + list(r["recent"])
            for j in range(3):
                fields.extend((r["copy"][j], r["file"][j], r["overlap"][j]))
            data.append(" ".join(map(str, fields)))
            expected.append(decide(r, models, margin))
        self.assertEqual(set(expected), {0, 1, 2})
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            bad = directory / "invalid.fit"
            bad.write_text(f"{lines[0].split()[0]} 0.1 0 0 nan")
            exe = directory / "controller"
            subprocess.run(["cc", "-std=c99", "-I", str(root), "-x", "c", "-", "-lm", "-o", str(exe)],
                           input=CONTROLLER, text=True, check=True)
            out = subprocess.check_output([str(exe), str(profile), str(bad)], input="\n".join(data), text=True)
        self.assertEqual(list(map(int, out.split())), expected)

    def test_controller_parity(self):
        self.assert_controller_parity("mamba-ssd-mtp-model.fit", fit.decide)

    def test_hardware_controller_parity(self):
        self.assert_controller_parity("mamba-ssd-hardware-model.fit", hardware.choice)

    def test_calibration_requires_common_draft(self):
        keys = [(0, i, 123) for i in range(20)]
        arms = [{key: trial(k, 1) for key in keys} for k in range(3)]
        for r in arms[2].values():
            r["draft"] += 1
        with self.assertRaisesRegex(ValueError, "0 matched"):
            fit.calibrate(arms, dict.fromkeys(keys), {0}, [])


if __name__ == "__main__":
    unittest.main()
