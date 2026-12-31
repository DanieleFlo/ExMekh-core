"""CPU-only guards for the hybrid decode qualification."""

import hashlib
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    from bench_qwen4_mamba_qualification import (
        acceptance,
        check_run,
        cli_digest,
        profile,
    )
finally:
    sys.path.pop(0)


ACTIVE = (
    "ds4: Mamba decode start=53 rows=1 predict_ms=11.102 policy=mamba-cpu async=1 ready_layer=8\n"
    "ds4: Qwen background first_hits=42\n"
    "ds4: Qwen reuse policy=evaluated filtered=18 anticipated=0\n"
)


class QualificationTest(unittest.TestCase):
    def test_isolate_profile(self):
        with patch.dict(
            os.environ, {"DS4_QWEN4_MAMBA_AHEAD": "1", "DS4_QWEN4_MAMBA_PACK": "old"}
        ):
            ref = profile("ssd", False)
            trial = profile("ssd", True)
        self.assertNotIn("DS4_QWEN4_MAMBA_PACK", ref)
        self.assertEqual(trial["DS4_QWEN4_MAMBA_PACK"], "ssd")
        self.assertEqual(trial["DS4_QWEN4_MAMBA_AHEAD"], "0")
        self.assertEqual(trial["DS4_QWEN4_MAMBA_DECODE_BLOCKS"], "2")
        self.assertEqual(
            {k: v for k, v in trial.items() if not k.startswith("DS4_QWEN4_MAMBA_")},
            {k: v for k, v in ref.items() if not k.startswith("DS4_QWEN4_MAMBA_")},
        )

    def test_cli_text_includes_multiline_docstring(self):
        text = 'sample\n"""\ninner\n"""\ntail'
        log = f'ds4-bench: gen[ctx=53] decoded text: "{text}"\nds4: Qwen cache\n'
        self.assertEqual(
            cli_digest(log, 53), hashlib.sha256((text + "\n").encode()).hexdigest()
        )
        with self.assertRaises(RuntimeError):
            cli_digest(log, 47)

    def test_forecast_contract(self):
        self.assertEqual(check_run(ACTIVE, "short", 0), [("11.102", "8")])
        self.assertEqual(check_run("", "off", 0), [])
        for log in (
            "",
            ACTIVE.replace("decode", "prefill"),
            ACTIVE.replace("anticipated=0", "anticipated=1"),
            ACTIVE.replace("first_hits=42", "first_hits=0"),
        ):
            with self.assertRaises(RuntimeError):
                check_run(log, "short", 0)
        with self.assertRaises(RuntimeError):
            check_run(ACTIVE, "off", 0)
        with self.assertRaises(RuntimeError):
            check_run(ACTIVE, "short", 1)

    def test_require_acceptance_with_nextn(self):
        self.assertEqual(
            acceptance("51 verify cycles, 43 drafts accepted", 1), ("51", "43")
        )
        self.assertEqual(acceptance("", 0), ("", ""))
        with self.assertRaises(RuntimeError):
            acceptance("", 1)
