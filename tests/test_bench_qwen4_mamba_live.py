"""CPU-only checks for the serial Qwen4 live benchmark."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
try:
    from bench_qwen4_mamba_live import diagnostic_warnings, server_observations
finally:
    sys.path.pop(0)


TOTAL = "ds4: Qwen RAM cache slots=1 disk_bytes=17 h2d_bytes=100 direct_io=0\n"
PROMPT = (
    "ds4-server: chat ctx=1056..1128:72 TOOLS prompt done 3.281s\n"
    "ds4-server: chat ctx=1056..1128:72 gen=1 TOOLS finish=stop 3.420s\n"
)
PHASES = "ds4: Qwen reuse traffic prefill=60/20 decode=10/8 mtp=30/29\n"


class ExpertTrafficTest(unittest.TestCase):
    def observe(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            log.write_text(text)
            return server_observations(log)

    def test_forecast_phases(self):
        obs = self.observe(
            "ds4: Mamba prefill start=256 rows=512 mtp_cycles=3 ready_layer=13\n"
            "ds4: Mamba decode start=768 rows=2 mtp_cycles=0 ready_layer=5\n"
            "ds4: Mamba decode start=784 rows=2 skipped=busy-worker\n"
        )
        self.assertEqual(obs["mamba_predictions"], 2)
        self.assertEqual(obs["mamba_mtp_cycles_seen"], 3)
        self.assertEqual(obs["prediction_ready_layers"], [13, 5])

    def test_missing_speculative_bytes_only_in_requests(self):
        obs = self.observe(PROMPT + "Qwen request tiers expert_H2D_bytes=70\n" + PHASES + TOTAL)
        self.assertEqual(obs["request_phases"][0]["prefill_start"], 1056)
        self.assertEqual(obs["expert_h2d"], {
            "process_bytes": 100,
            "phase_bytes": {"prefill": 60, "decode": 10, "mtp": 30},
            "request_sum_bytes": 70,
            "process_minus_phases_bytes": 0,
            "process_minus_requests_bytes": 30,
        })

    def test_ranked_staging_is_not_additive(self):
        obs = self.observe(PROMPT + "Qwen request tiers expert_H2D_bytes=100\n"
                           "ds4: Mamba tiers pos=0 H2D=32 used=29\n"
                           "ds4: Qwen reuse traffic prefill=80/34 decode=10/5 mtp=0/0\n" + TOTAL)
        self.assertEqual(obs["expert_h2d"]["process_minus_phases_bytes"], 10)
        self.assertEqual(obs["expert_h2d"]["process_minus_requests_bytes"], 0)
        self.assertEqual(obs["ranked_h2d_bytes"], 32)

    def test_absent_or_incomplete_metrics_are_unknown(self):
        for log in ("", PHASES, TOTAL + TOTAL + PHASES,
                    PROMPT * 2 + "Qwen request tiers expert_H2D_bytes=100\n" + TOTAL,
                    PROMPT + "Qwen request tiers KV_H2D_bytes=0\n" + TOTAL):
            with self.subTest(log=log):
                account = self.observe(log)["expert_h2d"]
                self.assertIsNone(account["process_minus_phases_bytes"])
                self.assertIsNone(account["process_minus_requests_bytes"])

    def test_full_prefill_after_tools_only(self):
        tool = PROMPT.replace("finish=stop", "finish=tool_calls")
        replay = PROMPT.replace("1056..1128:72", "0..1128:1128")
        self.assertEqual(list(diagnostic_warnings(self.observe(tool + replay))),
                         ["request 2 after tool calls started prefill from zero (1128 tokens)"])
        self.assertEqual(list(diagnostic_warnings(self.observe(tool + PROMPT + replay))), [])

    def test_only_nonzero_gaps_warn(self):
        obs = self.observe(PROMPT + "Qwen request tiers expert_H2D_bytes=70\n" + PHASES + TOTAL)
        self.assertEqual(list(diagnostic_warnings(obs)),
                         ["expert H2D process_minus_requests_bytes=30"])

    def test_overcount_preserves_sign(self):
        log = PROMPT + "Qwen request tiers expert_H2D_bytes=103\n" + TOTAL
        self.assertEqual(self.observe(log)["expert_h2d"]["process_minus_requests_bytes"], -3)


if __name__ == "__main__":
    unittest.main()
