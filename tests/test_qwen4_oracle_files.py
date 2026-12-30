import hashlib
import json
import runpy
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ORACLE = runpy.run_path(str(ROOT / "gguf-tools/quality-testing/run_qwen4_35b_oracle.py"))


class Qwen4OracleFiles(unittest.TestCase):
    def test_default_and_legacy_manifests(self):
        self.assertEqual(ORACLE["GGUF_QUANT"], "UD-Q8_K_XL")
        for quant in ("UD-Q8_K_XL", "Q8_0"):
            manifest = json.loads(ORACLE["GGUF_MANIFESTS"][quant].read_bytes())
            self.assertEqual(len(ORACLE["gguf_shards"](manifest, quant)), 2)

    def test_flat_install_and_canonical_snapshot(self):
        paths = {
            "UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf":
                "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
            "mmproj-F16.gguf": "mmproj-Qwen4-35B-A3B-F16.gguf",
        }
        entries = [{"path": p, "size_bytes": 4, "sha256": hashlib.sha256(b"good").hexdigest()}
                   for p in paths]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in paths.values():
                (root / name).write_bytes(b"good")
            verify = ORACLE["verify_files"]
            model = {"artifacts": entries}
            self.assertEqual(verify(model, root, paths), entries)
            for path in paths:
                # Never fall back to a flat copy if the snapshot exists but fails validation.
                canonical = root / path
                canonical.parent.mkdir(exist_ok=True)
                canonical.write_bytes(b"bad!")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    verify(model, root, paths)
                canonical.write_bytes(b"good")
            self.assertEqual(verify(model, root, paths), entries)
