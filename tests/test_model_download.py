#!/usr/bin/env python3
"""Offline downloader checks with small, genuinely hashed artifact fixtures."""
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from managed_assets import Artifact, PinnedStore

Q2 = "DeepSeek-V4.1-Flash-Q2.gguf"
Q4 = "DeepSeek-V4.1-Flash-Q4.gguf"
PART1, PART2 = Q4 + ".part1", Q4 + ".part2"
VISION = "DeepSeek-V4.1-Flash-Vision.gguf"
QWEN_Q2 = "Qwen3.8-Flash-Next-Q2.gguf"
QWEN_Q4 = "Qwen3.8-Flash-Next-Q4.gguf"
QWEN27_VISION_REMOTE = "mmproj-F16.gguf"
QWEN27_VISION = "mmproj-Qwen3.8-27B-F16.gguf"
QWEN4_SHARD1 = "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
QWEN4_SHARD2 = "Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf"
QWEN4_SHARD1_REMOTE = f"UD-Q8_K_XL/{QWEN4_SHARD1}"
QWEN4_SHARD2_REMOTE = f"UD-Q8_K_XL/{QWEN4_SHARD2}"
QWEN4_Q8_SHARD2 = "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
QWEN4_Q6_SHARD2 = "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
QWEN4_VISION_REMOTE = "mmproj-F16.gguf"
QWEN4_VISION = "mmproj-Qwen4-35B-A3B-F16.gguf"
ARTIFACTS = {
    QWEN27_VISION_REMOTE: (927607488, "cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e"),
    QWEN4_SHARD1_REMOTE: (41651081312, "2a199b175fe27557ead317ce53982960ea8c9d507fa35cee965664155fe572de"),
    QWEN4_SHARD2_REMOTE: (21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
    QWEN4_VISION: (899283200, "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6"),
    QWEN_Q2: (147207127040, "b1b93fa69aca5f187b0fb813aca8f3ec1beb5cf8cf0bd38cf041b93e0b6ccac9"),
    QWEN_Q4: (177280286720, "680944460a8cbe93ba8b6d7b6107213ffb7e22320bd913000e563ca0a0f25a8a"),
    Q2: (365713686528, "1ce6a8f8806205c13330d7ca287bd198331dc5ca35ccc5d8a9a92a188a6f6f42"),
    Q4: (518596067328, "a5e2e2c3ada4b2e98d9f9e4b50f6d9c2a12c2c96f5da165c07e13aff9264984e"),
    PART1: (480000000000, "6442b1f9224079662c02003c0ef9ef6be6e2aff509510f681dab9e6cc41df246"),
    PART2: (38596067328, "7c3e10646c918eeaffbc39305a75ec96117450262c61454ff194cef00d7617f0"),
    VISION: (970555552, "cc283f032b3e8b8d78aeb5fccaa14e97b859b0c53aae3cd6bffa690ddf0e9e15"),
}


def payload(name):
    if name == Q4:
        return payload(PART1) + payload(PART2)
    if name == QWEN4_VISION:
        return (QWEN4_VISION_REMOTE + "\n").encode()
    return (name + "\n").encode()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / "source tree"
        self.root.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.out = self.root / "gguf files"
        self.script = self.root / "download_model.sh"
        (self.root / "tools").symlink_to(ROOT / "tools", target_is_directory=True)
        text = (ROOT / "download_model.sh").read_text()
        for name, (size, sha) in ARTIFACTS.items():
            data = payload(name)
            self.assertIn("expected_bytes=" + str(size), text)
            self.assertIn("expected_sha=" + sha, text)
            text = text.replace("expected_bytes=" + str(size), "expected_bytes=" + str(len(data)))
            text = text.replace("expected_sha=" + sha, "expected_sha=" + hashlib.sha256(data).hexdigest())
        self.script.write_text(text)
        hf = self.bin / "hf"
        hf.write_text("""#!/usr/bin/env python3
import os
from pathlib import Path
import sys
args = sys.argv[1:]
assert args[0] == 'download'
if args[1] == 'unsloth/Qwen4-35B-A3B-GGUF':
    assert args[args.index('--revision') + 1] == '61e125a455b30ec3f2c024c3dc241c12587fad19'
    assert args[2] in (
        'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf',
        'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf',
        'mmproj-F16.gguf',
    )
elif args[2] == 'mmproj-F16.gguf':
    assert args[1] == 'unsloth/Qwen3.8-27B-GGUF'
    assert args[args.index('--revision') + 1] == '4ca720788d1e01f1bff70c033e0d0028fd02e502'
else:
    assert args[1] == ('antirez/qwen3.8-flash-next-gguf' if args[2].startswith('Qwen')
                       else 'antirez/deepseek-v4.1-flash-gguf')
if log_path := os.environ.get('HF_LOG'):
    with open(log_path, 'a', encoding='utf-8') as log:
        log.write(args[2] + '\\n')
if os.environ.get('FAIL_DOWNLOAD'):
    sys.exit(7)
out = Path(args[args.index('--local-dir') + 1])
dest = out / args[2]
dest.parent.mkdir(parents=True, exist_ok=True)
data = (args[2] + '\\n').encode()
if args[2] == os.environ.get('CORRUPT_DOWNLOAD'):
    data = bytes(len(data))
dest.write_bytes(data)
""")
        hf.chmod(0o755)
        self.env = dict(os.environ, HOME=str(self.root / "home"), HF_TOKEN="",
                        PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        DS4_GGUF_DIR=str(self.out))

    def run_download(self, target, ok=True, *, cwd=None):
        result = subprocess.run(["sh", str(self.script), target], env=self.env,
                                cwd=cwd, text=True, capture_output=True, timeout=30, check=False)
        self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_qwen27_vision_name_hash_and_model_selection(self):
        selected = self.root / "ds4flash.gguf"
        selected.write_bytes(b"keep the selected language model")
        self.assertIn("Verifying SHA-256", self.run_download("qwen38-27b-vision"))
        encoder = self.out / QWEN27_VISION
        self.assertEqual(encoder.read_bytes(), payload(QWEN27_VISION_REMOTE))
        self.assertFalse((self.out / QWEN27_VISION_REMOTE).exists())
        self.assertEqual(selected.read_bytes(), b"keep the selected language model")
        self.assertIn("Already downloaded", self.run_download("qwen38-27b-vision"))
        # A same-sized corrupt file must not be accepted as a completed download.
        encoder.write_bytes(bytes(len(payload(QWEN27_VISION_REMOTE))))
        self.assertIn("Checksum mismatch", self.run_download("qwen38-27b-vision", ok=False))
        self.assertEqual(selected.read_bytes(), b"keep the selected language model")

    def test_quants_vision_and_existing(self):
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-q2"))
        link = self.root / "ds4flash.gguf"
        self.assertEqual(link.resolve(), self.out / Q2)
        self.assertIn("Already downloaded", self.run_download("ds41f-q2"))
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-q4"))
        self.assertEqual(link.resolve(), self.out / Q4)
        self.assertEqual((self.out / Q4).read_bytes(), payload(Q4))
        for name in (PART1, PART2, Q4 + ".assembling"):
            self.assertFalse((self.out / name).exists())
        self.assertIn("Already downloaded", self.run_download("ds41f-q4"))
        self.assertIn("Verifying SHA-256", self.run_download("ds41f-vision"))
        self.assertEqual(link.resolve(), self.out / Q4)

    def test_truncated_and_corrupt_artifacts(self):
        self.out.mkdir()
        for target, name in (("ds41f-q2", Q2), ("ds41f-q4", Q4), ("ds41f-vision", VISION),
                             ("qwen38-q2", QWEN_Q2), ("qwen38-q4k", QWEN_Q4)):
            with self.subTest(target=target):
                path = self.out / name
                path.write_bytes(b"short")
                self.assertIn("Incorrect file size", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())
                path.write_bytes(b"x" * len(payload(name)))
                self.assertIn("Checksum mismatch", self.run_download(target, ok=False))
                self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_qwen_is_one_verified_file(self):
        for target, name in (("qwen38-q2", QWEN_Q2), ("qwen38-q4k", QWEN_Q4)):
            self.assertIn("Verifying SHA-256", self.run_download(target))
            self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / name)
            self.assertEqual((self.out / name).read_bytes(), payload(name))
        self.assertEqual({p.name for p in self.out.iterdir()}, {QWEN_Q2, QWEN_Q4})
        self.assertIn("Already downloaded", self.run_download("qwen38-iq2"))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / QWEN_Q2)
        self.assertNotIn("--ple", self.run_download("--help"))

    def test_no_link_preserves_selected_model(self):
        self.run_download("ds41f-q2")
        selected = self.root / "ds4flash.gguf"
        result = subprocess.run(
            ["sh", str(self.script), "qwen38-q2", "--no-link"],
            env=self.env, text=True, capture_output=True, timeout=30, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(selected.resolve(), self.out / Q2)
        self.assertEqual((self.out / QWEN_Q2).read_bytes(), payload(QWEN_Q2))

    def test_failure_does_not_replace_link(self):
        self.run_download("ds41f-q2")
        self.env["FAIL_DOWNLOAD"] = "1"
        self.run_download("ds41f-q4", ok=False)
        self.run_download("ds41f-vision", ok=False)
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)

    def test_partial_requires_explicit_cleanup(self):
        self.out.mkdir()
        (self.out / (Q2 + ".part")).write_bytes(b"partial")
        self.assertIn("cannot resume", self.run_download("ds41f-q2", ok=False))
        self.assertFalse((self.root / "ds4flash.gguf").exists())

    def test_q4_resumes_interrupted_assembly(self):
        self.run_download("ds41f-q2")
        self.env["FAIL_DOWNLOAD"] = "1"
        pending = self.out / (Q4 + ".assembling")
        for tail in (b"", payload(PART2)[:7], payload(PART2)):
            with self.subTest(tail=len(tail)):
                pending.write_bytes(payload(PART1) + tail)
                (self.out / PART2).write_bytes(payload(PART2))
                self.run_download("ds41f-q4")
                self.assertEqual((self.out / Q4).read_bytes(), payload(Q4))
                self.assertFalse(pending.exists())
                self.assertFalse((self.out / PART2).exists())
                (self.out / Q4).unlink()

    def test_q4_rejects_corrupt_parts_and_assembly(self):
        self.run_download("ds41f-q2")
        link = self.root / "ds4flash.gguf"
        for name in (PART1, PART2):
            with self.subTest(part=name):
                for other in (PART1, PART2):
                    (self.out / other).write_bytes(payload(other))
                (self.out / name).write_bytes(b"x" * len(payload(name)))
                self.assertIn("Checksum mismatch", self.run_download("ds41f-q4", ok=False))
                self.assertEqual(link.resolve(), self.out / Q2)
                self.assertFalse((self.out / Q4).exists())
        (self.out / PART1).unlink()
        (self.out / PART2).write_bytes(payload(PART2))
        pending = self.out / (Q4 + ".assembling")
        pending.write_bytes(b"x" * len(payload(PART1)))
        self.env["FAIL_DOWNLOAD"] = "1"
        self.assertIn("Checksum mismatch", self.run_download("ds41f-q4", ok=False))
        self.assertEqual(link.resolve(), self.out / Q2)
        self.assertFalse((self.out / Q4).exists())
        self.assertTrue(pending.exists())

    def test_q4_no_space_preserves_resumable_parts(self):
        self.run_download("ds41f-q2")
        for name in (PART1, PART2):
            (self.out / name).write_bytes(payload(name))
        (self.bin / "sitecustomize.py").write_text(
            "import shutil\nfrom collections import namedtuple\n"
            "shutil.disk_usage = lambda _: namedtuple('usage', 'total used free')(1, 1, 0)\n")
        self.env["PYTHONPATH"] = str(self.bin)
        self.assertIn("Not enough disk space", self.run_download("ds41f-q4", ok=False))
        self.assertEqual((self.out / (Q4 + ".assembling")).read_bytes(), payload(PART1))
        self.assertEqual((self.out / PART2).read_bytes(), payload(PART2))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / Q2)
        del self.env["PYTHONPATH"]
        self.env["FAIL_DOWNLOAD"] = "1"
        self.run_download("ds41f-q4")
        self.assertEqual((self.out / Q4).read_bytes(), payload(Q4))

    def test_qwen4_q8_0_shards_vision_and_disk_space(self):
        out = self.run_download("qwen4-q8")
        self.assertIn("Verifying SHA-256", out)
        shard1 = self.out / QWEN4_SHARD1
        shard2 = self.out / QWEN4_SHARD2
        self.assertEqual(shard1.read_bytes(), payload(QWEN4_SHARD1_REMOTE))
        self.assertEqual(shard2.read_bytes(), payload(QWEN4_SHARD2_REMOTE))
        self.assertFalse((self.out / "Q8_0").exists())
        link = self.root / "ds4flash.gguf"
        self.assertEqual(link.resolve(), shard1)
        self.assertIn("Already downloaded", self.run_download("qwen4-35b"))

        # Vision projector is flattened without touching the selected chat model.
        self.assertIn("Verifying SHA-256", self.run_download("qwen4-vision"))
        vision = self.out / QWEN4_VISION
        self.assertEqual(vision.read_bytes(), payload(QWEN4_VISION))
        self.assertFalse((self.out / QWEN4_VISION_REMOTE).exists())
        self.assertEqual(link.resolve(), shard1)

        # Corrupt shard 2 must fail verification and leave no bad link update.
        shard2.write_bytes(b"x" * len(payload(QWEN4_SHARD2_REMOTE)))
        self.assertIn("Checksum mismatch", self.run_download("qwen4-q8", ok=False))

        # Insufficient total disk space (even if enough for shard 1 alone) must
        # abort before downloading any shard.
        shard1.unlink()
        shard2.unlink()
        enough_for_one = len(payload(QWEN4_SHARD1_REMOTE))
        (self.bin / "sitecustomize.py").write_text(
            "import shutil\nfrom collections import namedtuple\n"
            f"shutil.disk_usage = lambda _: namedtuple('usage', 'total used free')(1, 1, {enough_for_one})\n"
        )
        self.env["PYTHONPATH"] = str(self.bin)
        self.env["FAIL_DOWNLOAD"] = "1"
        self.assertIn("Not enough disk space", self.run_download("qwen4-q8", ok=False))
        self.assertFalse(shard1.exists())
        self.assertFalse(shard2.exists())
        del self.env["PYTHONPATH"]
        del self.env["FAIL_DOWNLOAD"]

    def test_qwen4_q8_standalone_download_skips_optional_ple_import(self):
        (self.root / "tools").unlink()
        self.out.mkdir()
        (self.out / QWEN4_Q6_SHARD2).write_bytes(payload(QWEN4_SHARD2_REMOTE))
        hf_log = self.root / "hf.log"
        self.env["HF_LOG"] = str(hf_log)

        output = self.run_download("qwen4-q8")

        self.assertNotIn("Traceback", output)
        self.assertEqual(hf_log.read_text().splitlines(), [
            QWEN4_SHARD1_REMOTE, QWEN4_SHARD2_REMOTE,
        ])

    def test_qwen4_q8_does_not_publish_corrupt_remote_shard(self):
        self.env["CORRUPT_DOWNLOAD"] = QWEN4_SHARD2_REMOTE
        output = self.run_download("qwen4-q8", ok=False)
        self.assertIn("Checksum mismatch", output)
        self.assertTrue((self.out / QWEN4_SHARD2_REMOTE).exists())
        self.assertFalse((self.out / QWEN4_SHARD2).exists())
        self.assertFalse((self.root / "ds4flash.gguf").exists())
        del self.env["CORRUPT_DOWNLOAD"]
        self.run_download("qwen4-q8")
        self.assertEqual((self.out / QWEN4_SHARD2).read_bytes(), payload(QWEN4_SHARD2_REMOTE))
        self.assertEqual((self.root / "ds4flash.gguf").resolve(), self.out / QWEN4_SHARD1)

    def test_qwen4_q8_preflight_accounts_for_reflink(self):
        self.out.mkdir()
        (self.out / QWEN4_Q8_SHARD2).write_bytes(payload(QWEN4_SHARD2_REMOTE))
        hf_log = self.root / "hf.log"
        self.env["HF_LOG"] = str(hf_log)
        self.env["PYTHONPATH"] = str(self.bin)
        enough_for_backbone = len(payload(QWEN4_SHARD1_REMOTE))
        (self.bin / "sitecustomize.py").write_text(
            "import fcntl\nimport os\nimport shutil\nfrom collections import namedtuple\n"
            "def clone(dst, operation, src):\n"
            "    assert operation == 0x40049409\n"
            "    os.pwrite(dst, os.pread(src, os.fstat(src).st_size, 0), 0)\n"
            "fcntl.ioctl = clone\n"
            "shutil.disk_usage = lambda _: namedtuple('usage', 'total used free')"
            f"(1, 0, {enough_for_backbone})\n"
        )

        self.assertIn("Reused verified PLE shard", self.run_download("qwen4-q8"))
        self.assertEqual(hf_log.read_text().splitlines(), [QWEN4_SHARD1_REMOTE])
        self.assertEqual((self.out / QWEN4_SHARD2).read_bytes(), payload(QWEN4_SHARD2_REMOTE))

    def test_qwen4_q8_reuses_verified_q6_ple_and_survives_source_removal(self):
        self.out.mkdir(parents=True)
        q6_ple = self.out / QWEN4_Q6_SHARD2
        q6_ple.write_bytes(payload(QWEN4_SHARD2_REMOTE))
        hf_log = self.root / "hf.log"
        self.env["HF_LOG"] = str(hf_log)

        # Run from an unrelated CWD to verify path resolution and link creation.
        with tempfile.TemporaryDirectory() as other_cwd:
            out = self.run_download("qwen4-q8", cwd=other_cwd)
        self.assertIn("Reused verified PLE shard", out)
        self.assertEqual(hf_log.read_text().splitlines(), [QWEN4_SHARD1_REMOTE])
        shard2 = self.out / QWEN4_SHARD2
        self.assertTrue(shard2.is_file() and not shard2.is_symlink())
        self.assertEqual(shard2.read_bytes(), payload(QWEN4_SHARD2_REMOTE))
        st_q6 = q6_ple.lstat()
        st_q8_before = shard2.lstat()
        self.assertNotEqual(st_q6.st_ino, st_q8_before.st_ino)
        self.assertEqual(st_q8_before.st_nlink, 1)
        ple_bytes = payload(QWEN4_SHARD2_REMOTE)
        artifact = Artifact(QWEN4_SHARD2, "", len(ple_bytes), hashlib.sha256(ple_bytes).hexdigest())
        store = PinnedStore(self.out)
        self.assertTrue(store.inspect(artifact).installed)

        # Removing the Q6 PLE source must leave Q8 shard 2 intact and ctime unchanged.
        q6_ple.unlink()
        st_q8_after = shard2.lstat()
        self.assertEqual(st_q8_after.st_ino, st_q8_before.st_ino)
        self.assertEqual(st_q8_after.st_ctime_ns, st_q8_before.st_ctime_ns)
        self.assertTrue(store.inspect(artifact).installed)
        self.assertIn("Already downloaded", self.run_download("qwen4-35b"))
        self.assertEqual(hf_log.read_text().splitlines(), [QWEN4_SHARD1_REMOTE])

        # A symlinked Q6 PLE must not be reused; download shard 2 instead.
        shard2.unlink()
        external = self.root / "external-ple.gguf"
        external.write_bytes(payload(QWEN4_SHARD2_REMOTE))
        q6_ple.symlink_to(external)
        hf_log.unlink()
        out = self.run_download("qwen4-q8")
        self.assertNotIn("Reused verified PLE shard", out)
        self.assertEqual(hf_log.read_text().splitlines(), [QWEN4_SHARD2_REMOTE])
        self.assertTrue(shard2.is_file() and not shard2.is_symlink())

        # A same-sized corrupt Q6 PLE must not be reused or modified; fall back to download.
        shard2.unlink()
        q6_ple.unlink()
        corrupt = b"!" * len(payload(QWEN4_SHARD2_REMOTE))
        q6_ple.write_bytes(corrupt)
        hf_log.unlink()
        out = self.run_download("qwen4-q8")
        self.assertNotIn("Reused verified PLE shard", out)
        self.assertEqual(hf_log.read_text().splitlines(), [QWEN4_SHARD2_REMOTE])
        self.assertEqual(q6_ple.read_bytes(), corrupt)
        self.assertEqual(shard2.read_bytes(), payload(QWEN4_SHARD2_REMOTE))
        self.assertFalse((self.out / (QWEN4_SHARD2 + ".reuse.tmp")).exists())

    def test_help_and_invalid_target(self):
        help_text = self.run_download("--help")
        self.assertIn("ds41f-q2", help_text)
        self.assertIn("ds41f-q4", help_text)
        self.assertIn("ds41f-vision", help_text)
        self.assertIn("qwen4-q8", help_text)
        self.assertNotIn("qwen4-q6", help_text)
        self.assertIn("qwen4-vision", help_text)
        self.assertIn("Unknown model", self.run_download("qwen4-q6", ok=False))
        self.assertIn("Unknown model", self.run_download("nonexistent", ok=False))
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
